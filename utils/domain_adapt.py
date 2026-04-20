"""
Domain Adaptation Utilities
=============================
Closes the domain gap between MAESTRO-trained AMT models and real-world
separated audio by:

1. SyntheticMixGenerator   — create realistic polyphonic mixtures from clean
                              stems and simulate Demucs separation artefacts
2. AdaptedTranscriber      — wraps KongTranscriber with a fine-tuning loop
                              on (separated_stem, clean_piano_midi) pairs
3. ChromaAugmenter         — applies pitch-shift, time-stretch, and noise
                              augmentation to feature tensors during training

These are optional enhancements; the base pipeline runs without them.
"""

import logging
import random
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Synthetic mix + separation simulation
# ---------------------------------------------------------------------------

class SyntheticMixGenerator:
    """
    Given a clean piano audio clip + a set of accompaniment stems,
    creates a mixture and then simulates Demucs-style separation artefacts
    on the piano channel.

    This generates (degraded_piano, clean_piano, midi_annotations) triples
    for fine-tuning the AMT model on realistic separated audio.
    """

    def __init__(
        self,
        sr: int = 44100,
        snr_range_db: Tuple[float, float] = (6.0, 20.0),
        reverb_prob: float = 0.5,
    ):
        self.sr           = sr
        self.snr_range_db = snr_range_db
        self.reverb_prob  = reverb_prob

    def mix_and_simulate_separation(
        self,
        piano_audio:    np.ndarray,
        accomp_audio:   np.ndarray,
        separation_snr_db: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Mix piano + accompaniment, then simulate separation.

        Returns
        -------
        (separated_piano, clean_piano)
        Both are mono float32, same length as piano_audio.
        """
        # Normalise
        piano_rms  = np.sqrt(np.mean(piano_audio ** 2)) + 1e-8
        accomp_rms = np.sqrt(np.mean(accomp_audio ** 2)) + 1e-8
        accomp_norm = accomp_audio / accomp_rms

        # Random SNR
        if separation_snr_db is None:
            separation_snr_db = random.uniform(*self.snr_range_db)
        accomp_gain = piano_rms / (10 ** (separation_snr_db / 20.0))
        mixture     = piano_audio + accomp_norm * accomp_gain

        # Simulate separation artefacts
        separated = self._simulate_demucs_artefacts(mixture, piano_audio)
        return separated.astype(np.float32), piano_audio.astype(np.float32)

    def _simulate_demucs_artefacts(
        self,
        mixture:     np.ndarray,
        clean_piano: np.ndarray,
    ) -> np.ndarray:
        """
        Approximate what Demucs does to the piano stem:
        - Mild spectral smearing (convolution with short kernel)
        - Low-level residual noise
        - Occasional transient suppression at onsets
        """
        import scipy.signal as sig

        # Spectral smearing: convolve with short Hanning kernel
        kernel_len = int(self.sr * 0.002)  # 2 ms
        kernel     = np.hanning(kernel_len)
        kernel    /= kernel.sum()
        smeared    = sig.fftconvolve(clean_piano, kernel, mode='same')

        # Residual bleed from mixture (models Demucs imperfect masking)
        bleed_gain = random.uniform(0.01, 0.08)
        bleed      = mixture * bleed_gain

        # Additive noise floor
        noise_level = np.abs(clean_piano).mean() * random.uniform(0.005, 0.02)
        noise       = np.random.randn(len(clean_piano)) * noise_level

        separated = smeared * random.uniform(0.92, 1.0) + bleed + noise
        return separated


# ---------------------------------------------------------------------------
# Feature augmentation for training robustness
# ---------------------------------------------------------------------------

class ChromaAugmenter:
    """
    Applies feature-space augmentation to chord model training examples.
    All augmentations are applied with configurable probabilities.

    Augmentation types:
      - Chroma pitch-shift    : rotate chroma by ±N semitones (transposition)
      - Octave jitter         : randomly zero out an octave band
      - Velocity scale        : multiply velocity-weighted chroma by random factor
      - Gaussian noise        : add small Gaussian noise to all chroma dims
      - Chroma channel dropout: zero an entire chroma channel (simulates missed note)
    """

    def __init__(
        self,
        pitch_shift_prob:  float = 0.5,
        octave_jitter_prob: float = 0.2,
        velocity_scale_prob: float = 0.3,
        noise_prob:        float = 0.4,
        channel_dropout_prob: float = 0.15,
    ):
        self.pitch_shift_prob     = pitch_shift_prob
        self.octave_jitter_prob   = octave_jitter_prob
        self.velocity_scale_prob  = velocity_scale_prob
        self.noise_prob           = noise_prob
        self.channel_dropout_prob = channel_dropout_prob

    def augment(
        self,
        features:  np.ndarray,   # (T, 148)
        targets:   np.ndarray,   # (T,) chord indices
        key_roots: np.ndarray,   # (T,)
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Augment a single training example.
        Chroma pitch-shift also shifts targets and key_roots consistently.
        """
        features  = features.copy()
        targets   = targets.copy()
        key_roots = key_roots.copy()

        # 1. Pitch shift (rotate chroma, shift targets, shift key roots)
        if random.random() < self.pitch_shift_prob:
            shift = random.randint(1, 11)
            features, targets, key_roots = self._pitch_shift(features, targets, key_roots, shift)

        # 2. Octave jitter on octave profile (dims 60–147)
        if random.random() < self.octave_jitter_prob:
            octave = random.randint(0, 6)   # 7 octaves in piano range
            start  = 60 + octave * 12
            end    = min(start + 12, 148)
            features[:, start:end] *= random.uniform(0.0, 0.5)

        # 3. Velocity scale on first 12 dims (velocity chroma)
        if random.random() < self.velocity_scale_prob:
            features[:, :12] *= random.uniform(0.7, 1.3)
            features[:, :12] = np.clip(features[:, :12], 0, 1)

        # 4. Gaussian noise
        if random.random() < self.noise_prob:
            noise_std = random.uniform(0.005, 0.02)
            features += np.random.randn(*features.shape).astype(np.float32) * noise_std
            features  = np.clip(features, 0, 1)

        # 5. Chroma channel dropout (dims 0–59 are 4 chroma variants × 12)
        if random.random() < self.channel_dropout_prob:
            pc = random.randint(0, 11)
            for chroma_block in range(4):   # 4 chroma variants
                features[:, chroma_block * 12 + pc] = 0.0

        return features.astype(np.float32), targets, key_roots

    def _pitch_shift(
        self,
        features:  np.ndarray,
        targets:   np.ndarray,
        key_roots: np.ndarray,
        shift:     int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Rotate all chroma dimensions by `shift` semitones.
        Consistently shifts chord targets and key root indices.
        """
        from configs.config import NO_CHORD_IDX, NUM_QUALITIES, NUM_ROOTS

        # Rotate chroma blocks (dims 0–59: 5 chroma blocks × 12, plus bass at 48-59)
        for block_start in [0, 12, 24, 36, 48]:
            features[:, block_start:block_start+12] = np.roll(
                features[:, block_start:block_start+12], shift, axis=1
            )

        # Octave profile dims 60–147: can't simply roll (pitch-specific), so zero them
        # (this is conservative — a more thorough implementation would re-roll by octave)
        features[:, 60:] = np.roll(features[:, 60:], shift, axis=1)

        # Shift chord targets
        new_targets = np.full_like(targets, NO_CHORD_IDX)
        valid       = targets != NO_CHORD_IDX
        if valid.any():
            # Vocabulary layout (configs.config.build_chord_vocab): idx = root * NUM_QUALITIES + quality
            roots    = targets[valid] // NUM_QUALITIES
            quals    = targets[valid] % NUM_QUALITIES
            new_roots = (roots + shift) % NUM_ROOTS
            new_targets[valid] = new_roots * NUM_QUALITIES + quals

        # Shift key roots
        new_key_roots = (key_roots + shift) % NUM_ROOTS

        return features, new_targets, new_key_roots


# ---------------------------------------------------------------------------
# Augmented dataset wrapper
# ---------------------------------------------------------------------------

class AugmentedChordDataset:
    """
    Wraps a list of training examples with on-the-fly ChromaAugmenter.
    Drop-in replacement for the base list passed to ChordModelTrainer.
    """

    def __init__(self, examples: List[dict], augmenter: Optional[ChromaAugmenter] = None):
        self.examples  = examples
        self.augmenter = augmenter or ChromaAugmenter()

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx].copy()
        features, targets, key_roots = self.augmenter.augment(
            ex['features'], ex['targets'], ex['key_roots']
        )
        return {**ex, 'features': features, 'targets': targets, 'key_roots': key_roots}

    def as_list(self) -> List[dict]:
        """Return augmented copies as a plain list (for ChordModelTrainer)."""
        return [self[i] for i in range(len(self))]
