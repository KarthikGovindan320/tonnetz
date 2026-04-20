"""
Stage 1 — Source Separation
============================
Isolates the piano stem from a polyphonic mixture using HTDemucs (6-stem).
Applies optional pitch-informed Wiener post-filtering and band-pass cleanup.
"""

import numpy as np
import torch
import torchaudio
import logging
from pathlib import Path
from typing import Tuple, Optional
import scipy.signal as signal

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Band-pass filter helpers
# ---------------------------------------------------------------------------

def butter_bandpass(low_hz: float, high_hz: float, fs: int, order: int = 4):
    nyq = fs / 2.0
    low  = max(low_hz  / nyq, 1e-6)
    high = min(high_hz / nyq, 0.9999)
    b, a = signal.butter(order, [low, high], btype='band')
    return b, a


def apply_bandpass(audio: np.ndarray, low_hz: float, high_hz: float, fs: int) -> np.ndarray:
    """Zero-phase bandpass filter preserving piano frequency range."""
    b, a = butter_bandpass(low_hz, high_hz, fs)
    return signal.filtfilt(b, a, audio, axis=-1)


# ---------------------------------------------------------------------------
# Energy-based confidence gate
# ---------------------------------------------------------------------------

def compute_stem_confidence(
    piano_stem: np.ndarray,
    mixture: np.ndarray,
    frame_size: int = 4096,
    hop_size: int = 2048
) -> np.ndarray:
    """
    Per-frame confidence: ratio of piano stem energy to mixture energy.
    Low confidence → piano likely absent or masked by other instruments.
    Returns array of shape (n_frames,) with values in [0, 1].
    """
    n_frames = max(1, (piano_stem.shape[-1] - frame_size) // hop_size + 1)
    confidences = np.zeros(n_frames)

    piano_mono = piano_stem.mean(axis=0) if piano_stem.ndim == 2 else piano_stem
    mix_mono   = mixture.mean(axis=0)    if mixture.ndim == 2    else mixture

    for i in range(n_frames):
        start = i * hop_size
        end   = start + frame_size
        p_energy = float(np.mean(piano_mono[start:end] ** 2)) + 1e-10
        m_energy = float(np.mean(mix_mono[start:end]   ** 2)) + 1e-10
        confidences[i] = min(p_energy / m_energy, 1.0)

    return confidences


# ---------------------------------------------------------------------------
# Pitch-informed Wiener post-filter
# ---------------------------------------------------------------------------

def pitch_informed_wiener_filter(
    piano_stem: np.ndarray,
    mixture: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    piano_midi_low: int = 21,
    piano_midi_high: int = 108,
    alpha: float = 1.0    # Wiener exponent
) -> np.ndarray:
    """
    Applies a frequency-domain Wiener filter that boosts piano-register
    frequencies and suppresses out-of-range energy introduced by separation
    artifacts. Works on mono audio.
    """
    import librosa

    # Build piano frequency mask (1 inside piano register, smooth roll-off outside)
    freqs     = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    low_hz    = librosa.midi_to_hz(piano_midi_low)
    high_hz   = librosa.midi_to_hz(piano_midi_high)
    freq_mask = np.ones(len(freqs))
    freq_mask[freqs < low_hz]  = 0.1
    freq_mask[freqs > high_hz] = 0.1

    piano_mono = piano_stem.mean(axis=0) if piano_stem.ndim == 2 else piano_stem
    mix_mono   = mixture.mean(axis=0)    if mixture.ndim == 2    else mixture

    D_piano = librosa.stft(piano_mono, n_fft=n_fft, hop_length=hop_length)
    D_mix   = librosa.stft(mix_mono,   n_fft=n_fft, hop_length=hop_length)

    mag_piano = np.abs(D_piano)
    mag_mix   = np.abs(D_mix) + 1e-8

    # Wiener gain: piano_power / total_power, shaped by frequency mask
    wiener_gain = (mag_piano ** 2 / mag_mix ** 2) ** alpha
    wiener_gain *= freq_mask[:, np.newaxis]  # apply piano-register boost
    wiener_gain  = np.clip(wiener_gain, 0.0, 1.0)

    D_filtered  = D_piano * wiener_gain
    filtered    = librosa.istft(D_filtered, hop_length=hop_length, length=len(piano_mono))
    return filtered


# ---------------------------------------------------------------------------
# Core separator
# ---------------------------------------------------------------------------

class PianoSeparator:
    """
    Wraps HTDemucs 6-stem separation with post-processing specific to
    downstream piano transcription + chord estimation.
    """

    PIANO_STEM_IDX = None   # resolved at load time from model.sources

    def __init__(self, config, sr: int = 44100):
        self.config = config
        self.sr     = sr
        self.model  = None
        self._load_model()

    def _load_model(self):
        try:
            from demucs.pretrained import get_model
            logger.info(f"Loading Demucs model: {self.config.model_name}")
            self.model = get_model(self.config.model_name)
            self.model.eval()
            self.model.to(self.config.device)

            if hasattr(self.model, 'sources'):
                sources = self.model.sources
                if 'piano' in sources:
                    self.PIANO_STEM_IDX = sources.index('piano')
                    logger.info(f"Piano stem index: {self.PIANO_STEM_IDX} | Sources: {sources}")
                else:
                    logger.warning("'piano' not found in model sources. Available: %s", sources)
                    # Fallback: 'other' stem is most likely to contain piano
                    self.PIANO_STEM_IDX = sources.index('other') if 'other' in sources else -1
        except ImportError:
            logger.error("Demucs not installed. Run: pip install demucs")
            raise

    def separate(
        self,
        audio: np.ndarray,
        sr: int,
        apply_wiener: bool = True,
        apply_bandpass: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Separate piano from mixture.

        Parameters
        ----------
        audio : (channels, samples) or (samples,) float32 array
        sr    : sample rate of input audio

        Returns
        -------
        piano_stem  : (samples,) mono float32
        confidence  : (n_frames,) per-frame confidence scores
        """
        import torchaudio.functional as F

        # Ensure stereo (channels, samples)
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=0)
        elif audio.ndim == 2 and audio.shape[0] > 2:
            audio = audio.T  # (samples, channels) → (channels, samples)

        # Resample to model SR if needed
        model_sr = getattr(self.model, 'samplerate', 44100)
        if sr != model_sr:
            audio_t  = torch.from_numpy(audio).float()
            audio_t  = torchaudio.functional.resample(audio_t, sr, model_sr)
            audio    = audio_t.numpy()
            sr       = model_sr

        original_audio = audio.copy()

        # Run Demucs
        with torch.no_grad():
            audio_t  = torch.from_numpy(audio).float().unsqueeze(0).to(self.config.device)
            sources  = self._run_demucs(audio_t)  # (n_stems, channels, samples)

        piano_stereo = sources[self.PIANO_STEM_IDX].cpu().numpy()  # (2, samples)
        mix_np       = original_audio  # (2, samples)

        piano_mono   = piano_stereo.mean(axis=0)  # collapse to mono
        mix_mono     = mix_np.mean(axis=0)

        # Optional: pitch-informed Wiener post-filter
        if apply_wiener:
            logger.debug("Applying pitch-informed Wiener post-filter")
            piano_mono = pitch_informed_wiener_filter(
                piano_mono, mix_mono, sr=sr
            )

        # Optional: band-pass to piano frequency range
        if apply_bandpass:
            logger.debug("Applying bandpass filter [%.1f – %.1f Hz]",
                         self.config.high_pass_hz, self.config.low_pass_hz)
            piano_mono = apply_bandpass(
                piano_mono,
                low_hz=self.config.high_pass_hz,
                high_hz=self.config.low_pass_hz,
                fs=sr
            )

        # Confidence gate
        confidence = compute_stem_confidence(
            piano_mono, mix_mono,
            frame_size=4096,
            hop_size=2048
        )

        logger.info("Separation complete. Mean confidence: %.3f", confidence.mean())
        return piano_mono, confidence

    def _run_demucs(self, audio_t: torch.Tensor) -> torch.Tensor:
        """Run Demucs with test-time shift augmentation."""
        from demucs.apply import apply_model

        sources = apply_model(
            self.model,
            audio_t,
            shifts=self.config.shifts,
            split=True,
            overlap=self.config.overlap,
            progress=False,
        )
        # sources: (batch=1, n_stems, channels, samples) → (n_stems, channels, samples)
        return sources.squeeze(0)

    @staticmethod
    def load_audio(path: str, target_sr: int = 44100) -> Tuple[np.ndarray, int]:
        """Load audio file to mono float32 numpy array."""
        import librosa
        audio, sr = librosa.load(path, sr=target_sr, mono=False)
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=0)
        return audio, sr
