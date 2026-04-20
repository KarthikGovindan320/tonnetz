"""
Stage 3a — Rich Feature Extraction
====================================
Converts note events into the multi-faceted feature representation that feeds
the chord estimation model.

Features computed per chord frame (default 100 ms, 50 ms hop):
  1. velocity_chroma      (12,) — pitch-class histogram weighted by velocity
  2. duration_chroma      (12,) — pitch-class histogram weighted by note duration active in frame
  3. onset_chroma         (12,) — chroma computed only from note onsets within the frame
  4. binary_chroma        (12,) — unweighted pitch-class activation
  5. bass_pitch_class     (1,)  — lowest active pitch class (inversion detection)
  6. octave_profile       (88,) — full 88-key activation (sparse, but carries octave info)
  7. key_chroma_context   (12,) — running 2-second chroma window for key estimation
"""

import numpy as np
from typing import List, Tuple, Optional
import logging

from transcription.transcriber import NoteEvent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Key estimation (Krumhansl–Schmuckler)
# ---------------------------------------------------------------------------

from configs.config import KK_MAJOR, KK_MINOR, PITCH_CLASSES

def estimate_key_ks(chroma: np.ndarray) -> Tuple[int, str]:
    """
    Krumhansl–Schmuckler key estimation from a chroma vector.

    Parameters
    ----------
    chroma : (12,) array — pitch-class energy distribution

    Returns
    -------
    (key_idx, mode) where key_idx ∈ [0,11] and mode ∈ {'major','minor'}
    """
    profile_maj = np.array(KK_MAJOR)
    profile_min = np.array(KK_MINOR)

    best_r   = -np.inf
    best_key = 0
    best_mode = 'major'

    for root in range(12):
        rotated = np.roll(chroma, -root)
        r_maj = float(np.corrcoef(rotated, profile_maj)[0, 1])
        r_min = float(np.corrcoef(rotated, profile_min)[0, 1])
        if r_maj > best_r:
            best_r, best_key, best_mode = r_maj, root, 'major'
        if r_min > best_r:
            best_r, best_key, best_mode = r_min, root, 'minor'

    return best_key, best_mode


def estimate_key_sequence(
    note_events: List[NoteEvent],
    duration:    float,
    context_s:   float = 4.0,
    hop_s:       float = 0.5,
) -> List[Tuple[float, int, str]]:
    """
    Estimate a time-varying key sequence over the piece.

    Returns list of (time, key_idx, mode) tuples.
    """
    times   = np.arange(0.0, duration, hop_s)
    results = []

    for t in times:
        window_start = max(0.0, t - context_s / 2)
        window_end   = min(duration, t + context_s / 2)

        chroma = np.zeros(12, dtype=np.float32)
        for e in note_events:
            # Include notes that overlap with the context window
            if e.onset < window_end and e.offset > window_start:
                overlap = min(e.offset, window_end) - max(e.onset, window_start)
                weight  = e.velocity * overlap
                chroma[e.pitch_class] += weight

        if chroma.sum() > 0:
            chroma /= chroma.sum()
        key_idx, mode = estimate_key_ks(chroma)
        results.append((float(t), key_idx, mode))

    return results


def get_key_at_time(
    key_sequence: List[Tuple[float, int, str]],
    t: float
) -> Tuple[int, str]:
    """Retrieve nearest key estimate for a given time."""
    if not key_sequence:
        return 0, 'major'
    times = np.array([k[0] for k in key_sequence])
    idx   = int(np.argmin(np.abs(times - t)))
    return key_sequence[idx][1], key_sequence[idx][2]


# ---------------------------------------------------------------------------
# Per-frame feature extraction
# ---------------------------------------------------------------------------

def extract_frame_features(
    note_events:  List[NoteEvent],
    frame_start:  float,
    frame_end:    float,
    onset_window: float = 0.05,
    use_velocity: bool  = True,
    use_duration: bool  = True,
) -> dict:
    """
    Compute all feature vectors for a single chord frame.

    Parameters
    ----------
    note_events  : full list of NoteEvents for the piece
    frame_start  : start of the chord frame in seconds
    frame_end    : end of the chord frame in seconds
    onset_window : half-window around onset for onset_chroma

    Returns
    -------
    dict with keys:
      velocity_chroma, duration_chroma, onset_chroma, binary_chroma,
      bass_pitch_class, octave_profile, n_active_notes
    """
    frame_dur = frame_end - frame_start

    velocity_chroma = np.zeros(12, dtype=np.float32)
    duration_chroma = np.zeros(12, dtype=np.float32)
    onset_chroma    = np.zeros(12, dtype=np.float32)
    binary_chroma   = np.zeros(12, dtype=np.float32)
    octave_profile  = np.zeros(88, dtype=np.float32)

    bass_pitch      = None   # lowest MIDI note active in frame
    active_notes    = []

    for event in note_events:
        # Check if note is active in frame (with small tolerance for sustain)
        overlap_start = max(event.onset,  frame_start)
        overlap_end   = min(event.offset, frame_end)

        if overlap_end <= overlap_start:
            continue  # no overlap

        active_notes.append(event)
        overlap_dur = overlap_end - overlap_start
        weight_dur  = overlap_dur / (frame_dur + 1e-8)
        weight_vel  = event.velocity / 127.0

        pc  = event.pitch_class
        key = event.pitch - 21

        # Velocity-weighted chroma
        velocity_chroma[pc] += weight_vel

        # Duration-weighted chroma
        duration_chroma[pc] += weight_dur

        # Binary chroma
        binary_chroma[pc] = 1.0

        # Octave profile (full 88-key)
        if 0 <= key < 88:
            octave_profile[key] += weight_vel if use_velocity else 1.0

        # Bass note
        if bass_pitch is None or event.pitch < bass_pitch:
            bass_pitch = event.pitch

        # Onset chroma: only notes whose onset falls inside the frame window
        if frame_start - onset_window <= event.onset <= frame_end + onset_window:
            onset_chroma[pc] += weight_vel if use_velocity else 1.0

    # Normalize chroma vectors
    def safe_norm(v):
        s = v.sum()
        return v / s if s > 1e-8 else v

    velocity_chroma = safe_norm(velocity_chroma)
    duration_chroma = safe_norm(duration_chroma)
    onset_chroma    = safe_norm(onset_chroma)
    # binary stays binary

    bass_pc = int(bass_pitch % 12) if bass_pitch is not None else -1

    return {
        'velocity_chroma': velocity_chroma,   # (12,)
        'duration_chroma': duration_chroma,   # (12,)
        'onset_chroma':    onset_chroma,       # (12,)
        'binary_chroma':   binary_chroma,      # (12,)
        'bass_pitch_class': bass_pc,           # scalar int, -1 = no note
        'octave_profile':  octave_profile,     # (88,)
        'n_active_notes':  len(active_notes),
    }


# ---------------------------------------------------------------------------
# Sequence-level feature extractor
# ---------------------------------------------------------------------------

class FeatureExtractor:
    """
    Builds the full feature sequence over a piece from its NoteEvent list.
    """

    def __init__(self, config):
        self.config         = config
        self.frame_size_s   = config.frame_size_ms  / 1000.0
        self.hop_size_s     = config.hop_size_ms    / 1000.0
        self.onset_window_s = config.onset_window_ms / 1000.0

    def extract(
        self,
        note_events: List[NoteEvent],
        duration:    float,
    ) -> Tuple[np.ndarray, List[float], List[Tuple[float, int, str]]]:
        """
        Extract frame-level features for the whole piece.

        Returns
        -------
        features     : np.ndarray, shape (n_frames, feature_dim)
                       feature_dim = 12*4 + 88 + 1 = 137
        frame_times  : list of frame centre times in seconds
        key_sequence : list of (time, key_idx, mode) estimates
        """
        # Frame centre times
        frame_centres = []
        t = self.frame_size_s / 2.0
        while t < duration + self.frame_size_s:
            frame_centres.append(t)
            t += self.hop_size_s

        # Key sequence (uses a wider context window)
        logger.debug("Estimating key sequence …")
        key_seq = estimate_key_sequence(
            note_events, duration,
            context_s=4.0, hop_s=self.hop_size_s
        )

        rows = []
        for fc in frame_centres:
            fs = fc - self.frame_size_s / 2.0
            fe = fc + self.frame_size_s / 2.0

            f = extract_frame_features(
                note_events,
                frame_start=fs,
                frame_end=fe,
                onset_window=self.onset_window_s,
                use_velocity=self.config.use_velocity_weighting,
                use_duration=self.config.use_duration_weighting,
            )

            # Bass pitch class as one-hot (12-dim) — richer than scalar
            bass_onehot = np.zeros(12, dtype=np.float32)
            if f['bass_pitch_class'] >= 0:
                bass_onehot[f['bass_pitch_class']] = 1.0

            # Concatenate into feature vector: 12+12+12+12+12+88 = 148 dims
            # (velocity + duration + onset + binary + bass_onehot + octave)
            row = np.concatenate([
                f['velocity_chroma'],   # 12
                f['duration_chroma'],   # 12
                f['onset_chroma'],      # 12
                f['binary_chroma'],     # 12
                bass_onehot,            # 12
                f['octave_profile'],    # 88
            ])
            rows.append(row)

        features    = np.stack(rows, axis=0).astype(np.float32)
        logger.info("Extracted features: shape=%s, duration=%.2fs", features.shape, duration)
        return features, frame_centres, key_seq
