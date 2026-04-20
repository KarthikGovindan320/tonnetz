"""
Stage 3c–3d — Chord Template Matching + Post-Processing
=========================================================
Two complementary estimators:

1. TemplateChordEstimator  — fast, interpretable, no GPU required
   Uses cosine similarity against all chord templates. Good baseline and
   useful for initialising the neural model's transition priors.

2. ChordPostProcessor      — temporal smoothing and consistency enforcement
   Applies to the output of EITHER the template or neural estimator.
   - Median filter
   - Minimum duration gating
   - Key-aware transition prior via Viterbi smoothing
"""

from typing import List, Optional, Tuple

import numpy as np

from chord_estimation.features import get_key_at_time
from configs.config import (
    CHORD2IDX,
    CHORD_QUALITIES,
    CHORD_TEMPLATES,
    IDX2CHORD,
    NO_CHORD_IDX,
    NUM_QUALITIES,
    NUM_ROOTS,
)

# ---------------------------------------------------------------------------
# Chord template matrix
# ---------------------------------------------------------------------------

def build_template_matrix(binary: bool = False) -> np.ndarray:
    """
    Build (VOCAB_SIZE, 12) template matrix.
    Each row is the chroma template for one chord (all roots × all qualities).
    Last row is the no-chord template (zeros).
    """
    n_chords = NUM_ROOTS * NUM_QUALITIES
    T        = np.zeros((n_chords + 1, 12), dtype=np.float32)

    for q_idx, quality in enumerate(CHORD_QUALITIES):
        intervals = CHORD_TEMPLATES[quality]
        for root in range(12):
            chord_idx = root * NUM_QUALITIES + q_idx
            template  = np.zeros(12)
            for interval in intervals:
                template[(root + interval) % 12] = 1.0
            if not binary:
                # Weight the root and fifth more heavily
                template[root % 12]       += 0.5   # root emphasis
                template[(root + 7) % 12] += 0.2   # fifth emphasis
            T[chord_idx] = template / (template.sum() + 1e-8)

    # No-chord template stays zero
    return T


TEMPLATE_MATRIX = build_template_matrix(binary=False)


# ---------------------------------------------------------------------------
# Template-based estimator
# ---------------------------------------------------------------------------

class TemplateChordEstimator:
    """
    Cosine similarity chord estimation using chroma vectors.
    Fast, fully interpretable. Use as a baseline or fallback.
    """

    def __init__(self, no_chord_threshold: float = 0.15):
        # Unit-length rows make the dot product below a true cosine similarity. With the
        # sum-normalised rows of TEMPLATE_MATRIX, every chord whose notes are a subset of
        # the active notes scores the same (a C major triad tied with the C power chord).
        norms                   = np.linalg.norm(TEMPLATE_MATRIX, axis=1, keepdims=True)
        self.templates          = TEMPLATE_MATRIX / np.where(norms > 0, norms, 1.0)  # (VOCAB_SIZE, 12)
        self.no_chord_threshold = no_chord_threshold

    def estimate_frame(self, chroma: np.ndarray) -> Tuple[int, float]:
        """
        Estimate chord for a single chroma vector.

        Returns
        -------
        (chord_idx, confidence)
        """
        chroma_norm = chroma / (np.linalg.norm(chroma) + 1e-8)
        sims        = self.templates[:-1] @ chroma_norm  # exclude no-chord row
        best_idx    = int(np.argmax(sims))
        confidence  = float(sims[best_idx])

        if confidence < self.no_chord_threshold or chroma.sum() < 1e-6:
            return NO_CHORD_IDX, 0.0

        return best_idx, confidence

    def estimate_sequence(
        self,
        features:     np.ndarray,
        frame_times:  List[float],
        key_sequence: Optional[List] = None,
        use_key_bias: bool = True,
    ) -> List[Tuple[float, str, float]]:
        """
        Estimate chords for a full feature sequence.

        Parameters
        ----------
        features    : (n_frames, feature_dim) — uses velocity_chroma (first 12 dims)
        frame_times : list of frame centre times
        key_sequence: output of estimate_key_sequence (optional, for key bias)

        Returns
        -------
        List of (time, chord_label, confidence) tuples.
        """
        results = []

        for _i, (feat, t) in enumerate(zip(features, frame_times)):
            # Use velocity_chroma (first 12 features)
            chroma = feat[:12]

            # Key-aware bias: penalise out-of-key chords
            if use_key_bias and key_sequence:
                key_root, key_mode = get_key_at_time(key_sequence, t)
                chord_idx, conf    = self._estimate_with_key_bias(chroma, key_root, key_mode)
            else:
                chord_idx, conf = self.estimate_frame(chroma)

            label = IDX2CHORD.get(chord_idx, 'N')
            results.append((t, label, conf))

        return results

    def _estimate_with_key_bias(
        self,
        chroma:   np.ndarray,
        key_root: int,
        key_mode: str,
    ) -> Tuple[int, float]:
        """
        Score chords with a mild prior favouring in-key chords.
        In-key chords get a +10% similarity bonus.
        """
        in_key_chords = _get_in_key_chords(key_root, key_mode)

        chroma_norm = chroma / (np.linalg.norm(chroma) + 1e-8)
        sims        = self.templates[:-1] @ chroma_norm

        # Apply in-key bonus
        for chord_idx in in_key_chords:
            if chord_idx < len(sims):
                sims[chord_idx] *= 1.1

        best_idx   = int(np.argmax(sims))
        confidence = float(sims[best_idx])

        if confidence < self.no_chord_threshold or chroma.sum() < 1e-6:
            return NO_CHORD_IDX, 0.0

        return best_idx, confidence


def _get_in_key_chords(key_root: int, key_mode: str) -> List[int]:
    """
    Return list of chord indices that are diatonic to the given key.
    Major key: I ii iii IV V vi vii°
    Minor key: i ii° III iv v VI VII
    """
    if key_mode == 'major':
        scale_degrees = [0, 2, 4, 5, 7, 9, 11]  # major scale intervals
        qualities     = ['maj', 'min', 'min', 'maj', 'dom7', 'min', 'dim']
    else:
        scale_degrees = [0, 2, 3, 5, 7, 8, 10]  # natural minor
        qualities     = ['min', 'dim', 'maj', 'min', 'min', 'maj', 'dom7']

    chord_indices = []
    for degree, quality in zip(scale_degrees, qualities):
        root    = (key_root + degree) % 12
        q_idx   = CHORD_QUALITIES.index(quality) if quality in CHORD_QUALITIES else 0
        idx     = root * NUM_QUALITIES + q_idx
        chord_indices.append(idx)

    return chord_indices


# ---------------------------------------------------------------------------
# Post-processor
# ---------------------------------------------------------------------------

class ChordPostProcessor:
    """
    Temporal consistency post-processing for any chord label sequence.
    """

    def __init__(self, config):
        self.config       = config
        self.min_dur_s    = config.min_chord_duration_ms / 1000.0
        self.median_win_s = config.median_filter_ms / 1000.0
        self.conf_thresh  = config.confidence_threshold

    def process(
        self,
        predictions:  List[Tuple[float, str, float]],  # (time, label, confidence)
        hop_size_s:   float = 0.05,
    ) -> List[Tuple[float, str, float]]:
        """
        Full post-processing pipeline.

        1. Convert labels to indices
        2. Median filter
        3. Minimum duration gating
        4. Re-convert to labels

        Returns
        -------
        List of (time, label, confidence) after smoothing.
        """
        if not predictions:
            return predictions

        times   = [p[0] for p in predictions]
        labels  = [p[1] for p in predictions]
        confs   = [p[2] for p in predictions]

        indices = np.array([CHORD2IDX.get(label, NO_CHORD_IDX) for label in labels])
        confs_a = np.array(confs)

        # 1. Median filter (mode filter on integer labels)
        win_frames = max(1, int(round(self.median_win_s / hop_size_s)))
        if win_frames > 1:
            indices = _mode_filter(indices, win_frames)

        # 2. Minimum duration gating: merge short segments into neighbours
        if self.min_dur_s > 0 and hop_size_s > 0:
            min_frames = max(1, int(round(self.min_dur_s / hop_size_s)))
            indices    = _remove_short_segments(indices, min_frames)

        # 3. Confidence gating: mark low-confidence frames as 'N'
        indices[confs_a < self.conf_thresh] = NO_CHORD_IDX

        # Re-build output
        result = [(t, IDX2CHORD.get(int(idx), 'N'), float(c))
                  for t, idx, c in zip(times, indices, confs_a)]
        return result

    def to_segments(
        self,
        predictions: List[Tuple[float, str, float]],
        hop_size_s:  float = 0.05,
        audio_duration: Optional[float] = None,
    ) -> List[dict]:
        """
        Convert frame-level predictions to chord segments (start, end, chord).

        Returns
        -------
        List of {'start': float, 'end': float, 'chord': str, 'confidence': float}
        """
        if not predictions:
            return []

        segments = []
        seg_start = predictions[0][0]
        seg_label = predictions[0][1]
        seg_confs = [predictions[0][2]]

        for t, label, conf in predictions[1:]:
            if label != seg_label:
                segments.append({
                    'start':      seg_start,
                    'end':        t,
                    'chord':      seg_label,
                    'confidence': float(np.mean(seg_confs)),
                })
                seg_start = t
                seg_label = label
                seg_confs = [conf]
            else:
                seg_confs.append(conf)

        # Last segment
        end = audio_duration if audio_duration else predictions[-1][0] + hop_size_s
        if end > seg_start:
            segments.append({
                'start':      seg_start,
                'end':        end,
                'chord':      seg_label,
                'confidence': float(np.mean(seg_confs)),
            })

        # Clamp all segment ends to audio_duration and drop zero-length segments
        if audio_duration:
            clamped = []
            for seg in segments:
                seg['end'] = min(seg['end'], audio_duration)
                if seg['end'] > seg['start']:
                    clamped.append(seg)
            segments = clamped

        return segments


# ---------------------------------------------------------------------------
# Filter helpers
# ---------------------------------------------------------------------------

def _mode_filter(arr: np.ndarray, window: int) -> np.ndarray:
    """Apply mode (most-frequent) filter over a 1D integer array."""
    from scipy.ndimage import generic_filter
    from scipy.stats import mode as scipy_mode

    def _mode(x):
        return int(scipy_mode(x, keepdims=False).mode)

    return generic_filter(arr.astype(float), _mode, size=window).astype(int)


def _remove_short_segments(arr: np.ndarray, min_frames: int) -> np.ndarray:
    """
    Remove chord segments shorter than min_frames by merging into
    the longer neighbouring segment.
    """
    if len(arr) == 0:
        return arr

    result  = arr.copy()
    changed = True

    while changed:
        changed = False
        i = 0
        while i < len(result):
            # Find segment run
            label = result[i]
            j     = i
            while j < len(result) and result[j] == label:
                j += 1
            seg_len = j - i

            if seg_len < min_frames and seg_len > 0:
                # Merge into longer neighbour
                left_len  = i         # length of segment to the left
                right_len = len(result) - j

                if i == 0:
                    result[i:j] = result[j] if j < len(result) else NO_CHORD_IDX
                elif j >= len(result):
                    result[i:j] = result[i - 1]
                elif left_len >= right_len:
                    result[i:j] = result[i - 1]
                else:
                    result[i:j] = result[j]
                changed = True
            i = j

    return result
