"""
Evaluation — MIREX / ISMIR Chord Metrics
==========================================
Computes all standard MIR chord evaluation metrics:

  1. Root accuracy           — correct root regardless of quality
  2. MIREX thirds            — root + major/minor quality
  3. MIREX full              — complete chord label match
  4. Over-segmentation rate  — excess chord boundary insertions
  5. Under-segmentation rate — missed chord boundaries

Reference format:
  List of {'start': float, 'end': float, 'chord': str}

Uses mir_eval.chord when available, falls back to internal implementation.
"""

import logging
from typing import List, Optional, Tuple

import numpy as np

from configs.config import (
    MIREX_THIRDS_MAP,
    PITCH_CLASSES,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Chord parsing helpers
# ---------------------------------------------------------------------------

def parse_chord_label(label: str) -> Tuple[Optional[int], Optional[str]]:
    """
    Parse a chord label like 'C#:min7' or 'Am' or 'N'.
    Returns (root_idx, quality_str) or (None, None) for 'N'.
    """
    if label in ('N', 'X', '', 'n'):
        return None, None

    # Handle shorthand: Am → A:min, Cmaj → C:maj
    if ':' in label:
        root_str, quality = label.split(':', 1)
    else:
        # Try to parse e.g. 'Am', 'Fmaj7', 'G#dim'
        root_str = label[:2] if len(label) > 1 and label[1] in ('#', 'b') else label[:1]
        quality  = label[len(root_str):] or 'maj'
        # Normalise quality shorthands
        quality = _normalise_quality(quality)

    if root_str not in PITCH_CLASSES:
        # Try flat notation: Bb → A#
        root_str = _flat_to_sharp(root_str)
    if root_str not in PITCH_CLASSES:
        return None, None

    root_idx = PITCH_CLASSES.index(root_str)
    quality  = _normalise_quality(quality)
    return root_idx, quality


def _normalise_quality(q: str) -> str:
    aliases = {
        'm':    'min', 'minor': 'min', 'M': 'maj', 'major': 'maj',
        'maj7': 'maj7', 'm7': 'min7', '7': 'dom7', 'dim7': 'dim7',
        'dim':  'dim',  'aug': 'aug',  'sus4': 'sus4', 'sus2': 'sus2',
        'mmaj7': 'min_maj7', 'hdim7': 'dim7',
        '': 'maj',
    }
    return aliases.get(q, q)


def _flat_to_sharp(root: str) -> str:
    flat_map = {'Cb': 'B', 'Db': 'C#', 'Eb': 'D#', 'Fb': 'E',
                'Gb': 'F#', 'Ab': 'G#', 'Bb': 'A#'}
    return flat_map.get(root, root)


# ---------------------------------------------------------------------------
# Comparison functions
# ---------------------------------------------------------------------------

def chords_match_root(pred: str, ref: str) -> bool:
    p_root, _ = parse_chord_label(pred)
    r_root, _ = parse_chord_label(ref)
    if p_root is None or r_root is None:
        return pred == ref == 'N'
    return p_root == r_root


def chords_match_thirds(pred: str, ref: str) -> bool:
    """Root + major/minor quality match (MIREX 'thirds' metric)."""
    p_root, p_q = parse_chord_label(pred)
    r_root, r_q = parse_chord_label(ref)
    if p_root is None or r_root is None:
        return pred.startswith('N') and ref.startswith('N')
    if p_root != r_root:
        return False
    p_group = MIREX_THIRDS_MAP.get(p_q, p_q)
    r_group = MIREX_THIRDS_MAP.get(r_q, r_q)
    return p_group == r_group


def chords_match_full(pred: str, ref: str) -> bool:
    """Exact chord label match (MIREX 'full' metric)."""
    p_root, p_q = parse_chord_label(pred)
    r_root, r_q = parse_chord_label(ref)
    if p_root is None and r_root is None:
        return True
    if p_root is None or r_root is None:
        return False
    return p_root == r_root and p_q == r_q


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_wcsr(
    pred_segments: List[dict],
    ref_segments:  List[dict],
    match_fn,
    duration: Optional[float] = None,
) -> float:
    """
    Weighted Chord Symbol Recall (WCSR): duration-weighted frame accuracy.

    Parameters
    ----------
    pred_segments / ref_segments : list of {'start', 'end', 'chord'}
    match_fn : callable(pred_str, ref_str) → bool
    duration : total audio duration (auto-computed if None)
    """
    if not ref_segments:
        return 0.0

    if duration is None:
        duration = max(
            max(s['end'] for s in pred_segments),
            max(s['end'] for s in ref_segments)
        )

    # Sample at 10 ms resolution
    dt        = 0.010
    times     = np.arange(0, duration, dt)
    total     = 0.0
    correct   = 0.0

    def get_chord_at(segments, t):
        for seg in segments:
            if seg['start'] <= t < seg['end']:
                return seg['chord']
        return 'N'

    for t in times:
        pred_ch = get_chord_at(pred_segments, t)
        ref_ch  = get_chord_at(ref_segments,  t)
        if match_fn(pred_ch, ref_ch):
            correct += dt
        total += dt

    return correct / total if total > 0 else 0.0


def compute_segmentation_rates(
    pred_segments: List[dict],
    ref_segments:  List[dict],
    tolerance: float = 0.35,
) -> Tuple[float, float]:
    """
    Over- and under-segmentation rates.

    tolerance : seconds within which a boundary is considered "hit"

    Returns
    -------
    (over_segmentation_rate, under_segmentation_rate)
    """
    def get_boundaries(segs):
        return set(round(s['start'], 3) for s in segs if s['start'] > 0)

    pred_bounds = sorted(get_boundaries(pred_segments))
    ref_bounds  = sorted(get_boundaries(ref_segments))

    def near(b, others):
        return any(abs(b - o) <= tolerance for o in others)

    # Precision counts predicted boundaries backed by a reference boundary and recall
    # counts reference boundaries that were found, so both stay within [0, 1].
    # With no boundaries on a side there is nothing to get wrong on that side.
    precision = (sum(near(pb, ref_bounds) for pb in pred_bounds) / len(pred_bounds)
                 if pred_bounds else 1.0)  # 1 - over-seg
    recall    = (sum(near(rb, pred_bounds) for rb in ref_bounds) / len(ref_bounds)
                 if ref_bounds else 1.0)   # 1 - under-seg

    over_seg  = 1.0 - precision
    under_seg = 1.0 - recall
    return over_seg, under_seg


# ---------------------------------------------------------------------------
# Full evaluation report
# ---------------------------------------------------------------------------

class ChordEvaluator:

    def evaluate(
        self,
        pred_segments: List[dict],
        ref_segments:  List[dict],
        duration: Optional[float] = None,
        verbose:  bool = True,
    ) -> dict:
        """
        Compute all 5 standard MIR chord metrics.

        Returns dict with keys:
          root_acc, thirds_acc, full_acc, over_seg, under_seg
        """
        root_acc   = compute_wcsr(pred_segments, ref_segments, chords_match_root,   duration)
        thirds_acc = compute_wcsr(pred_segments, ref_segments, chords_match_thirds,  duration)
        full_acc   = compute_wcsr(pred_segments, ref_segments, chords_match_full,    duration)
        over_seg, under_seg = compute_segmentation_rates(pred_segments, ref_segments)

        results = {
            'root_accuracy':         root_acc,
            'mirex_thirds_accuracy': thirds_acc,
            'mirex_full_accuracy':   full_acc,
            'over_segmentation':     over_seg,
            'under_segmentation':    under_seg,
        }

        if verbose:
            logger.info("=" * 50)
            logger.info("Chord Evaluation Results")
            logger.info("-" * 50)
            logger.info("Root accuracy          : %.1f%%", root_acc   * 100)
            logger.info("MIREX thirds accuracy  : %.1f%%", thirds_acc * 100)
            logger.info("MIREX full accuracy    : %.1f%%", full_acc   * 100)
            logger.info("Over-segmentation rate : %.1f%%", over_seg   * 100)
            logger.info("Under-segmentation rate: %.1f%%", under_seg  * 100)
            logger.info("=" * 50)

        return results

    def evaluate_mir_eval(
        self,
        pred_segments: List[dict],
        ref_segments:  List[dict],
    ) -> dict:
        """Use mir_eval library if available for official MIREX numbers."""
        try:
            import mir_eval
            ref_ivs  = np.array([[s['start'], s['end']] for s in ref_segments])
            ref_labs = [s['chord'] for s in ref_segments]
            pred_ivs = np.array([[s['start'], s['end']] for s in pred_segments])
            pred_labs = [s['chord'] for s in pred_segments]

            ref_ivs, ref_labs   = mir_eval.util.adjust_intervals(
                ref_ivs, ref_labs, 0.0, ref_ivs[-1, 1], mir_eval.chord.NO_CHORD, mir_eval.chord.NO_CHORD)
            pred_ivs, pred_labs = mir_eval.util.adjust_intervals(
                pred_ivs, pred_labs, 0.0, ref_ivs[-1, 1], mir_eval.chord.NO_CHORD, mir_eval.chord.NO_CHORD)

            durations, comparisons = mir_eval.util.match_events(ref_ivs, pred_ivs, 0.0)

            scores = {}
            for metric in ['root', 'thirds', 'triads', 'tetrads', 'majmin', 'mirex']:
                fn = getattr(mir_eval.chord, metric)
                scores[metric] = mir_eval.chord.weighted_accuracy(
                    fn(ref_labs, pred_labs), durations
                )
            return scores

        except ImportError:
            logger.warning("mir_eval not installed. Using internal metrics.")
            return self.evaluate(pred_segments, ref_segments, verbose=False)
