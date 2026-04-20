"""
Visualisation Utilities
========================
Plotting helpers for pipeline debugging and result inspection.
All functions are optional (require matplotlib) and degrade gracefully.
"""

import logging
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    logger.warning("matplotlib not installed — visualisation disabled.")


# ---------------------------------------------------------------------------
# Colour map for chord roots
# ---------------------------------------------------------------------------

ROOT_COLORS = [
    '#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#1abc9c', '#3498db',
    '#9b59b6', '#e91e63', '#00bcd4', '#8bc34a', '#ff5722', '#607d8b',
]

QUALITY_HATCH = {
    'maj': '',   'min': '///', 'dom7': '..', 'maj7': '--',
    'min7': 'xx', 'dim': 'oo', 'aug': '++',
}


def plot_chord_segments(
    segments:       List[dict],
    audio_duration: float,
    title:          str  = "Chord Sequence",
    save_path:      Optional[str] = None,
    show:           bool = False,
    ref_segments:   Optional[List[dict]] = None,
) -> Optional[object]:
    """
    Horizontal bar chart of chord segments, coloured by root.
    If ref_segments provided, draws reference above prediction.
    """
    if not HAS_MPL:
        logger.warning("matplotlib unavailable — skipping plot")
        return None

    from configs.config import PITCH_CLASSES

    n_rows = 2 if ref_segments else 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(16, 3 * n_rows), squeeze=False)
    fig.patch.set_facecolor('#1a1a2e')

    def draw_row(ax, segs, row_title):
        ax.set_facecolor('#16213e')
        ax.set_xlim(0, audio_duration)
        ax.set_ylim(0, 1)
        ax.set_title(row_title, color='white', fontsize=11, pad=6)
        ax.set_xlabel('Time (s)', color='#aaaacc')
        ax.tick_params(colors='#aaaacc')
        for spine in ax.spines.values():
            spine.set_edgecolor('#333355')

        for seg in segs:
            if seg['chord'] == 'N':
                continue
            start    = seg['start']
            dur      = seg['end'] - seg['start']
            chord    = seg['chord']
            conf     = seg.get('confidence', 1.0)

            # Parse root for colour
            try:
                if ':' in chord:
                    root_str = chord.split(':')[0]
                elif len(chord) > 1 and chord[1] == '#':
                    root_str = chord[:2]
                else:
                    root_str = chord[:1]
                root_idx = PITCH_CLASSES.index(root_str) if root_str in PITCH_CLASSES else 0
            except (ValueError, IndexError):
                root_idx = 0

            color   = ROOT_COLORS[root_idx]
            quality = chord.split(':')[1] if ':' in chord else 'maj'
            hatch   = QUALITY_HATCH.get(quality, '')

            rect = mpatches.FancyBboxPatch(
                (start + 0.005, 0.05), dur - 0.01, 0.85,
                boxstyle="round,pad=0.01",
                facecolor=color, edgecolor='#ffffff33',
                alpha=0.65 + conf * 0.3,
                hatch=hatch,
            )
            ax.add_patch(rect)

            # Label
            if dur > audio_duration / 40:
                ax.text(
                    start + dur / 2, 0.5, chord,
                    ha='center', va='center',
                    fontsize=max(6, min(10, dur * 35)),
                    color='white', fontweight='bold',
                    clip_on=True,
                )

    draw_row(axes[0][0], segments, f"Predicted — {title}")
    if ref_segments:
        draw_row(axes[1][0], ref_segments, "Reference")

    # Root legend
    legend_patches = [
        mpatches.Patch(color=ROOT_COLORS[i], label=PITCH_CLASSES[i])
        for i in range(12)
    ]
    axes[0][0].legend(
        handles=legend_patches, loc='upper right', ncol=12,
        fontsize=7, framealpha=0.3, labelcolor='white',
        facecolor='#1a1a2e',
    )

    plt.tight_layout(pad=1.0)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
        logger.info("Saved chord plot: %s", save_path)

    if show:
        plt.show()

    return fig


def plot_piano_roll(
    note_events,
    duration:   float,
    save_path:  Optional[str] = None,
    title:      str = "Piano Roll",
):
    """Visualise detected note events as a piano roll."""
    if not HAS_MPL:
        return None

    fig, ax = plt.subplots(figsize=(16, 5))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')

    for event in note_events:
        key    = event.pitch - 21
        alpha  = 0.4 + (event.velocity / 127.0) * 0.55
        color  = plt.cm.plasma(key / 88.0)
        rect   = mpatches.Rectangle(
            (event.onset, key), event.duration, 0.85,
            linewidth=0, facecolor=color, alpha=alpha
        )
        ax.add_patch(rect)

    ax.set_xlim(0, duration)
    ax.set_ylim(0, 88)
    ax.set_xlabel('Time (s)', color='#8b949e')
    ax.set_ylabel('MIDI key (0=A0)', color='#8b949e')
    ax.set_title(title, color='#c9d1d9')
    ax.tick_params(colors='#8b949e')

    # Octave lines
    for octave in range(9):
        ax.axhline(octave * 12, color='#30363d', linewidth=0.5, zorder=0)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
        logger.info("Saved piano roll: %s", save_path)

    return fig


def plot_chroma(
    features:   np.ndarray,
    frame_times: List[float],
    save_path:  Optional[str] = None,
    title:      str = "Velocity-Weighted Chroma",
):
    """Plot the 12-dim velocity chroma over time."""
    if not HAS_MPL:
        return None

    from configs.config import PITCH_CLASSES

    chroma = features[:, :12].T   # (12, T)

    fig, ax = plt.subplots(figsize=(16, 3))
    fig.patch.set_facecolor('#0d1117')
    im = ax.imshow(
        chroma, aspect='auto', origin='lower',
        extent=[frame_times[0], frame_times[-1], 0, 12],
        cmap='magma', interpolation='nearest',
    )
    ax.set_yticks(np.arange(12) + 0.5)
    ax.set_yticklabels(PITCH_CLASSES, fontsize=8, color='#c9d1d9')
    ax.set_xlabel('Time (s)', color='#8b949e')
    ax.set_title(title, color='#c9d1d9')
    ax.tick_params(colors='#8b949e')
    ax.set_facecolor('#0d1117')
    plt.colorbar(im, ax=ax, label='Strength')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0d1117')

    return fig


def plot_evaluation_scores(
    scores_dict: dict,
    save_path:   Optional[str] = None,
    title:       str = "Chord Evaluation Scores",
):
    """Horizontal bar chart of all 5 evaluation metrics."""
    if not HAS_MPL:
        return None

    metrics = {
        'Root accuracy':          scores_dict.get('root_accuracy', 0),
        'MIREX thirds':           scores_dict.get('mirex_thirds_accuracy', 0),
        'MIREX full':             scores_dict.get('mirex_full_accuracy', 0),
        '1 - Over-seg':          1 - scores_dict.get('over_segmentation', 0),
        '1 - Under-seg':         1 - scores_dict.get('under_segmentation', 0),
    }

    labels = list(metrics.keys())
    values = [v * 100 for v in metrics.values()]
    colors = ['#3498db', '#2ecc71', '#1abc9c', '#e67e22', '#9b59b6']

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')

    bars = ax.barh(labels, values, color=colors, alpha=0.8, edgecolor='#ffffff22')

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f'{val:.1f}%', va='center', color='white', fontsize=9)

    ax.set_xlim(0, 110)
    ax.set_xlabel('Score (%)', color='#aaaacc')
    ax.set_title(title, color='white', fontsize=12)
    ax.tick_params(colors='#aaaacc')
    ax.axvline(100, color='#ffffff22', linestyle='--', linewidth=1)
    for spine in ax.spines.values():
        spine.set_edgecolor('#333355')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')

    return fig
