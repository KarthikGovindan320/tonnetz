"""
Central configuration for the Piano Chord Estimation pipeline.
All hyperparameters, paths, and model settings live here.
"""

from dataclasses import dataclass, field
from typing import Optional

import torch

# ---------------------------------------------------------------------------
# Audio constants
# ---------------------------------------------------------------------------

SAMPLE_RATE        = 44100   # Demucs & piano transcription both expect 44.1 kHz
PIANO_LOW_HZ       = 27.5    # A0  — lowest piano note
PIANO_HIGH_HZ      = 4186.0  # C8  — highest piano note
PIANO_MIDI_LOW     = 21      # A0  in MIDI
PIANO_MIDI_HIGH    = 108     # C8  in MIDI
NUM_PIANO_KEYS     = 88

# ---------------------------------------------------------------------------
# Chord vocabulary
# ---------------------------------------------------------------------------

PITCH_CLASSES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# Interval patterns (semitones above root)
CHORD_TEMPLATES = {
    'maj':    [0, 4, 7],
    'min':    [0, 3, 7],
    'dom7':   [0, 4, 7, 10],
    'maj7':   [0, 4, 7, 11],
    'min7':   [0, 3, 7, 10],
    'dim':    [0, 3, 6],
    'dim7':   [0, 3, 6, 9],
    'aug':    [0, 4, 8],
    'sus2':   [0, 2, 7],
    'sus4':   [0, 5, 7],
    'min_maj7': [0, 3, 7, 11],
    'dom7b5': [0, 4, 6, 10],
    'dom7s5': [0, 4, 8, 10],
    'maj9':   [0, 4, 7, 11, 14],
    'min9':   [0, 3, 7, 10, 14],
    'dom9':   [0, 4, 7, 10, 14],
    'dom7b9': [0, 4, 7, 10, 13],
    'dom7s9': [0, 4, 7, 10, 15],
    'dom7s11':[0, 4, 7, 10, 18],
    'maj11':  [0, 4, 7, 11, 14, 17],
    'min11':  [0, 3, 7, 10, 14, 17],
    'maj13':  [0, 4, 7, 11, 14, 21],
    'min13':  [0, 3, 7, 10, 14, 21],
    'dom13':  [0, 4, 7, 10, 14, 21],
    '5':      [0, 7],   # power chord
}

# Full vocab: 12 roots × len(CHORD_TEMPLATES) qualities + 'N' (no chord)
CHORD_QUALITIES = list(CHORD_TEMPLATES.keys())
NUM_ROOTS       = 12
NUM_QUALITIES   = len(CHORD_QUALITIES)
# Total classes: 12 × 25 qualities + 1 no-chord = 301
VOCAB_SIZE      = NUM_ROOTS * NUM_QUALITIES + 1
NO_CHORD_IDX    = VOCAB_SIZE - 1

# Build index mappings
def build_chord_vocab():
    idx2chord = {}
    chord2idx = {}
    i = 0
    for _root_idx, root in enumerate(PITCH_CLASSES):
        for quality in CHORD_QUALITIES:
            label = f"{root}:{quality}"
            idx2chord[i] = label
            chord2idx[label] = i
            i += 1
    idx2chord[NO_CHORD_IDX] = 'N'
    chord2idx['N'] = NO_CHORD_IDX
    return idx2chord, chord2idx

IDX2CHORD, CHORD2IDX = build_chord_vocab()

# MIREX evaluation groupings
MIREX_THIRDS_MAP = {
    'maj': 'maj', 'maj7': 'maj', 'maj9': 'maj', 'maj11': 'maj', 'maj13': 'maj',
    'min': 'min', 'min7': 'min', 'min9': 'min', 'min11': 'min', 'min13': 'min',
    'dom7': 'dom', 'dom9': 'dom', 'dom7b9': 'dom', 'dom7s9': 'dom',
    'dom7s11': 'dom', 'dom13': 'dom', 'dom7b5': 'dom', 'dom7s5': 'dom',
    'dim': 'dim', 'dim7': 'dim',
    'aug': 'aug',
    'sus2': 'sus', 'sus4': 'sus',
    '5': '5',
    'min_maj7': 'min',
}


# ---------------------------------------------------------------------------
# Key estimation
# ---------------------------------------------------------------------------

# Krumhansl–Schmuckler key profiles
KK_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KK_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

# Tonal chord transition probabilities (major key, I–VII scale degrees)
# Simplified from corpus statistics; rows = from, cols = to (0-indexed scale degrees)
MAJOR_TRANSITION_PROBS = [
    # I    II   III  IV   V    VI   VII
    [0.10, 0.06, 0.04, 0.18, 0.22, 0.14, 0.06],  # from I
    [0.08, 0.04, 0.02, 0.08, 0.16, 0.06, 0.04],  # from II
    [0.04, 0.04, 0.02, 0.08, 0.10, 0.08, 0.02],  # from III
    [0.16, 0.06, 0.02, 0.06, 0.20, 0.10, 0.04],  # from IV
    [0.24, 0.04, 0.02, 0.10, 0.06, 0.08, 0.08],  # from V
    [0.10, 0.08, 0.06, 0.10, 0.14, 0.04, 0.02],  # from VI
    [0.16, 0.02, 0.02, 0.04, 0.14, 0.04, 0.02],  # from VII
]


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class SeparationConfig:
    model_name: str = "htdemucs_6s"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    shifts: int = 1          # test-time augmentation shifts (more = slower but better)
    overlap: float = 0.25    # segment overlap ratio
    jobs: int = 0            # parallel jobs (0 = auto)
    high_pass_hz: float = PIANO_LOW_HZ
    low_pass_hz: float = 5000.0


@dataclass
class TranscriptionConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    onset_threshold: float = 0.3
    offset_threshold: float = 0.3
    frame_threshold: float = 0.1
    pedal_offset_threshold: float = 0.2
    # Domain-adaptation: if True, use model fine-tuned on separated audio
    use_adapted_model: bool = False
    adapted_model_path: Optional[str] = None


@dataclass
class FeatureConfig:
    frame_size_ms: float = 100.0   # chord frame size in milliseconds
    hop_size_ms: float = 50.0      # hop between frames
    use_velocity_weighting: bool = True
    use_duration_weighting: bool = True
    use_onset_chroma: bool = True
    onset_window_ms: float = 50.0  # window around onsets for onset-chroma


@dataclass
class ChordModelConfig:
    input_dim: int = 12 * 5 + 88  # 5 chroma blocks (incl. bass) × 12 + 88-key octave profile = 148
    hidden_dim: int = 512
    num_layers: int = 4
    num_heads: int = 8
    dropout: float = 0.1
    vocab_size: int = VOCAB_SIZE
    use_key_conditioning: bool = True
    key_embed_dim: int = 32
    # Hierarchical heads
    use_hierarchical_output: bool = True


@dataclass
class PostProcessConfig:
    min_chord_duration_ms: float = 200.0   # kill segments shorter than this
    median_filter_ms: float = 300.0        # temporal smoothing window
    use_viterbi: bool = True
    use_key_prior: bool = True
    confidence_threshold: float = 0.15    # below this → mark as uncertain


@dataclass
class PipelineConfig:
    separation:    SeparationConfig    = field(default_factory=SeparationConfig)
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    features:      FeatureConfig       = field(default_factory=FeatureConfig)
    chord_model:   ChordModelConfig    = field(default_factory=ChordModelConfig)
    post_process:  PostProcessConfig   = field(default_factory=PostProcessConfig)
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir: str = "./output"
    verbose: bool = True
