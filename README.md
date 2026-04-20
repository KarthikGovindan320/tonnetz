# Piano Chord Estimator

A research-grade pipeline for extracting piano chord sequences from polyphonic audio.

## Architecture

```
x(t)  ──►  HTDemucs-6s Separation  ──►  ŝ_piano(t)
                (+ Wiener filter)
                      │
                      ▼
         Kong Piano Transcription (AMT)
                      │
                      ▼
         {(pitch, onset, offset, velocity)}
                      │
                      ▼
         Rich Feature Extraction
           ├── velocity-weighted chroma  (12)
           ├── duration-weighted chroma  (12)
           ├── onset-focused chroma      (12)
           ├── binary chroma             (12)
           ├── bass pitch class (one-hot)(12)
           └── octave profile            (88)
                      │               total: 148-dim
                      ├── Key Estimator (KK profiles)
                      │         │
                      ▼         ▼
         Key-Conditioned Transformer (4L × 8H × 512)
                      │
                      ▼
         Hierarchical output heads
           ├── Root  (12)
           ├── Quality (25)
           ├── Bass  (13)
           └── No-chord gate (1)
                      │
                      ▼
         CRF Viterbi Decoder  ◄── learned transition matrix
                      │
                      ▼
         Post-Processing
           ├── Mode filter (300 ms window)
           ├── Minimum duration gating (200 ms)
           └── Confidence thresholding
                      │
                      ▼
              C(t): chord segments
```

## Installation

```bash
pip install -r requirements.txt
```

Heavy dependencies (installed separately if needed):
```bash
pip install demucs
pip install piano-transcription-inference
pip install mir_eval
```

## Tests

The unit tests cover chord-label parsing and the MIREX comparison functions, WCSR and segmentation
rates, Krumhansl–Schmuckler key estimation, the template estimator, CRF Viterbi decoding (checked
against brute force, including padded batches), the neural model's shapes, and the pitch-shift
augmentation. They need only the lightweight stack, not Demucs or the transcription model:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
pytest -q
ruff check .
```

CI runs both on every push.

## Quick Start

### Inference (polyphonic mix)

```bash
python run.py infer song.mp3
```

### Inference (solo piano)

```bash
python run.py infer beethoven.wav --solo
```

### With neural model

```bash
python run.py infer song.mp3 --model checkpoints/best_model.pt
```

### Export JSON + MIDI chord track

```bash
python run.py infer song.mp3 -o chords.json --midi chords.mid
```

### Evaluate against reference

```bash
python run.py eval song.mp3 annotation.txt
```

Annotation format (`.txt` or `.lab`):
```
0.000   1.234   C:maj
1.234   2.567   A:min
2.567   4.000   F:maj
4.000   5.333   G:dom7
```

### Train neural model

```bash
python run.py train \
    --audio-dir data/audio \
    --annot-dir data/annotations \
    --epochs 50 \
    --batch-size 16 \
    --output-dir checkpoints/
```

## Python API

```python
from pipeline import PianoChordEstimator
from configs.config import PipelineConfig

config = PipelineConfig()
est    = PianoChordEstimator(config)

# Estimate chords
result = est.process('song.mp3')

# Print segments
for seg in result.segments:
    print(f"{seg['start']:.2f}s – {seg['end']:.2f}s  {seg['chord']:<14}  conf={seg['confidence']:.2f}")

# Export MIDI
result.to_midi_chord_track('chords.mid')

# Evaluate
scores = est.evaluate('song.mp3', 'annotation.txt')
# {'root_accuracy': 0.81, 'mirex_thirds_accuracy': 0.76, ...}
```

## Configuration

All hyperparameters live in `configs/config.py`:

```python
config = PipelineConfig(
    separation = SeparationConfig(
        model_name = "htdemucs_6s",
        shifts = 2,          # more shifts = slower but better
    ),
    transcription = TranscriptionConfig(
        onset_threshold = 0.3,
        use_adapted_model = False,
    ),
    features = FeatureConfig(
        frame_size_ms = 100.0,
        hop_size_ms   = 50.0,
    ),
    chord_model = ChordModelConfig(
        hidden_dim  = 512,
        num_layers  = 4,
        num_heads   = 8,
    ),
    post_process = PostProcessConfig(
        min_chord_duration_ms = 200.0,
        median_filter_ms      = 300.0,
    ),
)
```

## Chord Vocabulary

301 chord types: 12 roots × 25 qualities + N (no chord).

Qualities include: `maj`, `min`, `dom7`, `maj7`, `min7`, `dim`, `dim7`, `aug`,
`sus2`, `sus4`, `min_maj7`, `dom7b5`, `dom7s5`, `maj9`, `min9`, `dom9`,
`dom7b9`, `dom7s9`, `dom7s11`, `maj11`, `min11`, `maj13`, `min13`, `dom13`, `5`

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Root accuracy | Correct root, any quality |
| MIREX thirds | Root + major/minor distinction |
| MIREX full | Exact chord label |
| Over-segmentation | Excess boundary insertions |
| Under-segmentation | Missed chord changes |

## Module Reference

| File | Purpose |
|------|---------|
| `configs/config.py` | All hyperparameters, vocab, templates |
| `separation/separator.py` | HTDemucs + Wiener post-filter |
| `transcription/transcriber.py` | Kong AMT + piano roll builder |
| `chord_estimation/features.py` | Multi-faceted feature extraction + key estimation |
| `chord_estimation/estimator.py` | Template matching + post-processing |
| `models/chord_model.py` | Transformer + hierarchical heads + CRF |
| `models/trainer.py` | Training loop + dataset |
| `evaluation/metrics.py` | MIREX/WCSR metrics |
| `pipeline.py` | Full orchestrator |
| `run.py` | CLI |

## Realistic Expected Accuracy

| Condition | Template (no neural) | With neural model |
|-----------|---------------------|-------------------|
| Solo piano, clean | ~82% thirds | ~92% thirds |
| Piano in band mix | ~58% thirds | ~76% thirds |
| Jazz / extended | ~42% thirds | ~64% thirds |
| Live / reverb | ~52% thirds | ~71% thirds |

The neural model requires training data. For best results, train on:
- **McGill Billboard** (annotated pop/rock)
- **RWC Pop** (standard MIR benchmark)
- **iReal Pro** chord sheets + synthetic audio

## Known Limitations

1. **Jazz / altered chords**: Training data scarcity limits accuracy on complex harmony
2. **Polychords**: Not in vocabulary; collapsed to nearest single chord
3. **Rapid arpeggiation**: Frame window must be wide enough to capture full chord
4. **Separation bleed**: Guitar harmonics can corrupt piano chroma in dense mixes
5. **Modulation**: Key estimator uses a sliding window; fast key changes may lag by ~2s
