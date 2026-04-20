"""
Pipeline Orchestrator
======================
Ties together all stages into a single callable PianoChordEstimator class.

Usage (inference):
    from pipeline import PianoChordEstimator
    from configs.config import PipelineConfig

    est = PianoChordEstimator(PipelineConfig())
    result = est.process('song.mp3')

    for seg in result.segments:
        print(f"{seg['start']:.2f}s – {seg['end']:.2f}s  {seg['chord']}")

Usage (training):
    est.train(train_examples, val_examples, epochs=50)
"""

import os
import sys
import logging
import numpy as np
import torch
from pathlib import Path
from typing import List, Optional, Tuple
from dataclasses import dataclass

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

from configs.config import PipelineConfig, VOCAB_SIZE
from separation.separator import PianoSeparator
from transcription.transcriber import KongTranscriber, NoteEvent, build_piano_roll
from chord_estimation.features import FeatureExtractor, estimate_key_sequence
from chord_estimation.estimator import TemplateChordEstimator, ChordPostProcessor
from models.chord_model import ChordEstimationModel
from models.trainer import ChordModelTrainer
from evaluation.metrics import ChordEvaluator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ChordEstimationResult:
    """Output of the full pipeline."""
    segments:       List[dict]          # {'start', 'end', 'chord', 'confidence'}
    frame_preds:    List[Tuple]         # (time, chord_label, confidence)
    key_sequence:   List[Tuple]         # (time, key_idx, mode)
    note_events:    List[NoteEvent]
    stem_confidence: np.ndarray         # per-frame separation confidence
    audio_duration:  float

    def to_midi_chord_track(self, output_path: str):
        """Export chord segments as a MIDI chord track using pretty_midi."""
        try:
            import pretty_midi
        except ImportError:
            logger.warning("pretty_midi not installed. Cannot export MIDI.")
            return

        midi = pretty_midi.PrettyMIDI()
        inst = pretty_midi.Instrument(program=0, name='Chords')

        from configs.config import CHORD_TEMPLATES, CHORD_QUALITIES, PITCH_CLASSES
        for seg in self.segments:
            if seg['chord'] == 'N':
                continue
            try:
                if ':' in seg['chord']:
                    root_str, quality = seg['chord'].split(':', 1)
                else:
                    root_str, quality = seg['chord'], 'maj'

                root_idx  = PITCH_CLASSES.index(root_str)
                intervals = CHORD_TEMPLATES.get(quality, [0, 4, 7])
                for interval in intervals:
                    midi_note = 60 + root_idx + interval  # middle C voicing
                    note = pretty_midi.Note(
                        velocity=80,
                        pitch=midi_note,
                        start=seg['start'],
                        end=seg['end'],
                    )
                    inst.notes.append(note)
            except (ValueError, KeyError):
                continue

        midi.instruments.append(inst)
        midi.write(output_path)
        logger.info("Saved MIDI chord track: %s", output_path)

    def print_summary(self, max_lines: int = 40):
        print(f"\n{'='*55}")
        print(f"  Piano Chord Estimation — {len(self.segments)} chords")
        print(f"  Duration: {self.audio_duration:.1f}s  |  "
              f"Notes: {len(self.note_events)}  |  "
              f"Sep. confidence: {self.stem_confidence.mean():.2f}")
        print(f"{'='*55}")
        for i, seg in enumerate(self.segments[:max_lines]):
            bar  = '█' * int(seg['confidence'] * 20)
            print(f"  {seg['start']:6.2f}s – {seg['end']:6.2f}s   "
                  f"{seg['chord']:<14}  [{bar:<20}] {seg['confidence']:.2f}")
        if len(self.segments) > max_lines:
            print(f"  … and {len(self.segments) - max_lines} more segments")
        print(f"{'='*55}\n")


# ---------------------------------------------------------------------------
# Main estimator class
# ---------------------------------------------------------------------------

class PianoChordEstimator:
    """
    Full piano chord estimation pipeline.
    Supports both template-based (fast) and neural (accurate) inference.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        neural_model_path: Optional[str] = None,
    ):
        self.config = config or PipelineConfig()

        self._separator   = None
        self._transcriber = None
        self._features    = None
        self._estimator   = None
        self._neural_model = None
        self._post_proc   = None
        self._evaluator   = ChordEvaluator()

        self._lazy_init(neural_model_path)

    def _lazy_init(self, neural_model_path: Optional[str]):
        """Initialise modules (deferred so construction is fast)."""
        logger.info("Initialising pipeline components …")

        self._features  = FeatureExtractor(self.config.features)
        self._estimator = TemplateChordEstimator()
        self._post_proc = ChordPostProcessor(self.config.post_process)

        # Neural model — create architecture, optionally load weights
        self._neural_model = ChordEstimationModel(self.config.chord_model)
        self._neural_model.to(self.config.device)

        if neural_model_path and Path(neural_model_path).exists():
            ChordModelTrainer.load_checkpoint(
                neural_model_path, self._neural_model, self.config.device
            )
            self._neural_model.eval()
            logger.info("Loaded neural model from %s", neural_model_path)
        else:
            logger.info("No neural model weights found — using template estimator as primary.")
            self._neural_model = None

    def _ensure_separator(self):
        if self._separator is None:
            self._separator = PianoSeparator(self.config.separation, sr=44100)

    def _ensure_transcriber(self):
        if self._transcriber is None:
            self._transcriber = KongTranscriber(self.config.transcription)

    # ------------------------------------------------------------------
    # Main inference entry point
    # ------------------------------------------------------------------

    def process(
        self,
        audio_path:       str,
        skip_separation:  bool = False,
        use_neural:       bool = True,
    ) -> ChordEstimationResult:
        """
        Full pipeline: audio file → chord segments.

        Parameters
        ----------
        audio_path       : path to audio file (mp3, wav, flac …)
        skip_separation  : set True if input is already solo piano
        use_neural       : use neural model if available, else template

        Returns
        -------
        ChordEstimationResult
        """
        logger.info("Processing: %s", audio_path)

        # ── Stage 1: Load & separate ──────────────────────────────────
        self._ensure_separator()
        raw_audio, sr = PianoSeparator.load_audio(audio_path, target_sr=44100)

        if skip_separation:
            import librosa
            piano_stem, sr2 = librosa.load(audio_path, sr=44100, mono=True)
            stem_confidence  = np.ones(100)
            logger.info("Skipping separation (solo piano mode)")
        else:
            piano_stem, stem_confidence = self._separator.separate(raw_audio, sr)

        audio_duration = len(piano_stem) / 44100.0

        # ── Stage 2: Transcription ────────────────────────────────────
        self._ensure_transcriber()
        note_events = self._transcriber.transcribe(piano_stem, 44100)

        if not note_events:
            logger.warning("No notes detected. Returning empty result.")
            return ChordEstimationResult(
                segments=[], frame_preds=[], key_sequence=[],
                note_events=[], stem_confidence=stem_confidence,
                audio_duration=audio_duration
            )

        # ── Stage 3: Feature extraction ───────────────────────────────
        features, frame_times, key_seq = self._features.extract(
            note_events, audio_duration
        )

        # ── Stage 4: Chord estimation ─────────────────────────────────
        if use_neural and self._neural_model is not None:
            frame_preds = self._neural_inference(features, frame_times, key_seq)
        else:
            frame_preds = self._estimator.estimate_sequence(
                features, frame_times,
                key_sequence=key_seq,
                use_key_bias=self.config.post_process.use_key_prior
            )

        # ── Stage 5: Post-processing ──────────────────────────────────
        smoothed    = self._post_proc.process(
            frame_preds,
            hop_size_s=self.config.features.hop_size_ms / 1000.0
        )
        segments    = self._post_proc.to_segments(
            smoothed,
            hop_size_s=self.config.features.hop_size_ms / 1000.0,
            audio_duration=audio_duration
        )

        result = ChordEstimationResult(
            segments=segments,
            frame_preds=smoothed,
            key_sequence=key_seq,
            note_events=note_events,
            stem_confidence=stem_confidence,
            audio_duration=audio_duration,
        )

        if self.config.verbose:
            result.print_summary()

        return result

    def _neural_inference(
        self,
        features:    np.ndarray,
        frame_times: List[float],
        key_seq:     List[Tuple],
    ) -> List[Tuple]:
        """Run neural model inference on feature sequence."""
        from configs.config import IDX2CHORD

        feats_t  = torch.from_numpy(features).float().unsqueeze(0).to(self.config.device)
        T        = feats_t.shape[1]

        # Build key conditioning tensors
        key_roots = torch.zeros(1, T, dtype=torch.long).to(self.config.device)
        key_modes = torch.zeros(1, T, dtype=torch.long).to(self.config.device)

        for i, t in enumerate(frame_times[:T]):
            kr, km = self._get_key_tensors(key_seq, t)
            key_roots[0, i] = kr
            key_modes[0, i] = km

        self._neural_model.eval()
        with torch.no_grad():
            tag_seqs, probs = self._neural_model.decode(feats_t, key_roots, key_modes)

        tags      = tag_seqs[0]
        probs_np  = probs[0].cpu().numpy()  # (T, VOCAB_SIZE)

        results = []
        for i, (t, tag) in enumerate(zip(frame_times, tags)):
            label = IDX2CHORD.get(tag, 'N')
            conf  = float(probs_np[i, tag])
            results.append((t, label, conf))

        return results

    @staticmethod
    def _get_key_tensors(key_seq, t) -> Tuple[int, int]:
        from chord_estimation.features import get_key_at_time
        key_root, key_mode = get_key_at_time(key_seq, t)
        mode_idx = 0 if key_mode == 'major' else 1
        return key_root, mode_idx

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        train_examples: List[dict],
        val_examples:   Optional[List[dict]] = None,
        epochs:         int   = 50,
        batch_size:     int   = 16,
        lr:             float = 1e-4,
        output_dir:     str   = './checkpoints',
    ):
        """
        Train the neural chord model.

        Each example in train_examples / val_examples must be:
        {
            'features':  np.ndarray (T, feature_dim),
            'targets':   np.ndarray (T,) int chord indices,
            'key_roots': np.ndarray (T,) int 0–11,
            'key_modes': np.ndarray (T,) int 0/1,
        }
        Use prepare_training_example() to build these from raw audio + annotations.
        """
        if self._neural_model is None:
            self._neural_model = ChordEstimationModel(self.config.chord_model)

        trainer = ChordModelTrainer(
            self._neural_model, self.config.chord_model,
            device=self.config.device, output_dir=output_dir
        )
        trainer.train(train_examples, val_examples, epochs=epochs,
                      batch_size=batch_size, lr=lr)

    def prepare_training_example(
        self,
        audio_path:        str,
        annotation_path:   str,
        skip_separation:   bool = False,
    ) -> Optional[dict]:
        """
        Build a training example from audio + chord annotation file.

        Annotation format (one chord per line):
            0.000  1.234  C:maj
            1.234  2.567  A:min
            ...

        Returns dict with features, targets, key_roots, key_modes.
        """
        import re
        from configs.config import CHORD2IDX, NO_CHORD_IDX

        # Load annotation
        ref_segments = []
        with open(annotation_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = re.split(r'\s+', line)
                if len(parts) >= 3:
                    ref_segments.append({
                        'start': float(parts[0]),
                        'end':   float(parts[1]),
                        'chord': parts[2],
                    })

        # Run pipeline up to feature extraction
        self._ensure_separator()
        self._ensure_transcriber()

        raw_audio, sr = PianoSeparator.load_audio(audio_path, target_sr=44100)

        if skip_separation:
            import librosa
            piano_stem, _ = librosa.load(audio_path, sr=44100, mono=True)
        else:
            piano_stem, _ = self._separator.separate(raw_audio, sr)

        audio_duration = len(piano_stem) / 44100.0
        note_events    = self._transcriber.transcribe(piano_stem, 44100)

        if not note_events:
            return None

        features, frame_times, key_seq = self._features.extract(note_events, audio_duration)
        T = len(frame_times)

        # Build target tensor from annotation
        targets   = np.full(T, NO_CHORD_IDX, dtype=np.int64)
        key_roots = np.zeros(T, dtype=np.int64)
        key_modes = np.zeros(T, dtype=np.int64)

        for i, t in enumerate(frame_times):
            # Find annotation chord at this time
            for seg in ref_segments:
                if seg['start'] <= t < seg['end']:
                    chord_label = seg['chord']
                    targets[i]  = CHORD2IDX.get(chord_label, NO_CHORD_IDX)
                    break
            kr, km = self._get_key_tensors(key_seq, t)
            key_roots[i] = kr
            key_modes[i] = km

        return {
            'features':  features,
            'targets':   targets,
            'key_roots': key_roots,
            'key_modes': key_modes,
            'frame_times': frame_times,
            'audio_path':  audio_path,
        }

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        audio_path:      str,
        annotation_path: str,
        **process_kwargs,
    ) -> dict:
        """
        Run the pipeline on a file and compute metrics against ground truth.
        """
        result = self.process(audio_path, **process_kwargs)

        # Load reference annotation
        import re
        ref_segments = []
        with open(annotation_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = re.split(r'\s+', line)
                if len(parts) >= 3:
                    ref_segments.append({
                        'start': float(parts[0]),
                        'end':   float(parts[1]),
                        'chord': parts[2],
                    })

        return self._evaluator.evaluate(
            result.segments, ref_segments,
            duration=result.audio_duration,
            verbose=True
        )
