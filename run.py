#!/usr/bin/env python3
"""
CLI — Piano Chord Estimator
=============================
Usage examples:

  # Estimate chords from a mix (with separation)
  python run.py infer song.mp3

  # Solo piano (skip separation)
  python run.py infer piano.wav --solo

  # Infer with neural model
  python run.py infer song.mp3 --model checkpoints/best_model.pt

  # Evaluate against a reference annotation
  python run.py eval song.mp3 annotation.txt

  # Train neural model on a directory of annotated files
  python run.py train --audio-dir data/audio --annot-dir data/annotations

  # Export MIDI chord track
  python run.py infer song.mp3 --midi out_chords.mid
"""

import argparse
import logging
import sys
import json
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
    datefmt='%H:%M:%S',
)

sys.path.insert(0, str(Path(__file__).parent))

from pipeline import PianoChordEstimator
from configs.config import PipelineConfig


def cmd_infer(args):
    config = PipelineConfig()
    if args.device:
        config.device = args.device

    est    = PianoChordEstimator(config, neural_model_path=args.model)
    result = est.process(
        args.audio,
        skip_separation=args.solo,
        use_neural=args.model is not None,
    )

    # Print chord segments as JSON
    if args.output:
        out = {
            'audio':    args.audio,
            'duration': result.audio_duration,
            'segments': result.segments,
            'key_sequence': [
                {'time': t, 'key': f"{['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'][ki]} {m}"}
                for t, ki, m in result.key_sequence[::10]
            ],
        }
        with open(args.output, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"Saved JSON to {args.output}")

    if args.midi:
        result.to_midi_chord_track(args.midi)


def cmd_eval(args):
    config = PipelineConfig()
    est    = PianoChordEstimator(config, neural_model_path=args.model)
    scores = est.evaluate(
        args.audio, args.annotation,
        skip_separation=args.solo,
        use_neural=args.model is not None,
    )
    print(json.dumps({k: f"{v*100:.2f}%" for k, v in scores.items()}, indent=2))


def cmd_train(args):
    import os
    config = PipelineConfig()
    est    = PianoChordEstimator(config)

    audio_dir = Path(args.audio_dir)
    annot_dir = Path(args.annot_dir)

    audio_files = sorted(audio_dir.glob('*.wav')) + sorted(audio_dir.glob('*.mp3'))
    examples    = []

    print(f"Preparing {len(audio_files)} training files …")
    for audio_path in audio_files:
        annot_path = annot_dir / (audio_path.stem + '.txt')
        if not annot_path.exists():
            annot_path = annot_dir / (audio_path.stem + '.lab')
        if not annot_path.exists():
            logging.warning("No annotation for %s — skipping", audio_path.name)
            continue

        ex = est.prepare_training_example(
            str(audio_path), str(annot_path), skip_separation=args.solo
        )
        if ex is not None:
            examples.append(ex)
            print(f"  ✓ {audio_path.name}  ({len(ex['targets'])} frames)")

    if not examples:
        print("No valid training examples found.")
        return

    # 80/20 split
    n_train  = max(1, int(len(examples) * 0.8))
    train_ex = examples[:n_train]
    val_ex   = examples[n_train:] or None

    est.train(
        train_ex, val_ex,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_dir=args.output_dir,
    )


def main():
    parser = argparse.ArgumentParser(description="Piano Chord Estimator")
    sub    = parser.add_subparsers(dest='command')

    # ── infer ──────────────────────────────────────────────────────────
    p_infer = sub.add_parser('infer', help='Estimate chords from audio')
    p_infer.add_argument('audio',           help='Path to audio file')
    p_infer.add_argument('--solo',          action='store_true', help='Skip separation (solo piano)')
    p_infer.add_argument('--model',         default=None, help='Path to neural model checkpoint')
    p_infer.add_argument('--output', '-o',  default=None, help='Save results as JSON')
    p_infer.add_argument('--midi',          default=None, help='Export MIDI chord track')
    p_infer.add_argument('--device',        default=None, help='cpu / cuda')
    p_infer.set_defaults(func=cmd_infer)

    # ── eval ───────────────────────────────────────────────────────────
    p_eval = sub.add_parser('eval', help='Evaluate against reference annotation')
    p_eval.add_argument('audio',            help='Path to audio file')
    p_eval.add_argument('annotation',       help='Path to chord annotation (.txt/.lab)')
    p_eval.add_argument('--solo',           action='store_true')
    p_eval.add_argument('--model',          default=None)
    p_eval.set_defaults(func=cmd_eval)

    # ── train ──────────────────────────────────────────────────────────
    p_train = sub.add_parser('train', help='Train neural chord model')
    p_train.add_argument('--audio-dir',     required=True, help='Directory of audio files')
    p_train.add_argument('--annot-dir',     required=True, help='Directory of annotation files')
    p_train.add_argument('--solo',          action='store_true')
    p_train.add_argument('--epochs',        type=int,   default=50)
    p_train.add_argument('--batch-size',    type=int,   default=16)
    p_train.add_argument('--lr',            type=float, default=1e-4)
    p_train.add_argument('--output-dir',    default='./checkpoints')
    p_train.set_defaults(func=cmd_train)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return

    args.func(args)


if __name__ == '__main__':
    main()
