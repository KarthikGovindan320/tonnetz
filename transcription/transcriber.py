"""
Stage 2 — Automatic Music Transcription (AMT)
==============================================
Converts the isolated piano stem to a structured piano roll / note event list.

Uses Kong et al. (2020) Piano Transcription model as primary backend.
Falls back to a librosa-based CQT onset detector for environments without
the piano_transcription_inference package installed.

Output: List[NoteEvent] — each event carries pitch, onset, offset, velocity.
"""

import logging
from dataclasses import dataclass
from typing import List

import librosa
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------

@dataclass
class NoteEvent:
    """A single detected note."""
    pitch:    int    # MIDI note number (21–108 for piano)
    onset:    float  # seconds
    offset:   float  # seconds (including sustain pedal prolongation)
    velocity: int    # 0–127

    @property
    def pitch_class(self) -> int:
        return self.pitch % 12

    @property
    def octave(self) -> int:
        return (self.pitch // 12) - 1

    @property
    def duration(self) -> float:
        return self.offset - self.onset

    def is_active_at(self, t: float, tolerance: float = 0.0) -> bool:
        return (self.onset - tolerance) <= t <= (self.offset + tolerance)


# ---------------------------------------------------------------------------
# Primary: Kong et al. piano transcription
# ---------------------------------------------------------------------------

class KongTranscriber:
    """
    Wraps piano_transcription_inference.PianoTranscription.
    Trained on MAESTRO — best accuracy on clean/separated piano audio.
    """

    def __init__(self, config):
        self.config = config
        self.model  = None
        self._load()

    def _load(self):
        try:
            from piano_transcription_inference import PianoTranscription
            checkpoint = (
                self.config.adapted_model_path
                if self.config.use_adapted_model and self.config.adapted_model_path
                else None
            )
            logger.info("Loading Kong piano transcription model (device=%s)", self.config.device)
            self.model = PianoTranscription(
                device=self.config.device,
                checkpoint_path=checkpoint
            )
        except ImportError:
            logger.warning(
                "piano_transcription_inference not installed. "
                "Falling back to librosa onset detector. "
                "Install with: pip install piano-transcription-inference"
            )
            self.model = None

    def transcribe(self, audio: np.ndarray, sr: int) -> List[NoteEvent]:
        """
        Transcribe piano audio to note events.

        Parameters
        ----------
        audio : mono float32, shape (samples,)
        sr    : sample rate (will be resampled to 16 kHz internally by Kong)

        Returns
        -------
        List of NoteEvent, sorted by onset time.
        """
        if self.model is None:
            logger.warning("Using fallback transcriber — accuracy will be significantly lower.")
            return _fallback_transcribe(audio, sr, self.config)

        import os
        import tempfile

        import soundfile as sf
        # Kong model expects a file path; write temp WAV
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp_path = tmp.name

        try:
            sf.write(tmp_path, audio, sr, subtype='FLOAT')
            transcribed = self.model.transcribe(tmp_path, midi_path=None)
        finally:
            os.unlink(tmp_path)

        return _kong_output_to_note_events(transcribed, self.config)


def _kong_output_to_note_events(transcribed: dict, config) -> List[NoteEvent]:
    """Convert Kong model output dict to NoteEvent list."""
    events = []

    # transcribed dict keys: 'onset_times', 'onset_freqs', 'offset_times',
    #                         'velocity', 'pedal_onset_times', 'pedal_offset_times'
    onset_times  = transcribed.get('onset_times',  np.array([]))
    onset_freqs  = transcribed.get('onset_freqs',  np.array([]))
    offset_times = transcribed.get('offset_times', np.array([]))
    velocities   = transcribed.get('velocity',     np.array([]))

    # Apply onset probability threshold via presence check (Kong already thresholds)
    for i in range(len(onset_times)):
        pitch    = int(round(librosa.hz_to_midi(float(onset_freqs[i])))) if onset_freqs[i] > 0 else -1
        if pitch < 21 or pitch > 108:
            continue
        onset    = float(onset_times[i])
        offset   = float(offset_times[i]) if i < len(offset_times) else onset + 0.25
        velocity = int(velocities[i] * 127) if i < len(velocities) else 64

        # Minimum note length sanity check
        if offset - onset < 0.02:
            offset = onset + 0.02

        events.append(NoteEvent(pitch=pitch, onset=onset, offset=offset, velocity=velocity))

    events.sort(key=lambda e: e.onset)
    logger.info("Transcribed %d note events", len(events))
    return events


# ---------------------------------------------------------------------------
# Fallback: librosa CQT onset + pitch estimation
# ---------------------------------------------------------------------------

def _fallback_transcribe(audio: np.ndarray, sr: int, config) -> List[NoteEvent]:
    """
    Low-accuracy fallback using librosa onset detection + CQT pitch estimation.
    Used only when piano_transcription_inference is unavailable.
    """
    logger.warning("Using fallback transcriber. Results will be approximate.")

    # Onset detection
    onset_frames = librosa.onset.onset_detect(
        y=audio, sr=sr,
        units='frames',
        hop_length=512,
        backtrack=True
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=512)

    # CQT for pitch content
    C = np.abs(librosa.cqt(
        audio, sr=sr,
        hop_length=512,
        fmin=librosa.midi_to_hz(21),
        n_bins=88,
        bins_per_octave=12
    ))

    events = []
    for i, (frame, onset_t) in enumerate(zip(onset_frames, onset_times)):
        # Look at CQT around onset
        frame_start = max(0, frame - 2)
        frame_end   = min(C.shape[1], frame + 8)
        local_C     = C[:, frame_start:frame_end].mean(axis=1)

        # Pick top-3 pitches above a threshold
        threshold = local_C.max() * 0.3
        active    = np.where(local_C > threshold)[0]

        offset_t = onset_times[i + 1] if i + 1 < len(onset_times) else onset_t + 0.5

        for bin_idx in active:
            pitch    = bin_idx + 21  # CQT bin → MIDI (fmin = A0 = MIDI 21)
            velocity = int(np.clip(local_C[bin_idx] / (local_C.max() + 1e-8) * 100, 20, 127))
            events.append(NoteEvent(
                pitch=pitch, onset=onset_t, offset=offset_t, velocity=velocity
            ))

    events.sort(key=lambda e: e.onset)
    return events


# ---------------------------------------------------------------------------
# Piano roll builder (used by feature extractor)
# ---------------------------------------------------------------------------

def build_piano_roll(
    note_events:  List[NoteEvent],
    duration:     float,
    frame_size_s: float = 0.010,
    include_velocity: bool = True
) -> np.ndarray:
    """
    Convert NoteEvent list to a dense piano roll array.

    Returns
    -------
    roll : np.ndarray, shape (88, n_frames)
           Values are velocity (0–127) if include_velocity else binary.
    """
    n_frames = int(np.ceil(duration / frame_size_s)) + 1
    roll     = np.zeros((88, n_frames), dtype=np.float32)

    for event in note_events:
        key = event.pitch - 21  # MIDI 21 = A0 = key 0
        if not (0 <= key < 88):
            continue
        f_start = int(event.onset  / frame_size_s)
        f_end   = int(event.offset / frame_size_s)
        f_start = max(0, min(f_start, n_frames - 1))
        f_end   = max(f_start + 1, min(f_end, n_frames))
        val     = event.velocity if include_velocity else 1.0
        roll[key, f_start:f_end] = val

    return roll
