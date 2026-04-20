import itertools
import random

import numpy as np
import pytest
import torch

from chord_estimation.estimator import TemplateChordEstimator
from chord_estimation.features import estimate_key_ks, get_key_at_time
from configs.config import (
    CHORD2IDX,
    IDX2CHORD,
    KK_MAJOR,
    KK_MINOR,
    NO_CHORD_IDX,
    PITCH_CLASSES,
    VOCAB_SIZE,
    ChordModelConfig,
)
from evaluation.metrics import (
    chords_match_full,
    chords_match_root,
    chords_match_thirds,
    compute_segmentation_rates,
    compute_wcsr,
    parse_chord_label,
)
from models.chord_model import ChordCRFDecoder, ChordEstimationModel
from utils.domain_adapt import ChromaAugmenter

FEATURE_DIM = 148


@pytest.mark.parametrize(
    "label, expected",
    [
        ("C:maj", (0, "maj")),
        ("A:min", (9, "min")),
        ("Am", (9, "min")),
        ("G7", (7, "dom7")),
        ("F#m7", (6, "min7")),
        ("Bb", (10, "maj")),
        ("Eb:min", (3, "min")),
        ("N", (None, None)),
        ("H:maj", (None, None)),
    ],
)
def test_parse_chord_label(label, expected):
    assert parse_chord_label(label) == expected


def test_root_match_ignores_quality_but_not_root():
    assert chords_match_root("C:maj", "C:min")
    assert not chords_match_root("C:maj", "D:maj")
    assert chords_match_root("N", "N")


def test_full_match_requires_root_and_quality():
    assert chords_match_full("A:min", "Am")
    assert not chords_match_full("A:min", "A:maj")
    assert chords_match_full("Bb", "A#:maj")


def test_thirds_match_distinguishes_major_from_minor():
    assert chords_match_thirds("C:maj", "C:maj")
    assert not chords_match_thirds("C:maj", "C:min")


def segments(*spec):
    return [{"start": s, "end": e, "chord": c} for s, e, c in spec]


def test_wcsr_is_one_for_identical_segmentations():
    ref = segments((0.0, 1.0, "C:maj"), (1.0, 2.0, "G:maj"))
    assert compute_wcsr(ref, ref, chords_match_full) == pytest.approx(1.0)


def test_wcsr_is_duration_weighted():
    ref = segments((0.0, 1.0, "C:maj"), (1.0, 4.0, "G:maj"))
    pred = segments((0.0, 1.0, "C:maj"), (1.0, 4.0, "D:maj"))
    assert compute_wcsr(pred, ref, chords_match_full) == pytest.approx(0.25, abs=0.01)


def test_segmentation_rates_are_zero_for_identical_boundaries():
    ref = segments((0.0, 1.0, "C:maj"), (1.0, 2.0, "G:maj"), (2.0, 3.0, "C:maj"))
    assert compute_segmentation_rates(ref, ref) == (0.0, 0.0)


def test_segmentation_rates_are_zero_for_a_single_matching_chord():
    ref = segments((0.0, 5.0, "C:maj"))
    assert compute_segmentation_rates(ref, ref) == (0.0, 0.0)


def test_segmentation_rates_stay_within_unit_interval():
    ref = segments((0.0, 0.9, "C:maj"), (0.9, 1.1, "F:maj"), (1.1, 2.0, "G:maj"))
    pred = segments((0.0, 1.0, "C:maj"), (1.0, 2.0, "G:maj"))
    over, under = compute_segmentation_rates(pred, ref, tolerance=0.35)
    assert 0.0 <= over <= 1.0 and 0.0 <= under <= 1.0
    assert over == pytest.approx(0.0)


def test_segmentation_rates_flag_missed_and_spurious_boundaries():
    ref = segments((0.0, 1.0, "C:maj"), (1.0, 2.0, "G:maj"))
    pred = segments((0.0, 3.0, "C:maj"), (3.0, 4.0, "G:maj"))
    assert compute_segmentation_rates(pred, ref, tolerance=0.35) == (1.0, 1.0)


@pytest.mark.parametrize("root", range(12))
def test_key_estimation_recovers_major_keys(root):
    chroma = np.roll(np.array(KK_MAJOR, dtype=float), root)
    assert estimate_key_ks(chroma) == (root, "major")


@pytest.mark.parametrize("root", [0, 9, 4])
def test_key_estimation_recovers_minor_keys(root):
    chroma = np.roll(np.array(KK_MINOR, dtype=float), root)
    assert estimate_key_ks(chroma) == (root, "minor")


def test_key_lookup_returns_nearest_estimate():
    seq = [(0.0, 0, "major"), (2.0, 7, "major"), (4.0, 9, "minor")]
    assert get_key_at_time(seq, 2.4) == (7, "major")
    assert get_key_at_time([], 1.0) == (0, "major")


def triad(*pitch_classes):
    chroma = np.zeros(12)
    chroma[list(pitch_classes)] = 1.0
    return chroma


@pytest.mark.parametrize(
    "chroma, label",
    [(triad(0, 4, 7), "C:maj"), (triad(9, 0, 4), "A:min"), (triad(7, 11, 2), "G:maj")],
)
def test_template_estimator_labels_triads(chroma, label):
    idx, confidence = TemplateChordEstimator().estimate_frame(chroma)
    assert IDX2CHORD[idx] == label
    assert confidence > 0.5


def test_template_estimator_returns_no_chord_for_silence():
    assert TemplateChordEstimator().estimate_frame(np.zeros(12)) == (NO_CHORD_IDX, 0.0)


def brute_force_viterbi(crf, emissions):
    seq_len, num_tags = emissions.shape
    best, best_path = -float("inf"), None
    for path in itertools.product(range(num_tags), repeat=seq_len):
        score = crf.start_transitions[path[0]] + emissions[0, path[0]]
        for t in range(1, seq_len):
            score = score + crf.transitions[path[t - 1], path[t]] + emissions[t, path[t]]
        score = score + crf.end_transitions[path[-1]]
        if score > best:
            best, best_path = score, list(path)
    return best_path


def test_crf_viterbi_matches_brute_force():
    crf = ChordCRFDecoder(3)
    with torch.no_grad():
        for _ in range(5):
            emissions = torch.randn(1, 5, 3)
            assert crf.decode(emissions)[0] == brute_force_viterbi(crf, emissions[0])


def test_crf_decoding_of_a_padded_sequence_matches_decoding_it_alone():
    crf = ChordCRFDecoder(4)
    with torch.no_grad():
        crf.transitions.copy_(torch.randn(4, 4))
        short = torch.randn(1, 3, 4)
        padded = torch.cat([short, torch.randn(1, 4, 4) * 5], dim=1)
        batch = torch.cat([padded, torch.randn(1, 7, 4)], dim=0)
        mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0], [1] * 7], dtype=torch.bool)
        decoded = crf.decode(batch, mask)
        assert decoded[0] == crf.decode(short)[0]
        assert len(decoded[1]) == 7


def small_model_config():
    return ChordModelConfig(hidden_dim=32, num_layers=1, num_heads=4, dropout=0.0)


def test_model_accepts_feature_extractor_sized_input():
    assert ChordModelConfig().input_dim == FEATURE_DIM
    model = ChordEstimationModel(small_model_config()).eval()
    out = model(torch.randn(2, 10, FEATURE_DIM))
    assert out["flat_logits"].shape == (2, 10, VOCAB_SIZE)
    assert out["root_logits"].shape == (2, 10, 12)


def test_model_decode_returns_one_valid_tag_per_frame():
    model = ChordEstimationModel(small_model_config()).eval()
    tags, probs = model.decode(torch.randn(1, 6, FEATURE_DIM))
    assert len(tags[0]) == 6
    assert all(0 <= t < VOCAB_SIZE for t in tags[0])
    assert torch.allclose(probs.sum(-1), torch.ones(1, 6), atol=1e-5)


@pytest.mark.parametrize("shift", [1, 5, 11])
def test_pitch_shift_transposes_chord_labels_and_keys(shift):
    labels = ["C:maj", "A:min", "G:dom7", "N"]
    targets = np.array([CHORD2IDX[label] for label in labels])
    features = np.zeros((len(labels), FEATURE_DIM), dtype=np.float32)
    features[:, 0] = 1.0
    _, new_targets, new_keys = ChromaAugmenter()._pitch_shift(features, targets, np.array([0, 9, 7, 0]), shift)

    def transpose(label):
        if label == "N":
            return "N"
        root, quality = label.split(":")
        return f"{PITCH_CLASSES[(PITCH_CLASSES.index(root) + shift) % 12]}:{quality}"

    assert [IDX2CHORD[int(t)] for t in new_targets] == [transpose(label) for label in labels]
    assert list(new_keys) == [shift % 12, (9 + shift) % 12, (7 + shift) % 12, shift % 12]


def test_pitch_shift_rotates_the_chroma_blocks():
    features = np.zeros((1, FEATURE_DIM), dtype=np.float32)
    features[0, 0] = 1.0
    features[0, 12] = 1.0
    shifted, _, _ = ChromaAugmenter()._pitch_shift(features.copy(), np.array([NO_CHORD_IDX]), np.array([0]), 2)
    assert shifted[0, 2] == 1.0 and shifted[0, 14] == 1.0
    assert shifted[0, 0] == 0.0


def test_augment_without_pitch_shift_keeps_labels():
    random.seed(0)
    augmenter = ChromaAugmenter(pitch_shift_prob=0.0)
    targets = np.array([CHORD2IDX["C:maj"], CHORD2IDX["G:maj"]])
    features = np.random.rand(2, FEATURE_DIM).astype(np.float32)
    out_features, out_targets, _ = augmenter.augment(features, targets, np.array([0, 0]))
    assert out_features.shape == features.shape
    assert list(out_targets) == list(targets)
