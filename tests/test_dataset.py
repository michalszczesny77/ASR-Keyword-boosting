"""Tests for base-MVP LibriSpeech data utilities."""

from src.glclap.data.dataset import build_train_validation_indices, normalize_transcript


def test_normalize_transcript_lowercases_and_collapses_whitespace() -> None:
    transcript = "  THIS   Is   A   Test  "
    assert normalize_transcript(transcript) == "this is a test"


def test_build_train_validation_indices_is_deterministic() -> None:
    train_a, val_a = build_train_validation_indices(100, 0.05, seed=7)
    train_b, val_b = build_train_validation_indices(100, 0.05, seed=7)

    assert train_a == train_b
    assert val_a == val_b
    assert len(train_a) == 95
    assert len(val_a) == 5
    assert set(train_a).isdisjoint(val_a)
