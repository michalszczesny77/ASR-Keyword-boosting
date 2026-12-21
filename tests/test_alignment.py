"""Tests for CTC forced alignment."""

from __future__ import annotations

import torch


def test_get_word_timestamps_returns_word_spans():
    """Each word in transcript gets a timestamp span."""
    from src.glclap.inference.alignment import get_word_timestamps

    torch.manual_seed(42)
    waveform = torch.randn(1, 32000)  # 2s at 16kHz
    transcript = "hello world"

    result = get_word_timestamps(waveform, transcript, device="cpu")

    assert len(result) == 2
    assert result[0].word == "hello"
    assert result[1].word == "world"
    assert result[0].start_sec >= 0
    assert result[0].end_sec > result[0].start_sec
    assert result[1].start_sec >= result[0].end_sec  # non-overlapping
    assert result[1].end_sec <= 2.0 + 0.1  # within audio duration (small tolerance)


def test_get_word_timestamps_single_word():
    """Works with a single word."""
    from src.glclap.inference.alignment import get_word_timestamps

    torch.manual_seed(42)
    waveform = torch.randn(1, 16000)  # 1s
    transcript = "test"

    result = get_word_timestamps(waveform, transcript, device="cpu")

    assert len(result) == 1
    assert result[0].word == "test"
    assert result[0].start_sec >= 0
    assert result[0].end_sec <= 1.0 + 0.1


def test_get_word_timestamps_has_score():
    """Each word span has a confidence score."""
    from src.glclap.inference.alignment import get_word_timestamps

    torch.manual_seed(42)
    waveform = torch.randn(1, 32000)
    transcript = "hello world"

    result = get_word_timestamps(waveform, transcript, device="cpu")

    for ws in result:
        assert isinstance(ws.score, float)
