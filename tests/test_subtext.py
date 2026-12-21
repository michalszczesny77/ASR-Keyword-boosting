"""Tests for random subtext extraction."""

import random

from src.glclap.data.subtext import sample_random_subtext


def test_sample_random_subtext_returns_contiguous_span_with_valid_length() -> None:
    transcript = "zero one two three four five"
    sampled = sample_random_subtext(
        transcript,
        min_words=1,
        max_words=5,
        rng=random.Random(7),
    )

    sampled_words = sampled.text.split()
    transcript_words = transcript.split()

    assert 1 <= len(sampled_words) <= 5
    assert transcript_words[sampled.start_word_index : sampled.end_word_index] == sampled_words
    assert sampled.used_full_transcript is False


def test_sample_random_subtext_falls_back_to_full_transcript_when_too_short() -> None:
    transcript = "short example"
    sampled = sample_random_subtext(
        transcript,
        min_words=3,
        max_words=5,
        rng=random.Random(3),
    )

    assert sampled.text == transcript
    assert sampled.start_word_index == 0
    assert sampled.end_word_index == 2
    assert sampled.used_full_transcript is True


def test_sample_random_subtext_raises_for_empty_transcript() -> None:
    try:
        sample_random_subtext("   ")
    except ValueError as error:
        assert "must not be empty" in str(error)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("Expected ValueError for empty transcript.")
