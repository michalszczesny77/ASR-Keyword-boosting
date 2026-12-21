"""Random subtext extraction utilities for the base GLCLAP-like MVP."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class SampledSubtext:
    """Container describing the sampled contiguous transcript span."""

    text: str
    start_word_index: int
    end_word_index: int
    used_full_transcript: bool


def sample_random_subtext(
    transcript: str,
    min_words: int = 1,
    max_words: int = 5,
    rng: random.Random | None = None,
) -> SampledSubtext:
    """Sample a random contiguous word span or fall back to the full transcript.

    The base MVP policy follows the current project defaults:
    - word-level span sampling
    - contiguous span only
    - span length sampled uniformly from ``[min_words, max_words]``
    - if the transcript is shorter than the sampled span, use the full transcript
    """

    if min_words <= 0:
        raise ValueError("min_words must be positive.")
    if max_words < min_words:
        raise ValueError("max_words must be greater than or equal to min_words.")

    normalized = transcript.strip()
    if not normalized:
        raise ValueError("Transcript must not be empty.")

    words = normalized.split()
    generator = rng if rng is not None else random
    sampled_length = generator.randint(min_words, max_words)

    if len(words) <= sampled_length:
        return SampledSubtext(
            text=" ".join(words),
            start_word_index=0,
            end_word_index=len(words),
            used_full_transcript=True,
        )

    max_start = len(words) - sampled_length
    start = generator.randint(0, max_start)
    end = start + sampled_length
    return SampledSubtext(
        text=" ".join(words[start:end]),
        start_word_index=start,
        end_word_index=end,
        used_full_transcript=False,
    )
