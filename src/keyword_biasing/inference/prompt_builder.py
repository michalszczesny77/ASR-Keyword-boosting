"""Build the Whisper `initial_prompt` from a per-sample keyword list.

Whisper has a hard 224-BPE-token limit on `initial_prompt`. We pack
space-separated keywords until the budget is exhausted.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

_CHARS_PER_TOKEN_ESTIMATE = 4


def build_whisper_prompt(
    keywords: Sequence[str],
    max_tokens: int = 150,
    tokenizer: Any = None,
) -> str:
    if not keywords:
        return ""

    words = [w for w in keywords if w]
    if not words:
        return ""

    if tokenizer is None:
        return _truncate_by_char_estimate(words, max_tokens)

    return _truncate_by_tokenizer(words, max_tokens, tokenizer)


def _truncate_by_char_estimate(words: list[str], max_tokens: int) -> str:
    max_chars = max_tokens * _CHARS_PER_TOKEN_ESTIMATE
    kept: list[str] = []
    running_len = 0
    for w in words:
        added = len(w) if not kept else len(w) + 1
        if running_len + added > max_chars:
            break
        kept.append(w)
        running_len += added
    return " ".join(kept)


def _truncate_by_tokenizer(words: list[str], max_tokens: int, tokenizer: Any) -> str:
    full_text = " ".join(words)
    if _token_len(tokenizer, full_text) <= max_tokens:
        return full_text

    lo, hi = 0, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = " ".join(words[:mid])
        if _token_len(tokenizer, candidate) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return " ".join(words[:lo])


def _token_len(tokenizer: Any, text: str) -> int:
    tokens = tokenizer.encode(text)
    return len(tokens)
