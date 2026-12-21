"""Keyword selection helpers for retrieval evaluation.

Provides the English stop-word list, the content-word filter, and the
positive/negative keyword sampler used by `run_eval`.
"""

from __future__ import annotations

import random

ENGLISH_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "can",
        "could",
        "i",
        "me",
        "my",
        "we",
        "us",
        "our",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "it",
        "its",
        "they",
        "them",
        "their",
        "this",
        "that",
        "these",
        "those",
        "what",
        "which",
        "who",
        "whom",
        "not",
        "no",
        "nor",
        "so",
        "as",
        "up",
        "out",
        "about",
        "into",
        "than",
        "then",
        "there",
        "here",
        "when",
        "where",
        "how",
        "all",
        "each",
        "every",
        "both",
        "few",
        "more",
        "most",
        "some",
        "any",
        "just",
        "very",
        "too",
        "also",
        "only",
        "own",
        "same",
        "other",
    }
)


def is_content_word(word: str) -> bool:
    return len(word) >= 3 and word not in ENGLISH_STOP_WORDS


def build_keyword_set(
    transcript: str,
    speaker_id: int,
    speaker_transcripts: dict[int, list[str]],
    num_positive: int,
    num_negative: int,
    rng: random.Random,
    negative_source: str = "other-speaker",
) -> tuple[list[str], list[bool]]:
    """Build a mixed positive/negative keyword set for one eval sample.

    Positives are content words present in `transcript`. Negatives are
    content words drawn either from the same speaker's other utterances
    (`negative_source="same-speaker"`, harder) or from other speakers
    (`"other-speaker"`, easier). Returns shuffled keywords + labels.
    """

    words = transcript.split()
    content_words = [w for w in set(words) if is_content_word(w)]
    if not content_words:
        return [], []

    rng.shuffle(content_words)
    positives = content_words[:num_positive]

    positive_set = set(words)
    negative_pool: set[str] = set()

    if negative_source == "same-speaker":
        for other_transcript in speaker_transcripts.get(speaker_id, []):
            for word in other_transcript.split():
                if is_content_word(word) and word not in positive_set:
                    negative_pool.add(word)
        if len(negative_pool) < num_negative:
            other_speaker_ids = [sid for sid in speaker_transcripts if sid != speaker_id]
            rng.shuffle(other_speaker_ids)
            for sid in other_speaker_ids:
                for other_transcript in speaker_transcripts[sid]:
                    for word in other_transcript.split():
                        if is_content_word(word) and word not in positive_set:
                            negative_pool.add(word)
                if len(negative_pool) >= num_negative * 3:
                    break
    else:
        other_speaker_ids = [sid for sid in speaker_transcripts if sid != speaker_id]
        rng.shuffle(other_speaker_ids)
        for sid in other_speaker_ids:
            for other_transcript in speaker_transcripts[sid]:
                for word in other_transcript.split():
                    if is_content_word(word) and word not in positive_set:
                        negative_pool.add(word)
            if len(negative_pool) >= num_negative * 3:
                break

    negatives = rng.sample(sorted(negative_pool), min(num_negative, len(negative_pool)))

    keywords = positives + negatives
    labels = [True] * len(positives) + [False] * len(negatives)
    combined = list(zip(keywords, labels, strict=False))
    rng.shuffle(combined)
    keywords, labels = zip(*combined, strict=False) if combined else ([], [])
    return list(keywords), list(labels)
