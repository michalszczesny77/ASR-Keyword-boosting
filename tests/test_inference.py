"""Tests for keyword retrieval utilities."""

from __future__ import annotations

import pytest
import torch

from src.glclap.inference.retrieve import (
    compute_keyword_frame_similarity,
    rank_keywords_from_similarity,
)


def test_compute_keyword_frame_similarity_shapes() -> None:
    audio = torch.randn(10, 64)
    keywords = torch.randn(3, 64)
    similarity = compute_keyword_frame_similarity(
        audio_frame_embeddings=audio,
        keyword_embeddings=keywords,
    )
    assert similarity.shape == (3, 10)


def test_rank_keywords_from_similarity_ordering() -> None:
    similarity = torch.tensor(
        [
            [0.1, 0.2, 0.3],
            [0.9, 0.8, 0.7],
            [0.4, 0.5, 0.6],
        ]
    )
    output = rank_keywords_from_similarity(
        similarity_matrix=similarity,
        keywords=["low", "high", "mid"],
        threshold=0.5,
    )
    scores = [kw.score for kw in output.ranked_keywords]
    assert scores == sorted(scores, reverse=True)
    assert output.ranked_keywords[0].keyword == "high"


def test_rank_keywords_threshold_hit_flag() -> None:
    similarity = torch.tensor(
        [
            [0.3, 0.4],
            [0.7, 0.8],
        ]
    )
    output = rank_keywords_from_similarity(
        similarity_matrix=similarity,
        keywords=["below", "above"],
        threshold=0.5,
    )
    hit_map = {kw.keyword: kw.hit for kw in output.ranked_keywords}
    assert hit_map["below"] is False
    assert hit_map["above"] is True


def test_rank_keywords_empty_keywords() -> None:
    similarity = torch.zeros(0, 10)
    output = rank_keywords_from_similarity(
        similarity_matrix=similarity,
        keywords=[],
        threshold=0.5,
    )
    assert output.ranked_keywords == []
    assert output.threshold == 0.5


def test_dimension_mismatch_raises() -> None:
    audio = torch.randn(10, 64)
    keywords = torch.randn(3, 32)
    with pytest.raises(ValueError, match="Embedding dimensions must match"):
        compute_keyword_frame_similarity(
            audio_frame_embeddings=audio,
            keyword_embeddings=keywords,
        )


def test_keyword_frame_similarity_respects_mask():
    T, D, K = 10, 64, 3
    torch.manual_seed(42)
    audio = torch.randn(T, D)
    audio = audio / audio.norm(dim=-1, keepdim=True)
    keywords = torch.randn(K, D)
    keywords = keywords / keywords.norm(dim=-1, keepdim=True)
    mask = torch.ones(T)
    mask[7:] = 0

    sim = compute_keyword_frame_similarity(
        audio_frame_embeddings=audio,
        keyword_embeddings=keywords,
        audio_frame_attention_mask=mask,
    )
    assert sim.shape == (K, T)
    assert torch.all(sim[:, 7:] == float("-inf"))
    assert torch.all(torch.isfinite(sim[:, :7]))
