"""Tests for keyword_biasing retrieval wrapper."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.keyword_biasing.inference import retrieval


def test_module_imports() -> None:
    assert hasattr(retrieval, "retrieve_per_sample")
    assert hasattr(retrieval, "compute_keyword_embeddings")


def _make_mock_model(pooled_embedding: torch.Tensor):
    pooled = pooled_embedding.unsqueeze(0)
    frame = pooled.unsqueeze(1)

    def encode_audio(*, audio_input_values, audio_attention_mask=None):
        return frame, pooled, None

    return SimpleNamespace(
        encode_audio=encode_audio,
        eval=lambda: None,
    )


def _l2(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def test_retrieve_per_sample_top_k_returns_expected_keywords() -> None:
    keywords = ["alpha", "beta", "gamma", "delta", "epsilon"]
    bank = _l2(
        torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.9, 0.1, 0.0],
                [0.5, 0.5, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
            ]
        )
    )
    pooled = _l2(torch.tensor([1.0, 0.0, 0.0]))
    audio = np.zeros(16000, dtype=np.float32)

    model = _make_mock_model(pooled)
    out = retrieval.retrieve_per_sample(
        audio,
        keywords,
        bank,
        model,
        mode="top_k",
        top_k=3,
        device="cpu",
    )
    assert out == ["alpha", "beta", "gamma"]


def test_retrieve_per_sample_threshold_high_returns_empty() -> None:
    keywords = ["a", "b", "c"]
    bank = _l2(torch.eye(3))
    pooled = _l2(torch.tensor([0.4, 0.3, 0.3]))
    audio = np.zeros(8000, dtype=np.float32)

    out = retrieval.retrieve_per_sample(
        audio,
        keywords,
        bank,
        _make_mock_model(pooled),
        mode="threshold",
        threshold=0.99,
        device="cpu",
    )
    assert out == []


def test_retrieve_per_sample_threshold_low_returns_many_sorted() -> None:
    keywords = ["x", "y", "z"]
    bank = _l2(
        torch.tensor(
            [
                [0.1, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.5, 0.5, 0.0],
            ]
        )
    )
    pooled = _l2(torch.tensor([1.0, 0.0, 0.0]))
    audio = np.zeros(8000, dtype=np.float32)

    out = retrieval.retrieve_per_sample(
        audio,
        keywords,
        bank,
        _make_mock_model(pooled),
        mode="threshold",
        threshold=-1.0,
        device="cpu",
    )
    assert out == ["y", "z", "x"]


def test_retrieve_per_sample_empty_keyword_list() -> None:
    out = retrieval.retrieve_per_sample(
        np.zeros(8000, dtype=np.float32),
        [],
        torch.empty(0, 3),
        _make_mock_model(_l2(torch.tensor([1.0, 0.0, 0.0]))),
        mode="top_k",
        top_k=5,
        device="cpu",
    )
    assert out == []


def test_retrieve_per_sample_top_k_clamped_to_keyword_count() -> None:
    keywords = ["a", "b"]
    bank = _l2(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    pooled = _l2(torch.tensor([1.0, 0.5]))
    audio = np.zeros(8000, dtype=np.float32)

    out = retrieval.retrieve_per_sample(
        audio,
        keywords,
        bank,
        _make_mock_model(pooled),
        mode="top_k",
        top_k=99,
        device="cpu",
    )
    assert sorted(out) == ["a", "b"]
    assert out[0] == "a"


def test_retrieve_per_sample_missing_top_k_raises() -> None:
    with pytest.raises(ValueError, match="top_k"):
        retrieval.retrieve_per_sample(
            np.zeros(8000, dtype=np.float32),
            ["a"],
            torch.zeros(1, 3),
            _make_mock_model(_l2(torch.tensor([1.0, 0.0, 0.0]))),
            mode="top_k",
            device="cpu",
        )


def test_retrieve_per_sample_missing_threshold_raises() -> None:
    with pytest.raises(ValueError, match="threshold"):
        retrieval.retrieve_per_sample(
            np.zeros(8000, dtype=np.float32),
            ["a"],
            torch.zeros(1, 3),
            _make_mock_model(_l2(torch.tensor([1.0, 0.0, 0.0]))),
            mode="threshold",
            device="cpu",
        )


def test_retrieve_per_sample_top_k_with_threshold_raises() -> None:
    with pytest.raises(ValueError, match="threshold"):
        retrieval.retrieve_per_sample(
            np.zeros(8000, dtype=np.float32),
            ["a"],
            torch.zeros(1, 3),
            _make_mock_model(_l2(torch.tensor([1.0, 0.0, 0.0]))),
            mode="top_k",
            top_k=1,
            threshold=0.5,
            device="cpu",
        )


def test_retrieve_per_sample_unknown_mode_raises() -> None:
    with pytest.raises(ValueError, match="Unknown mode"):
        retrieval.retrieve_per_sample(
            np.zeros(8000, dtype=np.float32),
            ["a"],
            torch.zeros(1, 3),
            _make_mock_model(_l2(torch.tensor([1.0, 0.0, 0.0]))),
            mode="bogus",
            device="cpu",
        )


def test_retrieve_per_sample_mismatched_bank_raises() -> None:
    with pytest.raises(ValueError, match="rows"):
        retrieval.retrieve_per_sample(
            np.zeros(8000, dtype=np.float32),
            ["a", "b", "c"],
            torch.zeros(2, 3),
            _make_mock_model(_l2(torch.tensor([1.0, 0.0, 0.0]))),
            mode="top_k",
            top_k=1,
            device="cpu",
        )
