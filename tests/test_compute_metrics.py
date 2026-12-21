"""Tests for WER / K-WER / U-WER computation."""

from __future__ import annotations

import importlib.util

import pytest

from src.keyword_biasing.inference import compute_metrics

JIWER_AVAILABLE = importlib.util.find_spec("jiwer") is not None


def test_module_imports_without_jiwer() -> None:
    assert hasattr(compute_metrics, "compute_wer")
    assert hasattr(compute_metrics, "compute_kwer_uwer")


def test_compute_wer_raises_without_jiwer() -> None:
    if JIWER_AVAILABLE:
        pytest.skip("jiwer is installed locally - guard not testable")
    with pytest.raises(RuntimeError, match="jiwer not installed"):
        compute_metrics.compute_wer("hello world", "hello world")


@pytest.mark.skipif(not JIWER_AVAILABLE, reason="jiwer not installed")
def test_compute_wer_perfect() -> None:
    assert compute_metrics.compute_wer("hello world", "hello world") == 0.0


@pytest.mark.skipif(not JIWER_AVAILABLE, reason="jiwer not installed")
def test_compute_wer_one_sub() -> None:
    wer = compute_metrics.compute_wer("hello world", "hello earth")
    assert abs(wer - 0.5) < 1e-9


@pytest.mark.skipif(not JIWER_AVAILABLE, reason="jiwer not installed")
def test_compute_kwer_uwer_perfect_split() -> None:
    out = compute_metrics.compute_kwer_uwer(
        ref="the patient took medicine",
        hyp="the patient took medicine",
        keyword_lemmas=["patient", "medicine"],
    )
    assert out["wer"] == 0.0
    assert out["kwer"] == 0.0
    assert out["uwer"] == 0.0
    assert out["n_kw_ref"] == 2
    assert out["n_u_ref"] == 2
    assert out["recall_kw"] == 1.0
    assert out["precision_kw"] == 1.0


@pytest.mark.skipif(not JIWER_AVAILABLE, reason="jiwer not installed")
def test_compute_kwer_only_keyword_error() -> None:
    out = compute_metrics.compute_kwer_uwer(
        ref="the patient took medicine",
        hyp="the patient took aspirin",
        keyword_lemmas=["patient", "medicine"],
    )
    assert out["kwer"] == 0.5
    assert out["uwer"] == 0.0


@pytest.mark.skipif(not JIWER_AVAILABLE, reason="jiwer not installed")
def test_compute_kwer_uwer_empty_ref() -> None:
    out = compute_metrics.compute_kwer_uwer(
        ref="",
        hyp="patient",
        keyword_lemmas=["patient"],
    )
    assert out["n_kw_ref"] == 0
    assert out["kwer"] == 0.0


@pytest.mark.skipif(not JIWER_AVAILABLE, reason="jiwer not installed")
def test_compute_kwer_insertion_before_keyword_buckets_to_keyword() -> None:
    out = compute_metrics.compute_kwer_uwer(
        ref="patient took medicine",
        hyp="the patient took medicine",
        keyword_lemmas=["patient", "medicine"],
    )
    assert out["kwer"] > 0.0
    assert out["uwer"] == 0.0
