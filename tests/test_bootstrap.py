"""Tests for bootstrap CI + paired bootstrap p-value."""

from __future__ import annotations

import numpy as np

from src.keyword_biasing.inference.bootstrap import (
    bootstrap_ci,
    paired_bootstrap_pvalue,
)


def test_bootstrap_ci_deterministic_with_seed() -> None:
    values = list(np.random.default_rng(0).normal(0.3, 0.1, 200))
    a = bootstrap_ci(values, n_iter=500, seed=42)
    b = bootstrap_ci(values, n_iter=500, seed=42)
    assert a == b


def test_bootstrap_ci_contains_mean() -> None:
    values = list(np.random.default_rng(0).normal(0.5, 0.05, 1000))
    mean, lo, hi = bootstrap_ci(values, n_iter=1000, seed=42)
    assert lo < mean < hi
    assert abs(mean - 0.5) < 0.02


def test_bootstrap_ci_empty_input() -> None:
    mean, lo, hi = bootstrap_ci([], n_iter=100, seed=42)
    assert (mean, lo, hi) == (0.0, 0.0, 0.0)


def test_paired_bootstrap_pvalue_all_zeros_is_one() -> None:
    p = paired_bootstrap_pvalue([0.0] * 100, n_iter=500, seed=42)
    assert abs(p - 1.0) < 1e-9


def test_paired_bootstrap_pvalue_monotonic_with_effect_size() -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.05, 500)
    p_small = paired_bootstrap_pvalue(list(0.005 + noise), n_iter=1000, seed=42)
    p_large = paired_bootstrap_pvalue(list(0.05 + noise), n_iter=1000, seed=42)
    assert p_large <= p_small


def test_paired_bootstrap_pvalue_large_effect_is_significant() -> None:
    rng = np.random.default_rng(0)
    deltas = list(0.1 + rng.normal(0, 0.01, 200))
    p = paired_bootstrap_pvalue(deltas, n_iter=1000, seed=42)
    assert p < 0.05


def test_paired_bootstrap_pvalue_deterministic_with_seed() -> None:
    deltas = list(np.random.default_rng(0).normal(0.01, 0.05, 100))
    p1 = paired_bootstrap_pvalue(deltas, n_iter=1000, seed=42)
    p2 = paired_bootstrap_pvalue(deltas, n_iter=1000, seed=42)
    assert p1 == p2


def test_paired_bootstrap_pvalue_in_unit_interval() -> None:
    rng = np.random.default_rng(0)
    for mu in (-0.1, -0.01, 0.0, 0.01, 0.1):
        deltas = list(mu + rng.normal(0, 0.05, 100))
        p = paired_bootstrap_pvalue(deltas, n_iter=500, seed=42)
        assert 0.0 <= p <= 1.0
