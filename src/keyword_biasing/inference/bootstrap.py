"""Bootstrap CI + paired bootstrap significance test for ASR metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def bootstrap_ci(
    per_sample_values: Sequence[float],
    n_iter: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(per_sample_values, dtype=np.float64)
    n = values.shape[0]
    if n == 0:
        return 0.0, 0.0, 0.0
    samples = rng.choice(values, size=(n_iter, n), replace=True)
    means = samples.mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(means.mean()), float(lo), float(hi)


def paired_bootstrap_pvalue(
    deltas: Sequence[float],
    n_iter: int = 1000,
    seed: int = 42,
) -> float:
    rng = np.random.default_rng(seed)
    values = np.asarray(deltas, dtype=np.float64)
    n = values.shape[0]
    if n == 0:
        return 1.0
    boot_means = rng.choice(values, size=(n_iter, n), replace=True).mean(axis=1)
    p = 2.0 * min(float((boot_means >= 0).mean()), float((boot_means <= 0).mean()))
    return min(p, 1.0)
