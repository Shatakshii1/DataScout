"""Small-sample statistics. With 20-60 questions a few points of difference between methods is mostly noise, so every
reported rate gets a bootstrap confidence interval, and method comparisons use a PAIRED bootstrap (same questions)."""
from __future__ import annotations

import numpy as np


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high) percentile bootstrap CI for the mean of `values` (e.g. 0/1 passes or reciprocal ranks)."""
    v = np.asarray(list(values), dtype=float)
    if v.size == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a, b, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """(mean(a-b), low, high). If the interval excludes 0, the difference is unlikely to be question-sampling noise."""
    a, b = np.asarray(list(a), dtype=float), np.asarray(list(b), dtype=float)
    if a.size != b.size:
        raise ValueError("paired samples must have the same length")
    return bootstrap_ci(a - b, n_boot, alpha, seed)


def fmt_ci(ci: tuple[float, float, float], pct: bool = True) -> str:
    m, lo, hi = ci
    if m != m:
        return "n/a"
    return f"{m * 100:.0f}% [{lo * 100:.0f}-{hi * 100:.0f}]" if pct else f"{m:.3f} [{lo:.3f}-{hi:.3f}]"
