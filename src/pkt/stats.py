"""Bootstrap confidence intervals (permutation tests and Spearman are added in Milestone 2)."""
from __future__ import annotations

import numpy as np


def bootstrap_ci(successes, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CI for a proportion, resampling facts. Returns mean, lo, hi, n, n_boot."""
    x = np.asarray(successes, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("cannot bootstrap an empty sample")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi), "n": int(x.size), "n_boot": int(n_boot)}
