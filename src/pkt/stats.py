"""Bootstrap confidence intervals, flip shares, Spearman correlation."""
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


def flip_share(outcomes_a, outcomes_b) -> dict:
    """Share of per-fact outcomes that differ between two evaluations of the same facts (noise floor)."""
    a = np.asarray(outcomes_a, dtype=bool).ravel()
    b = np.asarray(outcomes_b, dtype=bool).ravel()
    if a.shape != b.shape:
        raise ValueError(f"outcome vectors differ in length: {a.shape} vs {b.shape}")
    n_flip = int((a != b).sum())
    return {"n": int(a.size), "n_flipped": n_flip, "flip_share": float(n_flip / a.size) if a.size else float("nan")}


def spearman(x, y) -> float:
    """Spearman's ρ (Pearson correlation of average ranks). NaN when either input is constant (ρ undefined);
    callers count and report such cases."""
    from scipy.stats import rankdata

    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError(f"length mismatch: {x.size} vs {y.size}")
    if np.isnan(x).any() or np.isnan(y).any():
        raise ValueError("NaN in Spearman input")
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])
