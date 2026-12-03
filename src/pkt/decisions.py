"""Registration 2 decision rules (Section 3) for P1–P4, over included pairs. P5 is in pkt.surfaces.

Medians are across included pairs. Thresholds are inclusive ("at least"). A Spearman ρ that is undefined (constant
surface) is kept as NaN; it fails any per-pair criterion it enters and is counted, never silently dropped.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from pkt.stats import spearman


def _arr(x) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.size == 0:
        raise ValueError("no included pairs")
    return a


def p1_decision(dist_raw, dist_z, rho_raw, rho_z, min_shrink: float = 0.10, min_rise: float = 0.20) -> dict:
    """P1 on mutual kNN: z-scoring (a) shrinks the median peak distance by >= 0.10 and (b) raises the median
    Spearman ρ by >= 0.20 (difference of medians across included pairs)."""
    dr, dz, rr, rz = map(_arr, (dist_raw, dist_z, rho_raw, rho_z))
    shrink = float(np.median(dr) - np.median(dz))
    rise = float(np.median(rz) - np.median(rr))
    eps = 1e-12  # inclusive thresholds, robust to float rounding of the differences
    return {"median_distance_raw": float(np.median(dr)), "median_distance_z": float(np.median(dz)),
            "median_rho_raw": float(np.median(rr)), "median_rho_z": float(np.median(rz)),
            "a_distance_shrink": shrink, "b_rho_rise": rise,
            "a_pass": bool(shrink >= min_shrink - eps), "b_pass": bool(rise >= min_rise - eps),
            "support": bool(shrink >= min_shrink - eps and rise >= min_rise - eps), "n_pairs": int(dr.size)}


def p2_decision(rho_rpa, rho_mknn_raw, test_diff, min_median: float = 0.70, min_gap: float = 0.30,
                max_diff: float = 0.05, min_share: float = 0.75) -> dict:
    """P2: (a) median ρ(RPA, transfer) >= 0.70; (b) ρ_RPA − ρ_mkNN,raw >= 0.30 in >= 75% of pairs; (c) |test transfer at
    the RPA-selected cell − at the validation-selected cell| <= 5 points in >= 75% of pairs."""
    r, m, t = map(_arr, (rho_rpa, rho_mknn_raw, test_diff))
    eps = 1e-12
    r_fail = np.nan_to_num(r, nan=-np.inf)  # an undefined ρ counts as failing, it is not dropped
    med = float(np.median(r_fail))
    share_gap = float(np.mean(np.nan_to_num(r - m, nan=-np.inf) >= min_gap - eps))
    share_close = float(np.mean(np.abs(t) <= max_diff + eps))
    a = bool(med >= min_median - eps)
    return {"median_rho_rpa": med, "a_median_rho_ge_0.70": a, "b_share_rho_gap_ge_0.30": share_gap,
            "c_share_within_5_points": share_close, "b_pass": bool(share_gap >= min_share),
            "c_pass": bool(share_close >= min_share), "support": bool(a and share_gap >= min_share and share_close >= min_share),
            "n_pairs": int(r.size), "n_undefined_rho": int(np.isnan(r).sum() + np.isnan(m).sum())}


def median_pair_diff_ci(pairs: Sequence[tuple[np.ndarray, np.ndarray]], n_boot: int = 1000, seed: int = 0,
                        alpha: float = 0.05) -> dict:
    """95% bootstrap CI of the median across pairs of (mean a − mean b), where a and b are paired per-fact outcomes
    of one pair (same test pairs). Each replicate resamples facts within every pair, the same indices for a and b."""
    rng = np.random.default_rng(seed)
    pairs = [(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)) for a, b in pairs]
    for a, b in pairs:
        if a.shape != b.shape:
            raise ValueError("paired outcomes must have the same length")
    point = float(np.median([a.mean() - b.mean() for a, b in pairs]))
    meds = np.empty(n_boot)
    for i in range(n_boot):
        diffs = []
        for a, b in pairs:
            idx = rng.integers(0, a.size, size=a.size)
            diffs.append(a[idx].mean() - b[idx].mean())
        meds[i] = np.median(diffs)
    lo, hi = np.quantile(meds, [alpha / 2, 1 - alpha / 2])
    return {"median": point, "lo": float(lo), "hi": float(hi), "n_boot": int(n_boot), "n_pairs": len(pairs)}


def p3_decision(probe_minus_pca: Sequence[dict], ci_k32: tuple[float, float], min_gap: float = 0.05,
                min_share: float = 0.75) -> dict:
    """P3: probe − PCA >= 5 points at every k <= 64 in >= 75% of included pairs, and the 95% CI of the median-pair
    difference at k = 32 excludes zero. `probe_minus_pca`: per pair, {k: difference}."""
    if not probe_minus_pca:
        raise ValueError("no included pairs")
    eps = 1e-12
    ok = [all(d[k] >= min_gap - eps for k in d if k <= 64) for d in probe_minus_pca]
    share = float(np.mean(ok))
    lo, hi = ci_k32
    excludes = bool(lo > 0 or hi < 0)
    return {"share_pairs_ge_5_all_k_le_64": share, "a_pass": bool(share >= min_share), "ci_k32": [float(lo), float(hi)],
            "b_ci_excludes_zero": excludes, "support": bool(share >= min_share and excludes), "n_pairs": len(ok)}


def p4_decision(gap, mismatch, min_rho: float = 0.5) -> dict:
    """P4: Spearman ρ across included pairs between (rescaled ridge − rotation accuracy) and spectral mismatch >= 0.5.
    Low-powered with few pairs; reported as such."""
    g, m = _arr(gap), _arr(mismatch)
    rho = spearman(g, m)
    return {"rho": rho, "support": bool(not np.isnan(rho) and rho >= min_rho), "n_pairs": int(g.size),
            "note": "low power: one value per included pair"}
