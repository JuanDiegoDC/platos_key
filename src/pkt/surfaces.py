"""Surfaces over the layer grid (Registration 2): per-fact outcomes -> accuracy surface, peak-region centroid,
P5's Δ = donor peak depth − recipient peak depth with a bootstrap CI over validation facts, and per-model role
depths (descriptive).

A surface is a DataFrame with columns layer_A, layer_B, value (one row per grid cell). Depth of layer ℓ is
(ℓ + 1) / n_layers, as everywhere in the project (pkt.evaluate.depth_fraction).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PEAK_FRAC = 0.90  # Registration 2: cells whose value is at least 90% of the surface's maximum


def peak_centroid(surface: pd.DataFrame, n_layers_A: int, n_layers_B: int, frac: float = PEAK_FRAC) -> dict:
    """Mean (donor depth, recipient depth) of all cells with value >= frac · max (inclusive).

    Undefined (NaN, undefined=True) when the maximum is not positive: on a surface that is zero everywhere every
    cell would be "in the peak", which says nothing about where transfer peaks (Registration 2, included pairs).
    """
    v = surface["value"].to_numpy(dtype=np.float64)
    if np.isnan(v).any():
        raise ValueError("surface has NaN values")
    if len(v) == 0:
        raise ValueError("empty surface")
    vmax = float(v.max())
    if vmax <= 0:
        return {"depth_A": float("nan"), "depth_B": float("nan"), "n_cells": 0, "max": vmax, "undefined": True}
    mask = v >= frac * vmax
    dA = (surface["layer_A"].to_numpy()[mask] + 1) / n_layers_A
    dB = (surface["layer_B"].to_numpy()[mask] + 1) / n_layers_B
    return {"depth_A": float(dA.mean()), "depth_B": float(dB.mean()), "n_cells": int(mask.sum()), "max": vmax,
            "undefined": False}


def outcome_matrix(outcomes: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Long per-fact outcomes (layer_A, layer_B, pair_idx, success) -> (cells, matrix [n_cells, n_facts]).

    Every cell must hold the same set of validation pairs (the sweep evaluates one fixed pairing everywhere).
    """
    wide = outcomes.pivot_table(index=["layer_A", "layer_B"], columns="pair_idx", values="success", aggfunc="first")
    if wide.isna().any().any():
        raise ValueError("cells hold different sets of validation pairs; per-fact outcomes are incomplete")
    counts = outcomes.groupby(["layer_A", "layer_B"]).size()
    if (counts != wide.shape[1]).any():
        raise ValueError("duplicate (cell, pair_idx) rows in per-fact outcomes")
    cells = wide.index.to_frame(index=False)
    return cells, wide.to_numpy(dtype=np.float64)


def surface_from_outcomes(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Accuracy per cell from long per-fact outcomes."""
    cells, M = outcome_matrix(outcomes)
    return cells.assign(value=M.mean(axis=1))


def p5_delta(outcomes: pd.DataFrame, n_layers_A: int, n_layers_B: int, n_boot: int = 1000, seed: int = 0,
             alpha: float = 0.05, frac: float = PEAK_FRAC) -> dict:
    """P5 for one pair: Δ = donor peak depth − recipient peak depth of the validation transfer surface.

    95% CI: percentile bootstrap over validation facts. Each replicate draws facts with replacement once and uses
    the same draw in every cell (cells share facts, so their accuracies are correlated), then recomputes the
    surface, its peak region and Δ. Replicates whose surface is zero everywhere are undefined and are counted,
    not used.
    """
    cells, M = outcome_matrix(outcomes)
    lA, lB = cells["layer_A"].to_numpy(), cells["layer_B"].to_numpy()

    def delta_of(values: np.ndarray) -> tuple[float, float]:
        p = peak_centroid(pd.DataFrame({"layer_A": lA, "layer_B": lB, "value": values}), n_layers_A, n_layers_B, frac)
        return p["depth_A"], p["depth_B"]

    dA, dB = delta_of(M.mean(axis=1))
    rng = np.random.default_rng(seed)
    n = M.shape[1]
    boots = []
    n_undefined = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bA, bB = delta_of(M[:, idx].mean(axis=1))
        if np.isnan(bA):
            n_undefined += 1
            continue
        boots.append(bA - bB)
    lo, hi = (np.quantile(boots, [alpha / 2, 1 - alpha / 2]) if boots else (np.nan, np.nan))
    return {"delta": float(dA - dB), "donor_peak_depth": float(dA), "recipient_peak_depth": float(dB),
            "lo": float(lo), "hi": float(hi), "n_boot": int(n_boot), "n_boot_undefined": int(n_undefined),
            "n_facts": int(n), "n_cells": int(M.shape[0])}


def p5_decision(deltas: list[float], min_median: float = 0.15, min_share_positive: float = 0.75) -> dict:
    """Registration 2, P5: support iff median Δ >= 0.15 and Δ > 0 in at least 75% of included pairs."""
    d = np.asarray(deltas, dtype=np.float64)
    if d.size == 0 or np.isnan(d).any():
        raise ValueError("P5 needs one defined Δ per included pair")
    med = float(np.median(d))
    share = float((d > 0).mean())
    return {"median_delta": med, "share_positive": share, "n_pairs": int(d.size),
            "a_median_ge_0.15": bool(med >= min_median), "b_share_positive_ge_0.75": bool(share >= min_share_positive),
            "support": bool(med >= min_median and share >= min_share_positive)}


def role_depths(peaks: dict[tuple[str, str], tuple[float, float]]) -> dict:
    """Descriptive (P5 secondary): per model, mean peak depth as donor minus mean peak depth as recipient.

    `peaks` maps (donor, recipient) -> (donor peak depth, recipient peak depth). None where a role has no pair.
    """
    models = sorted({m for pair in peaks for m in pair})
    out = {}
    for m in models:
        as_donor = [v[0] for (d, _), v in peaks.items() if d == m]
        as_recipient = [v[1] for (_, r), v in peaks.items() if r == m]
        md = float(np.mean(as_donor)) if as_donor else None
        mr = float(np.mean(as_recipient)) if as_recipient else None
        out[m] = {"mean_donor_depth": md, "mean_recipient_depth": mr, "n_as_donor": len(as_donor),
                  "n_as_recipient": len(as_recipient),
                  "donor_minus_recipient": (md - mr) if md is not None and mr is not None else None}
    return out
