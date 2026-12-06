"""Milestone 3 (Registration 3, https://osf.io/d37us): the frozen depth template T and the decisions H1-H5.

Pure helpers, tested in tests/test_m3.py. Nothing here loads a model.

Template T (Registration 3, Section 4): built once from the Milestone 2 validation transfer surfaces under map A
with the Block F step 1d functions of pkt.m2x (binned_normalised_surface, mean_template, rank1_template,
interpolate_template); see scripts/m3_template.py. T is a 10 x 10 array of values at the bin centres
0.05 ... 0.95 (donor depth x recipient depth).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from pkt import m2x
from pkt.evaluate import layer_grid

N_BINS = 10


# -------------------------------------------------------------------------------------------------
# Template
# -------------------------------------------------------------------------------------------------


def build_template(surfaces: list[tuple[pd.DataFrame, int, int]]) -> dict:
    """Registration 3, Section 4, steps 1-4. `surfaces`: one (surface, n_layers_A, n_layers_B) per pair, surface =
    DataFrame(layer_A, layer_B, value). Returns the binned surfaces, their mean, the rank-1 factors and T."""
    if not surfaces:
        raise ValueError("no surfaces")
    binned = [m2x.binned_normalised_surface(s, nA, nB, N_BINS) for s, nA, nB in surfaces]  # steps 1 and 2
    mean = m2x.mean_template(binned)  # step 3
    T, f, g = m2x.rank1_template(mean)  # step 4
    if (f < 0).any() or (g < 0).any():
        raise ValueError("the rank-1 factors are not all nonnegative; Registration 3 asks for nonnegative signs")
    return {"binned": binned, "binned_mean": mean, "f_donor": f, "g_recipient": g, "T": T}


def template_sha256(T: np.ndarray) -> str:
    """sha256 of T as 100 little-endian float64 values in C order (donor bin major)."""
    T = np.asarray(T)
    if T.shape != (N_BINS, N_BINS):
        raise ValueError(f"T must be {N_BINS}x{N_BINS}, got {T.shape}")
    return hashlib.sha256(np.ascontiguousarray(T, dtype="<f8").tobytes()).hexdigest()


def load_template(path: str = "results/m3_template/template.json") -> np.ndarray:
    """The frozen T from its committed JSON; fails if the values do not hash to the recorded sha256."""
    import json

    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    T = np.array(d["T"], dtype=np.float64)
    if template_sha256(T) != d["T_sha256_le_float64_c_order"]:
        raise ValueError(f"{path}: T does not match its recorded sha256")
    return T


def template_surface(T: np.ndarray, n_layers_A: int, n_layers_B: int, layers_A: list[int] | None = None,
                     layers_B: list[int] | None = None) -> pd.DataFrame:
    """Step 5: T at every cell of a pair's grid (default: Registration 2's full-depth grid), by bilinear
    interpolation between bin centres, constant beyond the outer centres. Depth = (layer + 1) / n_layers."""
    layers_A = layer_grid(n_layers_A, 1.0) if layers_A is None else list(layers_A)
    layers_B = layer_grid(n_layers_B, 1.0) if layers_B is None else list(layers_B)
    a, b = np.meshgrid(layers_A, layers_B, indexing="ij")
    a, b = a.ravel(), b.ravel()
    v = m2x.interpolate_template(np.asarray(T, dtype=np.float64), (a + 1) / n_layers_A, (b + 1) / n_layers_B)
    return pd.DataFrame({"layer_A": a.astype(int), "layer_B": b.astype(int), "value": v})


def template_cell(surface: pd.DataFrame) -> tuple[int, int]:
    """H3: the cell where the interpolated T is largest; ties go to the lower donor layer, then the lower recipient
    layer. Exact equality decides a tie (no tolerance)."""
    g = surface.sort_values(["layer_A", "layer_B"]).reset_index(drop=True)
    row = g[g["value"] == g["value"].max()].iloc[0]
    return int(row["layer_A"]), int(row["layer_B"])


# -------------------------------------------------------------------------------------------------
# Pairs, map A's shuffled-correspondence control
# -------------------------------------------------------------------------------------------------

MAP_DIRS = {"A": "A_outlier_excluded", "F": "F_span_frobenius"}  # map -> results/m3_sweep/<directory>


def milestone3_models(models_yaml: str = "configs/models.yaml") -> list[str]:
    import yaml

    with open(models_yaml, encoding="utf-8") as f:
        return [m["short"] for m in yaml.safe_load(f)["milestone_3"]]


def milestone3_pair_names(models_yaml: str = "configs/models.yaml") -> list[str]:
    """The 12 directed pairs among the Milestone 3 models, "<donor>__to__<recipient>" (configs/models.yaml order)."""
    shorts = milestone3_models(models_yaml)
    return [f"{d}__to__{r}" for d in shorts for r in shorts if d != r]


def fit_shuffled_map_A(K_A: np.ndarray, K_B: np.ndarray, map_A, seed: int, device: str | None = None):
    """Shuffled-correspondence control with map A's means and scale (Registration 3, Section 4).

    The training facts map A keeps at this cell (pkt.scale.keep_mask) are the fitting set. Their donor rows are
    permuted (numpy default_rng(seed).permutation, as pkt.maps.fit_shuffled_procrustes) and the span-restricted
    rotation is fitted on the broken correspondences. Permuting rows within the kept set leaves both means and
    both centred Frobenius norms unchanged, so the control has map A's means and scale; they are checked and then
    taken from map A itself, so they are identical to the last bit. Returns (LinearMap, info).
    """
    from pkt.maps import LinearMap, fit_procrustes_span_restricted
    from pkt.scale import keep_mask

    K_A, K_B = np.asarray(K_A, dtype=np.float64), np.asarray(K_B, dtype=np.float64)
    keep = keep_mask(K_A, K_B)
    KA_k, KB_k = K_A[keep], K_B[keep]
    perm = np.random.default_rng(seed).permutation(len(KA_k))
    m, info = fit_procrustes_span_restricted(KA_k[perm], KB_k, device=device)
    if not (np.allclose(m.mu_A, map_A.mu_A, rtol=1e-9, atol=1e-9) and np.allclose(m.mu_B, map_A.mu_B, rtol=1e-9, atol=1e-9)
            and np.isclose(m.s, map_A.s, rtol=1e-9)):
        raise RuntimeError("the shuffled control's means or scale differ from map A's; was map_A fitted on these keys?")
    return LinearMap(mu_A=map_A.mu_A, mu_B=map_A.mu_B, W=m.W, s=float(map_A.s)), {**info, "n_train_kept": int(keep.sum())}


# -------------------------------------------------------------------------------------------------
# Decisions (Registration 3, Section 3). Thresholds are inclusive; an undefined value fails what it enters.
# -------------------------------------------------------------------------------------------------


def _share(flags) -> float:
    flags = list(flags)
    return float(np.mean(flags)) if flags else float("nan")


def h2_decision(rho_T: list[float], rho_knn: list[float], min_median: float = 0.70, min_gap: float = 0.30,
                min_share: float = 0.75) -> dict:
    """H2: (a) median rho_T >= 0.70; (b) rho_T - rho_kNN >= 0.30 in at least 75% of included pairs."""
    t, k = np.asarray(rho_T, dtype=np.float64), np.asarray(rho_knn, dtype=np.float64)
    if t.size == 0 or t.shape != k.shape:
        raise ValueError("H2 needs one rho_T and one rho_kNN per included pair")
    med = float(np.median(t)) if not np.isnan(t).any() else float("nan")
    gap = t - k
    ok = [bool(g >= min_gap) for g in gap]  # NaN compares False
    a, b = bool(med >= min_median), bool(_share(ok) >= min_share)
    return {"n_pairs": int(t.size), "median_rho_T": med, "median_rho_kNN": float(np.nanmedian(k)) if not np.isnan(k).all() else float("nan"),
            "n_undefined": int(np.isnan(t).sum() + np.isnan(k).sum()), "n_gap_ge_0.30": int(sum(ok)), "share_gap_ge_0.30": _share(ok),
            "a_median_rho_T_ge_0.70": a, "b_gap_ge_0.30_in_75pct": b, "support": a and b}


def h3_decision(template_acc: list[float], val_acc: list[float], within: float = 0.05, min_share: float = 0.50,
                min_ratio: float = 0.80) -> dict:
    """H3: (a) |template-cell test transfer - validation-cell test transfer| <= 5 points in at least 50% of included
    pairs; (b) median ratio template / validation >= 0.80."""
    t, v = np.asarray(template_acc, dtype=np.float64), np.asarray(val_acc, dtype=np.float64)
    if t.size == 0 or t.shape != v.shape or (v <= 0).any():
        raise ValueError("H3 needs one template-cell and one positive validation-cell transfer per included pair")
    ok = np.abs(t - v) <= within + 1e-12
    ratio = t / v
    a, b = bool(ok.mean() >= min_share), bool(np.median(ratio) >= min_ratio)
    return {"n_pairs": int(t.size), "n_within_5_points": int(ok.sum()), "share_within_5_points": float(ok.mean()),
            "median_ratio": float(np.median(ratio)), "median_template": float(np.median(t)), "median_validation": float(np.median(v)),
            "a_within_5_points_in_50pct": a, "b_median_ratio_ge_0.80": b, "support": a and b}


def direction_distance(peak_xy: tuple[float, float], peak_yx: tuple[float, float]) -> float:
    """H4's D. peak_xy = (donor depth, recipient depth) of X->Y, i.e. (X depth, Y depth); peak_yx = (donor depth,
    recipient depth) of Y->X, i.e. (Y depth, X depth). Euclidean distance on the (X depth, Y depth) plane."""
    return float(np.hypot(peak_xy[0] - peak_yx[1], peak_xy[1] - peak_yx[0]))


def symmetric_miss(score_peak_xy: tuple[float, float], peak_xy: tuple[float, float], peak_yx: tuple[float, float]) -> float:
    """Mean distance from a score's peak (on X->Y's axes: X depth, Y depth) to the two directions' transfer peaks.
    By the triangle inequality it is at least D / 2."""
    d1 = np.hypot(score_peak_xy[0] - peak_xy[0], score_peak_xy[1] - peak_xy[1])
    d2 = np.hypot(score_peak_xy[0] - peak_yx[1], score_peak_xy[1] - peak_yx[0])
    return float((d1 + d2) / 2)


def h4_decision(D: list[float], min_D: float = 0.30, min_share: float = 0.75) -> dict:
    """H4: D >= 0.30 in at least 75% of unordered pairs with both directions included; fewer than two: untestable."""
    d = np.asarray(D, dtype=np.float64)
    if d.size < 2:
        return {"n_unordered_pairs": int(d.size), "testable": False, "support": None,
                "note": "fewer than two unordered pairs have both directions included"}
    ok = d >= min_D  # NaN compares False
    return {"n_unordered_pairs": int(d.size), "testable": True, "n_D_ge_0.30": int(ok.sum()), "share_D_ge_0.30": float(ok.mean()),
            "min_D": float(np.nanmin(d)), "median_D": float(np.nanmedian(d)), "max_D": float(np.nanmax(d)),
            "support": bool(ok.mean() >= min_share)}


def affected_models(adds_start_token: dict[str, bool], n_position0_train: dict[str, int], min_facts: int = 5) -> list[str]:
    """H5: a model without a start token that has at least 5 position-0 facts among its training facts."""
    return [m for m in adds_start_token if not adds_start_token[m] and n_position0_train[m] >= min_facts]


def position0_norm_ratios(norms: np.ndarray, is_position0: np.ndarray) -> dict:
    """One layer: norms [n] of a model's training keys, is_position0 bool [n]. Ratios of the smallest and of the
    median position-0 key norm to the median norm of all training keys at the layer."""
    norms, p0 = np.asarray(norms, dtype=np.float64), np.asarray(is_position0, dtype=bool)
    if not p0.any():
        raise ValueError("no position-0 key")
    med = float(np.median(norms))
    return {"median_norm_all": med, "min_ratio": float(norms[p0].min() / med), "median_ratio": float(np.median(norms[p0]) / med),
            "max_ratio": float(norms[p0].max() / med)}


def h5_decision(affected: list[str], share_layers_ge_10x: dict[str, float], gains: dict[str, float],
                pair_models: dict[str, tuple[str, str]], adds_start_token: dict[str, bool], min_gain: float = 5.0,
                max_abs_gain: float = 2.0) -> dict:
    """H5. share_layers_ge_10x: affected model -> share of its grid layers where every position-0 training key has
    a norm >= 10 x the layer median. gains: included pair -> test gain of map A over map F in percentage points.
    (a) every affected model has a share above one half; (b) median gain >= 5 points over pairs with at least one
    affected model; (c) median |gain| <= 2 points over pairs between two start-token models. A part that cannot be
    evaluated is untestable (None); `support` is over the testable parts and None when none is testable."""
    a = None if not affected else bool(all(share_layers_ge_10x[m] > 0.5 for m in affected))
    with_aff = [p for p, (d, r) in pair_models.items() if p in gains and (d in affected or r in affected)]
    both_bos = [p for p, (d, r) in pair_models.items() if p in gains and adds_start_token[d] and adds_start_token[r]]
    med_b = float(np.median([gains[p] for p in with_aff])) if with_aff else None
    med_c = float(np.median([abs(gains[p]) for p in both_bos])) if both_bos else None
    b = None if med_b is None else bool(med_b >= min_gain)
    c = None if med_c is None else bool(med_c <= max_abs_gain)
    parts = {"a": a, "b": b, "c": c}
    testable = [k for k, v in parts.items() if v is not None]
    return {"affected_models": list(affected), "a_position0_norms_ge_10x_at_majority_of_layers": a,
            "b_median_gain_ge_5_points": b, "b_median_gain": med_b, "b_pairs": with_aff,
            "c_median_abs_gain_le_2_points": c, "c_median_abs_gain": med_c, "c_pairs": both_bos,
            "untestable_parts": [k for k, v in parts.items() if v is None],
            "support": (bool(all(parts[k] for k in testable)) if testable else None)}
