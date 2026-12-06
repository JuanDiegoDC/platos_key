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
