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
