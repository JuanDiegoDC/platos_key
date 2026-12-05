"""Block G: the scale of the map (exploratory, after Milestone 2; nothing here enters a confirmatory number).

Block F found that a few training keys of Qwen2.5-7B (subjects whose last token is the first token of the
sequence) have a norm about 168 times the median and inflate the centered Frobenius norm behind the Procrustes
scale s = ‖Z_B‖_F / ‖Z_A‖_F. Two variants of the span-restricted map (DEVIATIONS.md 2026-11-30; no completion off
the training span), both fitted on training keys only:

  A, outlier-excluded: training facts whose key norm exceeds 5 times the layer's median norm, on the donor side or
     on the recipient side, are dropped from the means, the rotation and the Frobenius scale.
  B, scale only: the span-restricted map with its usual means and rotation, and
     s = median ‖z_B − μ_B‖ / median ‖z_A − μ_A‖ over the training facts.

Both give a pkt.maps.LinearMap, ẑ_B = μ_B + s · W (z_A − μ_A); every key (training or not, outlier or not) is
mapped with the fitted means and scale, whatever its own norm.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from pkt.maps import LinearMap, SpanFactor, fit_procrustes_span_restricted, fit_procrustes_span_restricted_factored

OUTLIER_FACTOR = 5.0  # the Block F 2c rule (scripts/m2x_keystats.py): norm > 5 x the median norm of the layer
VARIANTS = {"A": "A_outlier_excluded", "B": "B_median_scale"}  # variant -> results/m2x/scale/<directory>


def outlier_keys(K: np.ndarray, factor: float = OUTLIER_FACTOR) -> np.ndarray:
    """Bool [n]: keys whose (uncentered) L2 norm is strictly above factor x the median norm of these keys."""
    K = np.asarray(K, dtype=np.float64)
    if K.ndim != 2:
        raise ValueError(f"need a [n, d] key matrix, got shape {K.shape}")
    norms = np.linalg.norm(K, axis=1)
    return norms > factor * np.median(norms)


def keep_mask(K_A: np.ndarray, K_B: np.ndarray, factor: float = OUTLIER_FACTOR) -> np.ndarray:
    """Bool [n]: training facts kept by variant A (not an outlier key on the donor side nor on the recipient side)."""
    if len(K_A) != len(K_B):
        raise ValueError(f"need matching row counts, got {len(K_A)} and {len(K_B)}")
    return ~(outlier_keys(K_A, factor) | outlier_keys(K_B, factor))


def median_centered_norm(K: np.ndarray) -> float:
    """Median over keys of ‖z − μ‖, μ the mean of these keys."""
    K = np.asarray(K, dtype=np.float64)
    return float(np.median(np.linalg.norm(K - K.mean(axis=0), axis=1)))


def median_scale(K_A: np.ndarray, K_B: np.ndarray) -> float:
    """Variant B's scale: median ‖z_B − μ_B‖ / median ‖z_A − μ_A‖ over the training facts (usual means)."""
    if len(K_A) != len(K_B):
        raise ValueError(f"need matching row counts, got {len(K_A)} and {len(K_B)}")
    den = median_centered_norm(K_A)
    if den == 0:
        raise ValueError("donor keys have zero median centered norm")
    return median_centered_norm(K_B) / den


def with_scale(m: LinearMap, s: float) -> LinearMap:
    """The same means and W with another global scale."""
    return LinearMap(mu_A=m.mu_A, mu_B=m.mu_B, W=m.W, s=float(s))


def fit_outlier_excluded(K_A: np.ndarray, K_B: np.ndarray, device: str | None = None,
                         factor: float = OUTLIER_FACTOR) -> tuple[LinearMap, dict]:
    """Variant A (reference implementation): the span-restricted map fitted on the training facts that are not
    outlier keys on either side. With no outlier it is the span-restricted map itself (same call, same result)."""
    K_A, K_B = np.asarray(K_A, dtype=np.float64), np.asarray(K_B, dtype=np.float64)
    keep = keep_mask(K_A, K_B, factor)
    m, info = fit_procrustes_span_restricted(K_A[keep], K_B[keep], device=device) if not keep.all() \
        else fit_procrustes_span_restricted(K_A, K_B, device=device)
    return m, {**info, "n_excluded": int((~keep).sum()), "excluded_rows": np.flatnonzero(~keep).tolist(),
               "n_train_kept": int(keep.sum())}


def fit_scale_only(K_A: np.ndarray, K_B: np.ndarray, device: str | None = None) -> tuple[LinearMap, dict]:
    """Variant B (reference implementation): span-restricted means and rotation, median-norm scale."""
    m, info = fit_procrustes_span_restricted(K_A, K_B, device=device)
    return with_scale(m, median_scale(K_A, K_B)), {**info, "s_frobenius": float(m.s)}


class VariantFitter:
    """Maps of one directed pair for every grid cell, with per-layer caches (the sweep's fast path; it must agree
    with the reference functions above, tests/test_scale.py).

    keys_A(layer), keys_B(layer): the pair's training keys [n_train, d] (same facts, same row order).
    Cached per layer: the keys, their outlier mask, the median centered norm, and the QR factor of all training
    keys (pkt.maps.SpanFactor). Variant A needs the factor of the kept rows, which depends on the exclusion set of
    the cell (donor outliers at ℓA or recipient outliers at ℓB); those factors are cached by (layer, kept rows).
    Recipient-side caches are dropped when ℓB changes (the sweep goes through cells one ℓB at a time); donor-side
    factors of kept rows are capped at `max_kept_factors` (oldest dropped first).
    """

    def __init__(self, keys_A: Callable[[int], np.ndarray], keys_B: Callable[[int], np.ndarray],
                 device: str | None = None, factor: float = OUTLIER_FACTOR, max_kept_factors: int = 32):
        self._keys = {"A": keys_A, "B": keys_B}
        self.device, self.factor, self.max_kept = device, factor, max_kept_factors
        self._K: dict[tuple[str, int], np.ndarray] = {}
        self._out: dict[tuple[str, int], np.ndarray] = {}
        self._med: dict[tuple[str, int], float] = {}
        self._full: dict[tuple[str, int], SpanFactor] = {}
        self._kept: dict[tuple[str, int, bytes], SpanFactor] = {}
        self._lB: int | None = None
        self._span_memo: tuple | None = None  # ((ℓA, ℓB), map, info) of the last span-restricted fit

    def _span(self, lA: int, lB: int) -> tuple[LinearMap, dict]:
        """Span-restricted fit on all training keys; the last cell's result is kept (variants share it)."""
        if self._span_memo is None or self._span_memo[0] != (lA, lB):
            m, info = fit_procrustes_span_restricted_factored(self._full[("A", lA)], self._full[("B", lB)])
            self._span_memo = ((lA, lB), m, info)
        return self._span_memo[1], dict(self._span_memo[2])

    def _layer(self, side: str, layer: int) -> None:
        if (side, layer) in self._K:
            return
        if side == "B" and self._lB != layer:  # one recipient layer at a time
            for d in (self._K, self._out, self._med, self._full, self._kept):
                for k in [k for k in d if k[0] == "B"]:
                    del d[k]
            self._lB = layer
        K = np.asarray(self._keys[side](layer), dtype=np.float64)
        self._K[(side, layer)] = K
        self._out[(side, layer)] = outlier_keys(K, self.factor)
        self._med[(side, layer)] = median_centered_norm(K)
        self._full[(side, layer)] = SpanFactor(K, self.device)

    def outliers(self, side: str, layer: int) -> np.ndarray:
        self._layer(side, layer)
        return self._out[(side, layer)]

    def _kept_factor(self, side: str, layer: int, keep: np.ndarray) -> SpanFactor:
        key = (side, layer, keep.tobytes())
        if key not in self._kept:
            donors = [k for k in self._kept if k[0] == "A"]
            if side == "A" and len(donors) >= self.max_kept:
                del self._kept[donors[0]]
            self._kept[key] = SpanFactor(self._K[(side, layer)][keep], self.device)
        return self._kept[key]

    def fit(self, variant: str, lA: int, lB: int) -> tuple[LinearMap, dict]:
        """variant "span" (the span-restricted map, Frobenius scale), "A" or "B". Returns (map, info)."""
        if variant not in ("span", "A", "B"):
            raise ValueError(f"unknown variant {variant!r}")
        self._layer("B", lB)
        self._layer("A", lA)
        if variant in ("span", "B"):
            m, info = self._span(lA, lB)
            if variant == "B":
                s = self._med[("B", lB)] / self._med[("A", lA)]
                return with_scale(m, s), {**info, "s_frobenius": float(m.s)}
            return m, info
        keep = ~(self._out[("A", lA)] | self._out[("B", lB)])
        extra = {"n_excluded": int((~keep).sum()), "excluded_rows": np.flatnonzero(~keep).tolist(),
                 "n_train_kept": int(keep.sum()), "same_as_span_restricted": bool(keep.all())}
        if keep.all():
            m, info = self._span(lA, lB)
        else:
            m, info = fit_procrustes_span_restricted_factored(self._kept_factor("A", lA, keep), self._kept_factor("B", lB, keep))
        return m, {**info, **extra}


# -------------------------------------------------------------------------------------------------
# Stacked batches: several maps evaluated on the same recipient prompts in one generate call
# -------------------------------------------------------------------------------------------------


def stacked_order(n: int, k: int, batch_size: int) -> np.ndarray:
    """Row order [(variant, row), ...] for evaluating k value sets on the same n prompts with batches of
    k · batch_size: each stacked batch holds one standard batch (rows i .. i + batch_size − 1) k times, so every
    prompt is padded exactly as in the standard batch of the sweep protocol."""
    if n < 1 or k < 1 or batch_size < 1:
        raise ValueError("n, k and batch_size must be positive")
    out = []
    for start in range(0, n, batch_size):
        rows = range(start, min(start + batch_size, n))
        out.extend((v, r) for v in range(k) for r in rows)
    return np.array(out, dtype=np.int64)


def unstack(flat: list, order: np.ndarray, n: int, k: int) -> list[list]:
    """Inverse of stacked_order: flat results in stacked order -> one list of n results per variant."""
    if len(flat) != n * k or len(order) != n * k:
        raise ValueError("stacked results do not match n x k")
    out: list[list] = [[None] * n for _ in range(k)]
    for x, (v, r) in zip(flat, order):
        out[int(v)][int(r)] = x
    return out
