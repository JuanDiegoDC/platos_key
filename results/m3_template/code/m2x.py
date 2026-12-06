"""Block F: exploratory analyses after Milestone 2 (nothing here enters a confirmatory number).

Pure helpers (tested in tests/test_m2x.py) for:
  - chance rates with and without replacement (step 1b);
  - symmetry of the two directions of an unordered pair (step 1c);
  - depth templates (step 1d);
  - identity-plus-scale maps between layers of one model (step 2b);
  - Procrustes on per-dimension z-scored keys (step 2c);
  - completion and reading-finished layers (step 2e);
  - attention knockout hooks (step 2e).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pkt.maps import LinearMap, SpanFactor, fit_procrustes_factored

# -------------------------------------------------------------------------------------------------
# 1b. Chance rates
# -------------------------------------------------------------------------------------------------


def chance_within_relation(relations, objects, replacement: bool) -> dict:
    """Chance that a fact drawn from the same relation has the donor's answer, weighted by each relation's facts.

    replacement=True: sum over answers of p², the fact may match itself (the old pair-count column).
    replacement=False: sum over answers of c(c−1) / (n(n−1)), another fact drawn without replacement
    (Registration 2's definition). Relations with a single fact have no other fact; they are left out of the
    weights and counted.
    """
    df = pd.DataFrame({"relation": list(relations), "object": list(objects)})
    if df.empty:
        raise ValueError("no facts")
    num, weight, excluded = 0.0, 0, 0
    for _, g in df.groupby("relation"):
        n = len(g)
        c = g["object"].value_counts().to_numpy(dtype=np.float64)
        if replacement:
            rate = float(((c / n) ** 2).sum())
        elif n < 2:
            excluded += n
            continue
        else:
            rate = float((c * (c - 1)).sum() / (n * (n - 1)))
        num += n * rate
        weight += n
    return {"rate": num / weight if weight else None, "n_weighted": int(weight), "n_excluded_singleton": int(excluded)}


# -------------------------------------------------------------------------------------------------
# 1c. Symmetry
# -------------------------------------------------------------------------------------------------


def to_matrix(surface: pd.DataFrame, value: str = "value") -> tuple[np.ndarray, list[int], list[int]]:
    """Long surface (layer_A, layer_B, value) -> (matrix [n_A, n_B], layers_A, layers_B). Every cell must exist."""
    wide = surface.pivot(index="layer_A", columns="layer_B", values=value)
    if wide.isna().any().any():
        raise ValueError("surface does not cover the full grid")
    return wide.to_numpy(dtype=np.float64), [int(x) for x in wide.index], [int(x) for x in wide.columns]


def from_matrix(M: np.ndarray, layers_A: list[int], layers_B: list[int]) -> pd.DataFrame:
    """Inverse of to_matrix."""
    M = np.asarray(M)
    if M.shape != (len(layers_A), len(layers_B)):
        raise ValueError(f"matrix {M.shape} does not match the grid {len(layers_A)}x{len(layers_B)}")
    a, b = np.meshgrid(layers_A, layers_B, indexing="ij")
    return pd.DataFrame({"layer_A": a.ravel(), "layer_B": b.ravel(), "value": M.ravel()})


def transpose_surface(surface: pd.DataFrame) -> pd.DataFrame:
    """Swap the roles of donor and recipient: the surface of Y→X on the axes of X→Y (or back)."""
    out = surface.rename(columns={"layer_A": "layer_B", "layer_B": "layer_A"})
    return out[["layer_A", "layer_B"] + [c for c in out.columns if c not in ("layer_A", "layer_B")]] \
        .sort_values(["layer_A", "layer_B"]).reset_index(drop=True)


def symmetric_rho_bound(c: float) -> float:
    """Upper bound on the mean of ρ(S, T1) and ρ(S, T2) for one score S, when ρ(T1, T2) = c.

    With standardized rank vectors s, r1, r2 (unit norm): (ρ1 + ρ2)/2 = s·(r1 + r2)/2 <= |r1 + r2|/2
    = sqrt((1 + c)/2). A symmetric score gives one surface for both directions, so it is bound by this.
    """
    if not -1.0 <= c <= 1.0:
        raise ValueError(f"correlation out of range: {c}")
    return float(np.sqrt((1.0 + c) / 2.0))


def antisymmetric_rank_share(t1: np.ndarray, t2: np.ndarray) -> float:
    """Share of rank variance of the two directions' surfaces (on one plane) that sits in the antisymmetric part.

    r1, r2 = standardized ranks; symmetric part (r1 + r2)/2, antisymmetric (r1 − r2)/2. The two parts are
    orthogonal and their squared norms sum to (|r1|² + |r2|²)/2, so the share is |r1 − r2|² / (2(|r1|² + |r2|²))
    = (1 − ρ)/2.
    """
    from scipy.stats import rankdata

    r1, r2 = rankdata(np.ravel(t1)), rankdata(np.ravel(t2))
    if r1.std() == 0 or r2.std() == 0:
        return float("nan")
    r1, r2 = (r1 - r1.mean()) / r1.std(), (r2 - r2.mean()) / r2.std()
    return float(((r1 - r2) ** 2).sum() / (2 * ((r1 ** 2).sum() + (r2 ** 2).sum())))


# -------------------------------------------------------------------------------------------------
# 1d. Depth templates
# -------------------------------------------------------------------------------------------------

N_BINS = 10


def depth_bin(depth: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Bin index of a depth in (0, 1]: bins (0, 1/n], (1/n, 2/n], ..., ((n−1)/n, 1]."""
    d = np.asarray(depth, dtype=np.float64)
    if (d <= 0).any() or (d > 1 + 1e-12).any():
        raise ValueError("depth must be in (0, 1]")
    return np.clip(np.ceil(d * n_bins - 1e-9).astype(int) - 1, 0, n_bins - 1)


def binned_normalised_surface(surface: pd.DataFrame, n_layers_A: int, n_layers_B: int, n_bins: int = N_BINS) -> np.ndarray:
    """A surface divided by its maximum, averaged within an n_bins x n_bins grid of (donor, recipient) depth bins.
    Fails if a bin holds no cell (the layer grid is too coarse) or if the maximum is not positive."""
    v = surface["value"].to_numpy(dtype=np.float64)
    if v.max() <= 0:
        raise ValueError("surface maximum is not positive; cannot normalise")
    bA = depth_bin((surface["layer_A"].to_numpy() + 1) / n_layers_A, n_bins)
    bB = depth_bin((surface["layer_B"].to_numpy() + 1) / n_layers_B, n_bins)
    total = np.zeros((n_bins, n_bins))
    count = np.zeros((n_bins, n_bins))
    np.add.at(total, (bA, bB), v / v.max())
    np.add.at(count, (bA, bB), 1)
    if (count == 0).any():
        raise ValueError("a depth bin holds no grid cell")
    return total / count


def mean_template(binned: list[np.ndarray]) -> np.ndarray:
    """Template (i): mean over training pairs of their binned normalised surfaces."""
    if not binned:
        raise ValueError("no training pairs")
    return np.mean(np.stack(binned), axis=0)


def rank1_template(template: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Template (ii): best rank-1 approximation f(donor depth) · g(recipient depth) in the least-squares sense
    (top singular triple). Returns (outer product, f, g) with f, g signed so that their sums are non-negative."""
    U, S, Vt = np.linalg.svd(np.asarray(template, dtype=np.float64))
    f, g = U[:, 0] * np.sqrt(S[0]), Vt[0] * np.sqrt(S[0])
    if f.sum() < 0:
        f, g = -f, -g
    return np.outer(f, g), f, g


def interpolate_template(template: np.ndarray, depth_A: np.ndarray, depth_B: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of a binned template (values at bin centres) to (depth_A[i], depth_B[i]) points.
    Depths outside the outermost bin centres take the value at the edge (no extrapolation)."""
    from scipy.interpolate import RegularGridInterpolator

    n = template.shape[0]
    centres = (np.arange(n) + 0.5) / n
    f = RegularGridInterpolator((centres, centres), np.asarray(template, dtype=np.float64), method="linear")
    pts = np.stack([np.clip(depth_A, centres[0], centres[-1]), np.clip(depth_B, centres[0], centres[-1])], axis=1)
    return f(pts)


def matched_depth_template(depth_A: np.ndarray, depth_B: np.ndarray) -> np.ndarray:
    """Template (iii): −|donor depth − recipient depth|."""
    return -np.abs(np.asarray(depth_A, dtype=np.float64) - np.asarray(depth_B, dtype=np.float64))


# -------------------------------------------------------------------------------------------------
# 2b. Identity plus one global scale between two layers of the same model
# -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScaleMap:
    """z_j = μ_j + s · (z_i − μ_i), with s = ‖Z_j‖_F / ‖Z_i‖_F on training keys (no rotation)."""

    mu_src: np.ndarray
    mu_dst: np.ndarray
    s: float

    def apply(self, z: np.ndarray) -> np.ndarray:
        return self.mu_dst + self.s * (np.asarray(z, dtype=np.float64) - self.mu_src)


def fit_scale_map(K_src: np.ndarray, K_dst: np.ndarray) -> ScaleMap:
    """Fit on training keys of one model at a source layer i and a write layer j (same facts, same width)."""
    K_src, K_dst = np.asarray(K_src, dtype=np.float64), np.asarray(K_dst, dtype=np.float64)
    if K_src.shape != K_dst.shape or K_src.ndim != 2 or K_src.shape[0] < 2:
        raise ValueError(f"need two [n >= 2, d] key matrices of the same shape, got {K_src.shape} and {K_dst.shape}")
    mu_s, mu_d = K_src.mean(axis=0), K_dst.mean(axis=0)
    n_s, n_d = np.linalg.norm(K_src - mu_s), np.linalg.norm(K_dst - mu_d)
    if n_s == 0:
        raise ValueError("source keys have zero variance")
    return ScaleMap(mu_src=mu_s, mu_dst=mu_d, s=float(n_d / n_s))


# -------------------------------------------------------------------------------------------------
# 2c. Procrustes on per-dimension z-scored keys
# -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ZscoreMap:
    """ẑ_B = μ_B + σ_B ⊙ inner((z_A − μ_A) / σ_A): Procrustes (rotation plus one global scale) fitted between
    the two models' z-scored training keys, then mapped back to the recipient's units."""

    mu_A: np.ndarray
    sd_A: np.ndarray
    mu_B: np.ndarray
    sd_B: np.ndarray
    inner: LinearMap

    def apply(self, z_A: np.ndarray) -> np.ndarray:
        return self.mu_B + self.sd_B * self.inner.apply((np.asarray(z_A, dtype=np.float64) - self.mu_A) / self.sd_A)


@dataclass
class ZscoreFactor:
    """Training keys of one model at one layer, z-scored per dimension (training mean, std with ddof=0, the
    statistics P1 used), with the QR factor of the z-scored keys for the fast Procrustes path."""

    mu: np.ndarray
    sd: np.ndarray
    factor: SpanFactor

    @classmethod
    def build(cls, K_train: np.ndarray, device: str | None = None) -> "ZscoreFactor":
        K = np.asarray(K_train, dtype=np.float64)
        mu, sd = K.mean(axis=0), K.std(axis=0)
        if (sd == 0).any():
            raise ValueError(f"{int((sd == 0).sum())} dimensions are constant on the training keys; cannot z-score")
        return cls(mu=mu, sd=sd, factor=SpanFactor((K - mu) / sd, device))


def fit_zscore_procrustes(fa: ZscoreFactor, fb: ZscoreFactor, completion_seed: int | None = 0) -> ZscoreMap:
    """The primary map's recipe (span path, seeded completion) applied to z-scored keys."""
    inner = fit_procrustes_factored(fa.factor, fb.factor, completion_seed)
    return ZscoreMap(mu_A=fa.mu, sd_A=fa.sd, mu_B=fb.mu, sd_B=fb.sd, inner=inner)


def key_statistics(K_train: np.ndarray, top: tuple[int, ...] = (1, 8, 64), z_limit: float = 10.0) -> dict:
    """Per-layer key statistics (step 2c ii): mean L2 norm of the keys, share of variance in the top principal
    components, and the number of dimensions on which some training key has |z| > z_limit (z = per-dimension
    z-score with training mean and std; a constant dimension has no z-score and is counted separately)."""
    K = np.asarray(K_train, dtype=np.float64)
    mu, sd = K.mean(axis=0), K.std(axis=0)
    Z = K - mu
    S = np.linalg.svd(Z, compute_uv=False)
    var = S ** 2
    out = {"n": int(K.shape[0]), "mean_norm": float(np.linalg.norm(K, axis=1).mean()),
           "mean_centered_norm": float(np.linalg.norm(Z, axis=1).mean()), "n_constant_dims": int((sd == 0).sum())}
    for m in top:
        out[f"var_share_top{m}"] = float(var[:m].sum() / var.sum())
    ok = sd > 0
    zmax = np.abs(Z[:, ok] / sd[ok]).max(axis=0)
    out[f"n_dims_absz_gt_{z_limit:g}"] = int((zmax > z_limit).sum())
    out["max_abs_z"] = float(zmax.max())
    return out


# -------------------------------------------------------------------------------------------------
# 2e. Completion and reading-finished layers
# -------------------------------------------------------------------------------------------------


def first_layer_reaching(layers, values, frac: float = 0.90) -> int:
    """Completion layer: the first (lowest) layer whose value is at least frac · max over layers."""
    layers, values = np.asarray(layers), np.asarray(values, dtype=np.float64)
    order = np.argsort(layers)
    layers, values = layers[order], values[order]
    if values.max() <= 0:
        raise ValueError("maximum is not positive")
    return int(layers[np.flatnonzero(values >= frac * values.max())[0]])


def reading_finished_layer(layers, recall_blocked_from, normal_recall: float, frac: float = 0.90) -> int | None:
    """Reading-finished layer: the lowest ℓ for which blocking attention at every layer from ℓ upward keeps at
    least frac of normal recall. None if no ℓ on the grid does."""
    layers, r = np.asarray(layers), np.asarray(recall_blocked_from, dtype=np.float64)
    if normal_recall <= 0:
        raise ValueError("normal recall is not positive")
    hit = layers[r >= frac * normal_recall]
    return int(hit.min()) if hit.size else None


# -------------------------------------------------------------------------------------------------
# 2e. Attention knockout
# -------------------------------------------------------------------------------------------------


def register_attention_knockout(model, from_layer: int, key_positions, first_query):
    """Block attention to chosen positions at every decoder block from `from_layer` upward. Eager attention only.

    key_positions: bool tensor [B, T] over the padded prefill sequence; True = a position that must not be read.
    first_query: long tensor [B]; queries at positions >= first_query[b] (this includes every generated token) are
    blocked from reading the key positions. Queries before first_query are untouched, so the blocked positions
    still read each other and themselves.

    Implementation: a forward pre-hook on each block's self_attn adds the dtype's most negative value to the
    additive 4-D attention mask [B, 1, Q, K] (copied first: the same mask tensor is shared by all layers). During
    the prefill Q = K = T; during cached decoding Q = 1 and the query position is K − 1 >= first_query.
    Returns the hook handles; the caller removes them.
    """
    import torch

    from pkt.models import get_decoder_blocks

    if getattr(model.config, "_attn_implementation", None) != "eager":
        raise ValueError("attention knockout needs attn_implementation='eager' (an additive 4-D mask)")
    blocks = get_decoder_blocks(model)
    if not 0 <= from_layer <= len(blocks):
        raise ValueError(f"from_layer {from_layer} outside 0..{len(blocks)}")
    key_positions = key_positions.bool()
    B, T = key_positions.shape

    def hook(module, args, kwargs):
        mask = kwargs.get("attention_mask")
        if mask is None or mask.dim() != 4:
            raise RuntimeError("expected an additive 4-D attention mask in self_attn kwargs (eager attention)")
        if mask.dtype == torch.bool:
            raise RuntimeError("expected an additive (float) attention mask, got a boolean one")
        if mask.shape[0] != B or mask.shape[-1] < T:
            raise RuntimeError(f"mask shape {tuple(mask.shape)} does not match batch {B} x prefill length {T}")
        Q, K = mask.shape[-2], mask.shape[-1]
        q_pos = torch.arange(K - Q, K, device=mask.device)  # absolute positions of the queries in this call
        q_blocked = q_pos[None, :] >= first_query.to(mask.device)[:, None]  # [B, Q]
        k_blocked = torch.zeros(B, K, dtype=torch.bool, device=mask.device)
        k_blocked[:, :T] = key_positions.to(mask.device)
        block = q_blocked[:, None, :, None] & k_blocked[:, None, None, :]  # [B, 1, Q, K]
        new = mask.expand(B, mask.shape[1], Q, K).clone()
        new.masked_fill_(block.expand_as(new), torch.finfo(new.dtype).min)
        kwargs["attention_mask"] = new
        return args, kwargs

    return [blocks[l].self_attn.register_forward_pre_hook(hook, with_kwargs=True) for l in range(from_layer, len(blocks))]


def knockout_generate(model, tokenizer, prompts, spans, from_layer: int | None, which: str, max_new_tokens: int,
                      batch_size: int) -> list[str]:
    """Greedy decoding with attention to the subject blocked from `from_layer` upward (None = no blocking).

    which = "last": block every later position from reading the last subject token.
    which = "all": block every position after the last subject token from reading any subject token.
    """
    import torch

    from pkt.positions import encode_batch

    if which not in ("last", "all"):
        raise ValueError(f"unknown knockout target {which!r}")
    device = next(model.parameters()).device
    out: list[str] = []
    for start in range(0, len(prompts), batch_size):
        bp, bs = list(prompts[start:start + batch_size]), list(spans[start:start + batch_size])
        enc = encode_batch(tokenizer, bp, bs)
        handles = []
        if from_layer is not None:
            T = enc.input_ids.shape[1]
            keypos = torch.zeros(len(bp), T, dtype=torch.bool)
            if which == "last":
                keypos[torch.arange(len(bp)), enc.positions] = True
            else:
                offs = tokenizer(bp, return_offsets_mapping=True, padding=True, return_tensors="pt")["offset_mapping"]
                for i, (s, e) in enumerate(bs):
                    o = offs[i]
                    keypos[i] = (o[:, 1] > o[:, 0]) & (o[:, 0] < e) & (o[:, 1] > s)
                    if not keypos[i, enc.positions[i]] or keypos[i, enc.positions[i] + 1:].any():
                        raise RuntimeError("subject token mask disagrees with the last-subject-token position")
            handles = register_attention_knockout(model, from_layer, keypos, enc.positions + 1)
        try:
            with torch.no_grad():
                gen = model.generate(input_ids=enc.input_ids.to(device), attention_mask=enc.attention_mask.to(device),
                                     max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                                     pad_token_id=tokenizer.pad_token_id, use_cache=True)
        finally:
            for h in handles:
                h.remove()
        out.extend(tokenizer.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False))
    return out
