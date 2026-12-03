"""Similarity between two models' keys on the same facts (P1), key standardizations, and spectra (P4).

All computations in float64. Inputs are [n_facts, d] arrays, rows aligned across models (same facts, same order).

Key versions (`transform_keys`), all using statistics of the *training* keys of that model and layer (`KeyStats`):
  raw       the key as stored;
  zscore    (x − μ_train) / σ_train per dimension (Registration 2's primary standardization);
  centered  x − μ_train (reference point for the PC-removed versions);
  pcrm<m>   centered, then the top-m training principal components projected out (m ∈ {1, 2, 4, 8}; secondary).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# -------------------------------------------------------------------------------------------------
# Training statistics and key versions
# -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class KeyStats:
    """Mean, per-dimension std (ddof=0), principal components and covariance eigenvalues of training keys."""

    mean: np.ndarray  # (d,)
    std: np.ndarray  # (d,)
    pcs: np.ndarray  # (r, d), rows orthonormal, by decreasing variance; r = min(n − 1, d)
    eigenvalues: np.ndarray  # (r,), covariance eigenvalues (ddof=1), decreasing

    @classmethod
    def fit(cls, K_train: np.ndarray) -> "KeyStats":
        K = np.asarray(K_train, dtype=np.float64)
        if K.ndim != 2 or K.shape[0] < 2:
            raise ValueError(f"need [n >= 2, d] training keys, got {K.shape}")
        mu = K.mean(axis=0)
        Z = K - mu
        _, S, Vt = np.linalg.svd(Z, full_matrices=False)
        r = min(K.shape[0] - 1, K.shape[1])  # centering removes one dimension
        return cls(mean=mu, std=K.std(axis=0), pcs=Vt[:r], eigenvalues=(S[:r] ** 2) / (K.shape[0] - 1))


def transform_keys(K: np.ndarray, stats: KeyStats, version: str) -> np.ndarray:
    """One of the key versions listed in the module docstring."""
    K = np.asarray(K, dtype=np.float64)
    if version == "raw":
        return K
    if version == "zscore":
        if (stats.std == 0).any():
            raise ValueError(f"{int((stats.std == 0).sum())} dimensions are constant on the training keys; cannot z-score")
        return (K - stats.mean) / stats.std
    if version == "centered":
        return K - stats.mean
    if version.startswith("pcrm"):
        m = int(version[4:])
        if not 1 <= m <= stats.pcs.shape[0]:
            raise ValueError(f"cannot remove {m} components (have {stats.pcs.shape[0]})")
        Z = K - stats.mean
        P = stats.pcs[:m]
        return Z - (Z @ P.T) @ P
    raise ValueError(f"unknown key version {version!r}")


# -------------------------------------------------------------------------------------------------
# Similarity measures
# -------------------------------------------------------------------------------------------------


def _check_pair(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError(f"need [n, d_X] and [n, d_Y] with the same n, got {X.shape} and {Y.shape}")
    return X, Y


def _centered_gram(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0)
    return Xc @ Xc.T


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA (Kornblith et al. 2019): <K_c, L_c>_F / (‖K_c‖_F ‖L_c‖_F) with centered Gram matrices.

    Equal to ‖Y_cᵀ X_c‖_F² / (‖X_cᵀ X_c‖_F ‖Y_cᵀ Y_c‖_F); computed in the n x n Gram form (n << d here).
    """
    X, Y = _check_pair(X, Y)
    K, L = _centered_gram(X), _centered_gram(Y)
    return float((K * L).sum() / (np.linalg.norm(K) * np.linalg.norm(L)))


def _cosine_knn(X: np.ndarray, k: int) -> np.ndarray:
    """Indices [n, k] of each row's k nearest neighbours by cosine similarity, excluding itself.

    Ties are broken by index (stable sort), so the result is deterministic."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("zero vector: cosine similarity undefined")
    U = X / norms
    S = U @ U.T
    np.fill_diagonal(S, -np.inf)
    return np.argsort(-S, axis=1, kind="stable")[:, :k]


def mutual_knn(X: np.ndarray, Y: np.ndarray, k: int = 10) -> float:
    """Mutual kNN alignment (Huh et al. 2024): mean over facts of |N_k^X(i) ∩ N_k^Y(i)| / k, cosine neighbours,
    excluding the fact itself. 1 for identical neighbourhoods; chance ≈ k / (n − 1)."""
    X, Y = _check_pair(X, Y)
    if X.shape[0] <= k:
        raise ValueError(f"need more than k={k} facts, got {X.shape[0]}")
    NX, NY = _cosine_knn(X, k), _cosine_knn(Y, k)
    n = X.shape[0]
    overlap = np.zeros(n)
    for i in range(n):
        overlap[i] = np.intersect1d(NX[i], NY[i], assume_unique=True).size
    return float(overlap.mean() / k)


def procrustes_similarity(X: np.ndarray, Y: np.ndarray) -> float:
    """max over orthogonal Q of <X̃ Q, Ỹ>, with X̃, Ỹ centered and scaled to unit Frobenius norm: the nuclear norm of
    X̃ᵀ Ỹ, in [0, 1]. Computed through the thin SVD of X̃ (n x n work instead of d_X x d_Y)."""
    X, Y = _check_pair(X, Y)
    Xc, Yc = X - X.mean(axis=0), Y - Y.mean(axis=0)
    Xc, Yc = Xc / np.linalg.norm(Xc), Yc / np.linalg.norm(Yc)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    # X̃ᵀ Ỹ = V S Uᵀ Ỹ, so its singular values are those of S Uᵀ Ỹ
    return float(np.linalg.svd((U * S).T @ Yc, compute_uv=False).sum())


def procrustes_distance(X: np.ndarray, Y: np.ndarray) -> float:
    """Normalized (angular) orthogonal Procrustes distance (Williams et al. 2021): arccos of procrustes_similarity."""
    return float(np.arccos(np.clip(procrustes_similarity(X, Y), -1.0, 1.0)))


# -------------------------------------------------------------------------------------------------
# Spectra (P4)
# -------------------------------------------------------------------------------------------------


def cumulative_explained_variance(eigenvalues: np.ndarray) -> np.ndarray:
    """Cumulative share of total variance, components sorted by decreasing eigenvalue."""
    ev = np.sort(np.asarray(eigenvalues, dtype=np.float64))[::-1]
    if (ev < -1e-12 * max(ev.max(), 1.0)).any() or ev.sum() <= 0:
        raise ValueError("eigenvalues must be non-negative with a positive sum")
    return np.cumsum(ev) / ev.sum()


def spectral_mismatch(ev_A: np.ndarray, ev_B: np.ndarray, n_components: int) -> float:
    """Mean |c_A(j) − c_B(j)| over j = 1 … n_components, c = cumulative explained-variance curve (P4).

    Registration: n_components = min(d_A, d_B, n_train − 1). Each curve is normalized by its model's total
    variance (the sum of all its eigenvalues), so it reaches 1 at its own last component."""
    if n_components < 1 or n_components > min(len(ev_A), len(ev_B)):
        raise ValueError(f"n_components={n_components} outside 1..min({len(ev_A)}, {len(ev_B)})")
    cA, cB = cumulative_explained_variance(ev_A), cumulative_explained_variance(ev_B)
    return float(np.abs(cA[:n_components] - cB[:n_components]).mean())


# -------------------------------------------------------------------------------------------------
# Per-layer precomputation for grid sweeps: each measure only needs n x n objects per (model, layer, version)
# -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerSimilarityFactors:
    """Everything the three similarity measures need from one model's keys at one layer (one key version).

    knn: [n, k] cosine neighbours (mutual kNN); gram: centered Gram matrix and its norm (CKA); US: U·S of the
    thin SVD of the centered, unit-Frobenius keys (Procrustes: X̃ᵀỸ has the singular values of (U_X S_X)ᵀ (U_Y S_Y)).
    """

    knn: np.ndarray
    gram: np.ndarray
    gram_norm: float
    US: np.ndarray

    @classmethod
    def build(cls, X: np.ndarray, k: int = 10) -> "LayerSimilarityFactors":
        X = np.asarray(X, dtype=np.float64)
        if X.shape[0] <= k:
            raise ValueError(f"need more than k={k} facts, got {X.shape[0]}")
        G = _centered_gram(X)
        Xc = X - X.mean(axis=0)
        Xc = Xc / np.linalg.norm(Xc)
        U, S, _ = np.linalg.svd(Xc, full_matrices=False)
        return cls(knn=_cosine_knn(X, k), gram=G, gram_norm=float(np.linalg.norm(G)), US=U * S)


def similarity_from_factors(fx: LayerSimilarityFactors, fy: LayerSimilarityFactors) -> dict[str, float]:
    """mutual kNN, linear CKA and Procrustes similarity from precomputed factors (same facts, same order)."""
    if fx.knn.shape != fy.knn.shape:
        raise ValueError(f"factors hold different facts or k: {fx.knn.shape} vs {fy.knn.shape}")
    n, k = fx.knn.shape
    overlap = sum(np.intersect1d(fx.knn[i], fy.knn[i], assume_unique=True).size for i in range(n))
    return {
        "mknn": float(overlap / (n * k)),
        "cka": float((fx.gram * fy.gram).sum() / (fx.gram_norm * fy.gram_norm)),
        "procrustes": float(np.linalg.svd(fx.US.T @ fy.US, compute_uv=False).sum()),
    }
