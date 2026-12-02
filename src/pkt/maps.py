"""Linear maps from donor keys to recipient keys, all fitted in float64.

Every map has the form  ẑ_B = μ_B + s · W (z_A − μ_A)  with W of shape (d_B, d_A):
  - Procrustes: W = R = U Vᵀ from the SVD of Z_Bᵀ Z_A, s = ‖Z_B‖_F / ‖Z_A‖_F  (the method of the post);
  - rescaled ridge: W from ridge regression on centered keys, s chosen so that the centered predictions on the
    training facts have the same Frobenius norm as Z_B (undoing ridge shrinkage; s = 1 if rescale=False);
  - random semi-orthogonal control: W random with orthonormal rows/columns, μ and s from the fitted Procrustes;
  - shuffled control: Procrustes fitted on permuted correspondences;
  - constant: W = 0, so every input maps to μ_B.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import sys

import numpy as np
import scipy.linalg


@dataclass(frozen=True)
class LinearMap:
    mu_A: np.ndarray  # (d_A,)
    mu_B: np.ndarray  # (d_B,)
    W: np.ndarray  # (d_B, d_A)
    s: float

    def apply(self, z_A: np.ndarray) -> np.ndarray:
        """Map one key (d_A,) or a batch (n, d_A) to recipient space."""
        z = np.asarray(z_A, dtype=np.float64)
        return self.mu_B + self.s * (z - self.mu_A) @ self.W.T


def _centered(K_A, K_B):
    K_A = np.asarray(K_A, dtype=np.float64)
    K_B = np.asarray(K_B, dtype=np.float64)
    if K_A.ndim != 2 or K_B.ndim != 2 or K_A.shape[0] != K_B.shape[0]:
        raise ValueError(f"need matching row counts, got {K_A.shape} and {K_B.shape}")
    if K_A.shape[0] < 2:
        raise ValueError("need at least two facts to fit a map")
    mu_A, mu_B = K_A.mean(axis=0), K_B.mean(axis=0)
    return K_A - mu_A, K_B - mu_B, mu_A, mu_B


def _svd(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin SVD of M. numpy uses LAPACK gesdd (divide and conquer), which can fail to converge on rank-deficient
    matrices with many zero singular values. When it does, the same SVD is computed with LAPACK gesvd (QR iteration)
    and a notice is printed to stderr so the run log records it. Both are the SVD of M; on the singular directions
    with non-zero singular values U Vᵀ is the same, and on the null space the choice was already arbitrary.
    """
    try:
        return np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError as e:
        print(f"NOTICE: numpy SVD (gesdd) failed on a {M.shape} matrix ({e}); recomputing with LAPACK gesvd",
              file=sys.stderr, flush=True)
        return scipy.linalg.svd(M, full_matrices=False, lapack_driver="gesvd")


def fit_procrustes(K_A: np.ndarray, K_B: np.ndarray) -> LinearMap:
    """Orthogonal Procrustes rotation plus one global scale. R is semi-orthogonal when d_A != d_B.

    Note: when n_train < min(d_A, d_B), Z_Bᵀ Z_A is rank-deficient and the rotation is not unique on the
    orthogonal complement of the training span; the SVD returns one deterministic (platform-dependent) choice.
    """
    Z_A, Z_B, mu_A, mu_B = _centered(K_A, K_B)
    U, _, Vt = _svd(Z_B.T @ Z_A)
    R = U @ Vt
    s = float(np.linalg.norm(Z_B) / np.linalg.norm(Z_A))
    return LinearMap(mu_A=mu_A, mu_B=mu_B, W=R, s=s)


def fit_procrustes_span_restricted(K_A: np.ndarray, K_B: np.ndarray) -> tuple[LinearMap, dict]:
    """Exploratory variant (DEVIATIONS.md, 2026-11-30): keep only singular directions of Z_Bᵀ Z_A above numpy's
    default rank tolerance, tol = σ_max · max(d_A, d_B) · ε(float64). R_r = U_r V_rᵀ, so components of a key
    outside the training span map to μ_B. The scale s is the same as in the full map. Returns (map, info) with
    info = {rank, tolerance, n_train, n_singular_values}.
    """
    Z_A, Z_B, mu_A, mu_B = _centered(K_A, K_B)
    M = Z_B.T @ Z_A
    U, S, Vt = _svd(M)
    tol = float(S.max() * max(M.shape) * np.finfo(np.float64).eps)  # numpy.linalg.matrix_rank default
    r = int((S > tol).sum())
    R_r = U[:, :r] @ Vt[:r]
    s = float(np.linalg.norm(Z_B) / np.linalg.norm(Z_A))
    info = {"rank": r, "tolerance": tol, "n_train": int(Z_A.shape[0]), "n_singular_values": int(S.size)}
    return LinearMap(mu_A=mu_A, mu_B=mu_B, W=R_r, s=s), info


def save_map(path_prefix: str, m: LinearMap, meta: dict) -> None:
    """Write <prefix>.npz (mu_A, mu_B, W, s in float64) and <prefix>.json (metadata)."""
    np.savez(path_prefix + ".npz", mu_A=m.mu_A.astype(np.float64), mu_B=m.mu_B.astype(np.float64),
             W=m.W.astype(np.float64), s=np.float64(m.s))
    with open(path_prefix + ".json", "w", encoding="utf-8") as f:
        json.dump({**meta, "shape_W": list(m.W.shape), "s": float(m.s)}, f, indent=2)


def load_map(path_prefix: str) -> tuple[LinearMap, dict]:
    z = np.load(path_prefix + ".npz")
    with open(path_prefix + ".json", encoding="utf-8") as f:
        meta = json.load(f)
    return LinearMap(mu_A=z["mu_A"], mu_B=z["mu_B"], W=z["W"], s=float(z["s"])), meta


def fit_ridge(K_A: np.ndarray, K_B: np.ndarray, lam: float, rescale: bool = True) -> LinearMap:
    """Ridge regression Z_B ≈ Z_A Wᵀ, with optional rescaling of the predictions to the norm of Z_B."""
    Z_A, Z_B, mu_A, mu_B = _centered(K_A, K_B)
    d_A = Z_A.shape[1]
    W = np.linalg.solve(Z_A.T @ Z_A + lam * np.eye(d_A), Z_A.T @ Z_B).T  # (d_B, d_A)
    s = 1.0
    if rescale:
        pred_norm = np.linalg.norm(Z_A @ W.T)
        if pred_norm == 0:
            raise ValueError("ridge predictions are all zero; cannot rescale")
        s = float(np.linalg.norm(Z_B) / pred_norm)
    return LinearMap(mu_A=mu_A, mu_B=mu_B, W=W, s=s)


def random_semi_orthogonal(d_B: int, d_A: int, seed: int) -> np.ndarray:
    """(d_B, d_A) matrix with orthonormal rows if d_B <= d_A, orthonormal columns otherwise (Haar via QR)."""
    rng = np.random.default_rng(seed)
    n, m = max(d_A, d_B), min(d_A, d_B)
    Q, R_ = np.linalg.qr(rng.standard_normal((n, m)))
    Q = Q * np.sign(np.diag(R_))  # fix signs so the distribution is Haar
    return Q.T if d_B <= d_A else Q  # Q is (max, min); rows orthonormal after transpose when d_B is the min


def random_rotation_map(fitted: LinearMap, seed: int) -> LinearMap:
    """Control: same means and scale as the fitted Procrustes map, random semi-orthogonal W."""
    d_B, d_A = fitted.W.shape
    return LinearMap(mu_A=fitted.mu_A, mu_B=fitted.mu_B, W=random_semi_orthogonal(d_B, d_A, seed), s=fitted.s)


def fit_shuffled_procrustes(K_A: np.ndarray, K_B: np.ndarray, seed: int) -> LinearMap:
    """Control: Procrustes fitted after permuting the donor rows (destroying the fact correspondence)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(np.asarray(K_A).shape[0])
    return fit_procrustes(np.asarray(K_A)[perm], K_B)


def constant_map(K_B: np.ndarray, d_A: int) -> LinearMap:
    """Control: every input maps to the recipient's training mean μ_B."""
    K_B = np.asarray(K_B, dtype=np.float64)
    mu_B = K_B.mean(axis=0)
    return LinearMap(mu_A=np.zeros(d_A), mu_B=mu_B, W=np.zeros((K_B.shape[1], d_A)), s=0.0)
