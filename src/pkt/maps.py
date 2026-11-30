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

from dataclasses import dataclass

import numpy as np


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


def fit_procrustes(K_A: np.ndarray, K_B: np.ndarray) -> LinearMap:
    """Orthogonal Procrustes rotation plus one global scale. R is semi-orthogonal when d_A != d_B.

    Note: when n_train < min(d_A, d_B), Z_Bᵀ Z_A is rank-deficient and the rotation is not unique on the
    orthogonal complement of the training span; the SVD returns one deterministic (platform-dependent) choice.
    """
    Z_A, Z_B, mu_A, mu_B = _centered(K_A, K_B)
    U, _, Vt = np.linalg.svd(Z_B.T @ Z_A, full_matrices=False)
    R = U @ Vt
    s = float(np.linalg.norm(Z_B) / np.linalg.norm(Z_A))
    return LinearMap(mu_A=mu_A, mu_B=mu_B, W=R, s=s)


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
