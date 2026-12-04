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


PROCRUSTES_METHODS = ("span", "reference")


def _procrustes_svd_reference(Z_A: np.ndarray, Z_B: np.ndarray):
    """Milestone 1 path: thin SVD of the d_B x d_A matrix M = Z_Bᵀ Z_A. Returns (U, S, Vt), k = min(d_A, d_B)."""
    return _svd(Z_B.T @ Z_A)


class SpanFactor:
    """Centered keys of one model at one layer, with the complete QR factorization Zᵀ = Q T (torch float64).

    Built once per (model, layer) and reused for every grid cell that layer takes part in: the QR is the
    expensive part of the span path (O(d² n)); a cell then only needs an n x n SVD and one d_B x d_A product.
    Q (d x d) stays on `device`; T's top n x n block is kept on the CPU. When n >= d no QR is done (the
    rotation is then unique and the reference path is used).
    """

    def __init__(self, K: np.ndarray, device: str | None = None):
        import torch

        K = np.asarray(K, dtype=np.float64)
        if K.ndim != 2 or K.shape[0] < 2:
            raise ValueError(f"need a [n >= 2, d] key matrix, got shape {K.shape}")
        self.mu = K.mean(axis=0)
        self.Z = K - self.mu
        self.n, self.d = self.Z.shape
        self.norm = float(np.linalg.norm(self.Z))
        self.device = torch.device(device or "cpu")
        self.Q = None
        self.T = None
        if self.n < self.d:
            Q, T = torch.linalg.qr(torch.from_numpy(self.Z.T.copy()).to(self.device), mode="complete")
            self.Q = Q  # (d, d) float64 on device
            self.T = T[: self.n].cpu().numpy()  # (n, n) upper triangular


def _span_svd_factors(fa: SpanFactor, fb: SpanFactor, completion_seed: int | None = None):
    """SVD of M = Z_Bᵀ Z_A in the span of the training facts (Registration 2, Section 4).

    With Z_Aᵀ = Q_A T_A and Z_Bᵀ = Q_B T_B (complete QR), M = Q_B[:, :n] C Q_A[:, :n]ᵀ with C = T_B T_Aᵀ (n x n).
    The SVD C = u S vᵀ gives the singular vectors of M on the training span: U_n = Q_B[:, :n] u,
    V_n = Q_A[:, :n] v. The other k - n singular values of M are zero; their singular vectors are any orthonormal
    bases of the complements, and we take Q_B[:, n:k], Q_A[:, n:k] (numpy's choice there is equally arbitrary).
    Returns torch U (d_B, k), numpy S (k,), torch Vt (k, d_A), on the factors' device.

    completion_seed: the explicit completion of DEVIATIONS.md (2026-12-03, "Procrustes completion off the training
    span"). The part of the rotation off the training span becomes Q_B⊥ G Q_A⊥ᵀ, with Q_A⊥ = Q_A[:, n:],
    Q_B⊥ = Q_B[:, n:] and G = random_semi_orthogonal(d_B − n, d_A − n, seed): a Haar-random isometry between the
    two complements. Every such choice is an equally valid Procrustes solution. Milestone 2 uses seed 0 as the
    primary map and seeds 1–5 as the completion band. Q_A⊥ and Q_B⊥ come from the device's QR routine, so a seed
    reproduces the same map only on the same device and library versions (recorded in each run's meta.json).
    (For d_B <= d_A this equals the Block D diagnostic, which drew the same G; for d_B > d_A the diagnostic kept
    the recipient side fixed at Q_B[:, n:k] and only rotated the donor side.)
    """
    import torch

    n, k = fa.n, min(fa.d, fb.d)
    u, S_n, vt = _svd(fb.T @ fa.T.T)  # n x n, on the CPU (keeps the gesvd fallback)
    dev = fa.Q.device
    u_t, vt_t = torch.from_numpy(u).to(dev), torch.from_numpy(vt).to(dev)
    comp_B, comp_A = fb.Q[:, n:k], fa.Q[:, n:k]  # (d_B, k−n), (d_A, k−n)
    if completion_seed is not None:
        G = _completion_matrix(fb.d - n, fa.d - n, completion_seed, dev)  # (d_B−n, d_A−n)
        if fb.d <= fa.d:  # G has orthonormal rows: keep all of B's complement, choose the donor directions
            comp_B, comp_A = fb.Q[:, n:], fa.Q[:, n:] @ G.T
        else:  # G has orthonormal columns: keep all of A's complement, choose the recipient directions
            comp_B, comp_A = fb.Q[:, n:] @ G, fa.Q[:, n:]
    U = torch.cat([fb.Q[:, :n] @ u_t, comp_B], dim=1)
    Vt = torch.cat([vt_t @ fa.Q[:, :n].T, comp_A.T], dim=0)
    return U, np.concatenate([S_n, np.zeros(k - n)]), Vt


_COMPLETION_CACHE: dict[tuple, object] = {}


def _completion_matrix(rows: int, cols: int, seed: int, device):
    """G = random_semi_orthogonal(rows, cols, seed) as a torch float64 tensor on `device`. G depends only on the
    two complement dimensions and the seed, so it is the same for every grid cell of a pair; the last one is
    cached (drawing it costs a QR of a (d − n)-sized Gaussian matrix)."""
    import torch

    key = (rows, cols, seed, str(device))
    if key not in _COMPLETION_CACHE:
        _COMPLETION_CACHE.clear()
        _COMPLETION_CACHE[key] = torch.from_numpy(random_semi_orthogonal(rows, cols, seed=seed).copy()).to(device)
    return _COMPLETION_CACHE[key]


def _check_factors(fa: SpanFactor, fb: SpanFactor) -> None:
    if fa.n != fb.n:
        raise ValueError(f"donor and recipient factors hold different numbers of facts ({fa.n} vs {fb.n})")
    if fa.Q is not None and fb.Q is not None and fa.Q.device != fb.Q.device:
        raise ValueError(f"factors on different devices ({fa.Q.device} vs {fb.Q.device})")


def _use_span(fa: SpanFactor, fb: SpanFactor) -> bool:
    return fa.n < min(fa.d, fb.d)


def fit_procrustes_factored(fa: SpanFactor, fb: SpanFactor, completion_seed: int | None = None) -> LinearMap:
    """Procrustes rotation plus global scale from per-layer factors; the same map as fit_procrustes(method="span").

    fa and fb must be built from the same training facts in the same row order (checked by count only).
    completion_seed: seeded completion off the training span (see _span_svd_factors); None keeps the QR basis as
    the completion (Block D rehearsal). When n >= min(d_A, d_B) the rotation is unique, there is nothing to
    complete and the seed is unused (DEVIATIONS.md 2026-12-03).
    """
    _check_factors(fa, fb)
    s = fb.norm / fa.norm
    if not _use_span(fa, fb):
        U, _, Vt = _procrustes_svd_reference(fa.Z, fb.Z)
        return LinearMap(mu_A=fa.mu, mu_B=fb.mu, W=U @ Vt, s=float(s))
    U, _, Vt = _span_svd_factors(fa, fb, completion_seed)
    R = (U @ Vt).cpu().numpy()
    return LinearMap(mu_A=fa.mu, mu_B=fb.mu, W=R, s=float(s))


def fit_procrustes_span_restricted_factored(fa: SpanFactor, fb: SpanFactor) -> tuple[LinearMap, dict]:
    """Span-restricted variant (DEVIATIONS.md 2026-11-30) from per-layer factors."""
    _check_factors(fa, fb)
    if not _use_span(fa, fb):
        U, S, Vt = _procrustes_svd_reference(fa.Z, fb.Z)
    else:
        U, S, Vt = _span_svd_factors(fa, fb)
    tol = float(S.max() * max(fa.d, fb.d) * np.finfo(np.float64).eps)  # numpy.linalg.matrix_rank default
    r = int((S > tol).sum())
    R_r = U[:, :r] @ Vt[:r]
    R_r = R_r if isinstance(R_r, np.ndarray) else R_r.cpu().numpy()
    info = {"rank": r, "tolerance": tol, "n_train": int(fa.n), "n_singular_values": int(S.size)}
    return LinearMap(mu_A=fa.mu, mu_B=fb.mu, W=R_r, s=float(fb.norm / fa.norm)), info


def fit_procrustes(K_A: np.ndarray, K_B: np.ndarray, method: str = "span", device: str | None = None,
                   completion_seed: int | None = None) -> LinearMap:
    """Orthogonal Procrustes rotation plus one global scale. R is semi-orthogonal when d_A != d_B.

    method="span" (default since Milestone 2) computes the SVD in the span of the training facts when
    n_train < min(d_A, d_B), in torch float64 on `device` (CPU by default); method="reference" is the
    Milestone 1 numpy path. They agree where the rotation is defined (tests/test_procrustes_fast.py). When
    n_train < min(d_A, d_B), Z_Bᵀ Z_A is rank-deficient and the rotation is not unique on the orthogonal
    complement of the training span; each path returns one deterministic isometry there. completion_seed
    (span path only) makes that isometry explicit and seeded; see _span_svd_factors.
    """
    if method not in PROCRUSTES_METHODS:
        raise ValueError(f"unknown Procrustes method {method!r}; expected one of {PROCRUSTES_METHODS}")
    if method == "span":
        _centered(K_A, K_B)  # shape checks
        return fit_procrustes_factored(SpanFactor(K_A, device), SpanFactor(K_B, device), completion_seed)
    if completion_seed is not None:
        raise ValueError("the reference (numpy) path has no explicit completion; completion_seed needs method='span'")
    Z_A, Z_B, mu_A, mu_B = _centered(K_A, K_B)
    U, _, Vt = _procrustes_svd_reference(Z_A, Z_B)
    s = float(np.linalg.norm(Z_B) / np.linalg.norm(Z_A))
    return LinearMap(mu_A=mu_A, mu_B=mu_B, W=U @ Vt, s=s)


def fit_procrustes_span_restricted(K_A: np.ndarray, K_B: np.ndarray, method: str = "span",
                                   device: str | None = None) -> tuple[LinearMap, dict]:
    """Exploratory variant (DEVIATIONS.md, 2026-11-30): keep only singular directions of Z_Bᵀ Z_A above numpy's
    default rank tolerance, tol = σ_max · max(d_A, d_B) · ε(float64). R_r = U_r V_rᵀ, so components of a key
    outside the training span map to μ_B. The scale s is the same as in the full map. Returns (map, info) with
    info = {rank, tolerance, n_train, n_singular_values}.
    """
    if method not in PROCRUSTES_METHODS:
        raise ValueError(f"unknown Procrustes method {method!r}; expected one of {PROCRUSTES_METHODS}")
    if method == "span":
        _centered(K_A, K_B)
        return fit_procrustes_span_restricted_factored(SpanFactor(K_A, device), SpanFactor(K_B, device))
    Z_A, Z_B, mu_A, mu_B = _centered(K_A, K_B)
    U, S, Vt = _procrustes_svd_reference(Z_A, Z_B)
    tol = float(S.max() * max(Z_A.shape[1], Z_B.shape[1]) * np.finfo(np.float64).eps)
    r = int((S > tol).sum())
    s = float(np.linalg.norm(Z_B) / np.linalg.norm(Z_A))
    info = {"rank": r, "tolerance": tol, "n_train": int(Z_A.shape[0]), "n_singular_values": int(S.size)}
    return LinearMap(mu_A=mu_A, mu_B=mu_B, W=U[:, :r] @ Vt[:r], s=s), info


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


def fit_shuffled_procrustes(K_A: np.ndarray, K_B: np.ndarray, seed: int, method: str = "span",
                            device: str | None = None, completion_seed: int | None = None) -> LinearMap:
    """Control: Procrustes fitted after permuting the donor rows (destroying the fact correspondence)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(np.asarray(K_A).shape[0])
    return fit_procrustes(np.asarray(K_A)[perm], K_B, method=method, device=device, completion_seed=completion_seed)


def constant_map(K_B: np.ndarray, d_A: int) -> LinearMap:
    """Control: every input maps to the recipient's training mean μ_B."""
    K_B = np.asarray(K_B, dtype=np.float64)
    mu_B = K_B.mean(axis=0)
    return LinearMap(mu_A=np.zeros(d_A), mu_B=mu_B, W=np.zeros((K_B.shape[1], d_A)), s=0.0)


# -------------------------------------------------------------------------------------------------
# Restricted swaps (P3)
# -------------------------------------------------------------------------------------------------


def restrict_to_subspace(values: np.ndarray, mu_B: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Keep only the components of (value − μ_B) in span(basis rows); all other components are set to the
    recipient's training mean μ_B: μ_B + (v − μ_B) Bᵀ B. `basis` must have orthonormal rows (k x d_B)."""
    B = np.asarray(basis, dtype=np.float64)
    if not np.allclose(B @ B.T, np.eye(B.shape[0]), atol=1e-8):
        raise ValueError("basis rows must be orthonormal")
    V = np.asarray(values, dtype=np.float64) - mu_B
    return mu_B + (V @ B.T) @ B


def subspace_variance_share(K_train: np.ndarray, basis: np.ndarray) -> float:
    """Share of the total variance of training keys (centered) captured by span(basis rows)."""
    Z = np.asarray(K_train, dtype=np.float64)
    Z = Z - Z.mean(axis=0)
    return float(np.linalg.norm(Z @ np.asarray(basis, dtype=np.float64).T) ** 2 / np.linalg.norm(Z) ** 2)
