"""Answer probes (Registration 1 and 2, P2 and P3).

One ridge probe per model and layer maps the key to that model's unembedding vector for the first token of the
answer (" " + object, no special tokens: the answer follows the prompt after a space). A prediction is scored as
top-1 among the relation's candidate answers: the candidate whose unembedding has the highest cosine similarity
with the predicted vector. Candidates are first-token ids, so two answers that share a first token are the same
candidate (scored correct for either). This works for answers never seen in training.

Ridge is fitted in its dual form (n x n, n = training facts << d), on centered keys and targets, with
λ = α · tr(X_c X_cᵀ) / n so that α is comparable across layers whose key norms differ by orders of magnitude.
α is chosen on validation facts (pooled over relations).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


@dataclass(frozen=True)
class RidgeProbe:
    mu_x: np.ndarray  # (d,)
    mu_y: np.ndarray  # (d_u,)
    W: np.ndarray  # (d_u, d)
    alpha: float
    lam: float
    Xc: np.ndarray  # (n, d) centered training keys: W's row space lies in their span (used by probe_right_basis)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.mu_y + (np.asarray(X, dtype=np.float64) - self.mu_x) @ self.W.T


def fit_ridge_probe(X: np.ndarray, Y: np.ndarray, alpha: float) -> RidgeProbe:
    """W = Y_cᵀ (X_c X_cᵀ + λ I)⁻¹ X_c, which equals the primal solution (X_cᵀ X_c + λ I)⁻¹ X_cᵀ Y_c, transposed."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0] or X.shape[0] < 2:
        raise ValueError(f"need [n >= 2, d] keys and [n, d_u] targets, got {X.shape} and {Y.shape}")
    mu_x, mu_y = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - mu_x, Y - mu_y
    K = Xc @ Xc.T
    lam = float(alpha * np.trace(K) / X.shape[0])
    A = np.linalg.solve(K + lam * np.eye(K.shape[0]), Xc)  # (n, d)
    return RidgeProbe(mu_x=mu_x, mu_y=mu_y, W=Yc.T @ A, alpha=float(alpha), lam=lam, Xc=Xc)


def probe_top1(pred: np.ndarray, answer_ids: np.ndarray, candidates: Sequence[np.ndarray], U: np.ndarray) -> np.ndarray:
    """Boolean per fact: the candidate (token id) nearest to the prediction by cosine is the answer's token.

    U is the unembedding matrix indexed by token id (or any array whose rows are indexed by these ids).
    Ties go to the first candidate in the given order."""
    pred = np.asarray(pred, dtype=np.float64)
    out = np.zeros(len(pred), dtype=bool)
    for i, (p, a, c) in enumerate(zip(pred, answer_ids, candidates)):
        c = np.asarray(c)
        if a not in c:
            raise ValueError(f"answer token {a} is not among the {len(c)} candidates of fact {i}")
        Uc = np.asarray(U[c], dtype=np.float64)
        sims = (Uc @ p) / (np.linalg.norm(Uc, axis=1) * np.linalg.norm(p))
        out[i] = c[int(np.argmax(sims))] == a
    return out


def candidate_sets(relations: Sequence[str], answer_ids: Sequence[int]) -> dict[str, np.ndarray]:
    """Per relation, the sorted distinct first-token ids of its answers."""
    df = pd.DataFrame({"relation": list(relations), "tok": list(answer_ids)})
    return {r: np.sort(g["tok"].unique()) for r, g in df.groupby("relation")}


def fit_probe_select_alpha(X_train, Y_train, X_val, val_answer_ids, val_candidates, U,
                           alphas: Sequence[float] = ALPHAS) -> tuple[RidgeProbe, pd.DataFrame]:
    """Fit one probe per α on training facts, score top-1 on validation facts, keep the best α (ties: smallest)."""
    rows, probes = [], {}
    for a in sorted(alphas):
        p = fit_ridge_probe(X_train, Y_train, a)
        acc = float(probe_top1(p.predict(X_val), np.asarray(val_answer_ids), val_candidates, U).mean())
        rows.append({"alpha": a, "lambda": p.lam, "val_acc": acc})
        probes[a] = p
    table = pd.DataFrame(rows)
    best = table.loc[table["val_acc"].idxmax(), "alpha"]  # idxmax returns the first (smallest α) on ties
    return probes[float(best)], table


def _row_space_svd(probe: RidgeProbe):
    Q, _ = np.linalg.qr(probe.Xc.T)
    _, S, Vt = np.linalg.svd(probe.W @ Q, full_matrices=False)
    tol = S.max() * max(probe.W.shape) * np.finfo(np.float64).eps
    return Q, S, Vt, int((S > tol).sum())


def probe_rank(probe: RidgeProbe) -> int:
    """Numerical rank of the probe weights. At most (distinct training targets − 1), since W = Y_cᵀ(...)."""
    return _row_space_svd(probe)[3]


def probe_right_basis(probe: RidgeProbe, k: int) -> np.ndarray:
    """Top-k right singular vectors of the probe weights W (d_u x d), as k orthonormal rows (P3's probe basis).

    W's row space lies in the span of the centered training keys (dual form), so its rank is at most n − 1; the
    SVD is computed in that span. Refuses k above the numerical rank (those directions would be arbitrary)."""
    W = probe.W
    # W = Y_cᵀ (K + λI)⁻¹ X_c, so its row space lies in the span of the centered training keys: with the thin QR
    # X_cᵀ = Q T (Q is d x n), W = (W Q) Qᵀ and the right singular vectors of W are Q times those of W Q (d_u x n).
    Q, _ = np.linalg.qr(probe.Xc.T)
    _, S, Vt = np.linalg.svd(W @ Q, full_matrices=False)
    tol = S.max() * max(W.shape) * np.finfo(np.float64).eps
    rank = int((S > tol).sum())
    if k > rank:
        raise ValueError(f"k={k} exceeds the probe's numerical rank {rank}")
    return (Q @ Vt[:k].T).T


def first_token_ids(tokenizer, objects: Sequence[str]) -> list[int]:
    """Id of the first token of " " + object (no special tokens), per object."""
    out = []
    for o in objects:
        ids = tokenizer(" " + o.strip(), add_special_tokens=False)["input_ids"]
        if not ids:
            raise ValueError(f"answer {o!r} tokenizes to nothing")
        out.append(int(ids[0]))
    return out
