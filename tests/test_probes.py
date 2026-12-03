"""Answer probes (P2: RPA; P3: probe basis) and restricted swaps (P3)."""
from __future__ import annotations

import numpy as np
import pytest

from pkt.maps import restrict_to_subspace, subspace_variance_share
from pkt.probes import (
    candidate_sets,
    first_token_ids,
    fit_probe_select_alpha,
    fit_ridge_probe,
    probe_right_basis,
    probe_top1,
)


def _toy(n=400, d=40, n_vocab=12, seed=0, noise=0.05):
    """Keys that linearly encode one of n_vocab answer vectors; answers split over two 'relations'."""
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n_vocab, d))  # unembedding rows (d_u = d)
    A = rng.standard_normal((d, d)) / np.sqrt(d)  # key = A^-1-ish encoding of the answer vector
    ans = rng.integers(0, n_vocab, size=n)
    keys = U[ans] @ A.T + noise * rng.standard_normal((n, d)) + 3.0
    rel = np.where(ans < n_vocab // 2, "r1", "r2")
    return keys, ans, rel, U


def test_ridge_probe_dual_equals_primal():
    rng = np.random.default_rng(0)
    X, Y = rng.standard_normal((30, 50)), rng.standard_normal((30, 7))
    p = fit_ridge_probe(X, Y, alpha=0.1)
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    W_primal = np.linalg.solve(Xc.T @ Xc + p.lam * np.eye(50), Xc.T @ Yc).T
    np.testing.assert_allclose(p.W, W_primal, atol=1e-9)
    assert p.lam == pytest.approx(0.1 * np.trace(Xc @ Xc.T) / 30)
    np.testing.assert_allclose(p.predict(X), Y.mean(0) + Xc @ W_primal.T, atol=1e-9)


def test_probe_top1_picks_nearest_candidate_by_cosine():
    U = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    pred = np.array([[0.9, 0.2], [0.1, 0.5], [0.9, 0.2]])
    answers = np.array([0, 1, 1])
    cands = [np.array([0, 1, 2])] * 3
    np.testing.assert_array_equal(probe_top1(pred, answers, cands, U), [True, True, False])
    # restricted candidate set: only {1, 2} allowed for the last fact -> token 1 wins
    assert probe_top1(pred[2:], answers[2:], [np.array([1, 2])], U)[0]


def test_probe_top1_requires_answer_in_candidates():
    with pytest.raises(ValueError):
        probe_top1(np.ones((1, 2)), np.array([5]), [np.array([0, 1])], np.eye(6, 2))


def test_probe_learns_toy_answers_and_alpha_selected_on_validation():
    keys, ans, rel, U = _toy()
    cands = candidate_sets(rel, ans)
    tr, va = np.arange(300), np.arange(300, 400)
    probe, table = fit_probe_select_alpha(keys[tr], U[ans[tr]], keys[va], ans[va], [cands[r] for r in rel[va]], U,
                                          alphas=(1e-4, 1e-2, 1.0, 100.0))
    assert set(table["alpha"]) == {1e-4, 1e-2, 1.0, 100.0}
    best = table.loc[table["val_acc"].idxmax()]
    assert probe.alpha == best["alpha"]  # ties -> smallest alpha first in the table order
    assert best["val_acc"] > 0.95
    # candidate sets: per relation, the answers occurring in it
    assert set(cands["r1"]) == set(np.unique(ans[rel == "r1"]))


def test_probe_right_basis_orthonormal_in_row_space():
    rng = np.random.default_rng(1)
    X, Y = rng.standard_normal((25, 60)), rng.standard_normal((25, 60))
    p = fit_ridge_probe(X, Y, alpha=0.01)
    B = probe_right_basis(p, k=10)
    assert B.shape == (10, 60)
    np.testing.assert_allclose(B @ B.T, np.eye(10), atol=1e-10)
    # equals the top-10 right singular vectors of W (up to sign)
    _, _, Vt = np.linalg.svd(p.W)
    np.testing.assert_allclose(np.abs(B @ Vt[:10].T), np.eye(10), atol=1e-6)


def test_probe_right_basis_refuses_k_above_rank():
    rng = np.random.default_rng(2)
    p = fit_ridge_probe(rng.standard_normal((8, 30)), rng.standard_normal((8, 30)), alpha=0.1)
    with pytest.raises(ValueError):
        probe_right_basis(p, k=8)  # rank <= n - 1 = 7 after centering


def test_first_token_ids_use_leading_space(tiny_model_and_tokenizer):
    _, tok = tiny_model_and_tokenizer
    ids = first_token_ids(tok, ["Paris", "Paris", "London"])
    assert ids[0] == ids[1]
    assert ids[0] == tok(" Paris", add_special_tokens=False)["input_ids"][0]


# ---- restricted swaps (P3) -----------------------------------------------------------------------

def test_restrict_keeps_subspace_and_sets_rest_to_mean():
    rng = np.random.default_rng(0)
    d = 12
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    B = Q[:, :4].T  # 4 orthonormal rows
    mu = rng.standard_normal(d)
    V = rng.standard_normal((5, d))
    R = restrict_to_subspace(V, mu, B)
    np.testing.assert_allclose((R - mu) @ Q[:, 4:], 0, atol=1e-12)  # other components at the mean
    np.testing.assert_allclose((R - mu) @ B.T, (V - mu) @ B.T, atol=1e-12)  # kept components unchanged
    np.testing.assert_allclose(restrict_to_subspace(V, mu, Q.T), V, atol=1e-12)  # full basis = identity


def test_restrict_rejects_non_orthonormal_basis():
    with pytest.raises(ValueError):
        restrict_to_subspace(np.ones((2, 3)), np.zeros(3), np.array([[1.0, 1.0, 0.0]]))


def test_subspace_variance_share():
    rng = np.random.default_rng(0)
    K = rng.standard_normal((5000, 3)) * [3.0, 1.0, 0.0] + 5
    assert subspace_variance_share(K, np.array([[1.0, 0, 0]])) == pytest.approx(0.9, abs=0.01)
    assert subspace_variance_share(K, np.eye(3)) == pytest.approx(1.0)


def test_probe_rank_bounded_by_distinct_targets():
    """Ridge weights to unembedding targets have rank <= (distinct targets − 1): P3's probe basis cannot exceed it."""
    from pkt.probes import probe_rank

    rng = np.random.default_rng(3)
    U = rng.standard_normal((5, 40))
    ans = rng.integers(0, 5, size=60)
    p = fit_ridge_probe(rng.standard_normal((60, 40)), U[ans], alpha=0.01)
    assert probe_rank(p) == len(np.unique(ans)) - 1
    probe_right_basis(p, k=probe_rank(p))
    with pytest.raises(ValueError):
        probe_right_basis(p, k=probe_rank(p) + 1)
