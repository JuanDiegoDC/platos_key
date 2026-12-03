"""Similarity measures, key standardizations and spectra (P1, P4)."""
from __future__ import annotations

import numpy as np
import pytest

from pkt.metrics import (
    KeyStats,
    cumulative_explained_variance,
    linear_cka,
    mutual_knn,
    procrustes_distance,
    procrustes_similarity,
    spectral_mismatch,
    transform_keys,
)


def _orth(d, seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
    return q


def _X(n=120, d=30, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)) * np.linspace(5, 0.5, d) + 2.0


# ---- CKA ------------------------------------------------------------------------------------------

def test_cka_self_is_one():
    X = _X()
    assert linear_cka(X, X) == pytest.approx(1.0, abs=1e-12)


def test_cka_invariant_to_rotation_and_isotropic_scale_and_shift():
    X = _X()
    assert linear_cka(X, 3.0 * X @ _orth(30, 1) + 7.0) == pytest.approx(1.0, abs=1e-12)


def test_cka_across_widths_and_symmetric():
    X = _X(d=30)
    Y = np.concatenate([X @ _orth(30, 2), np.zeros((X.shape[0], 10))], axis=1)  # wider, same geometry
    assert linear_cka(X, Y) == pytest.approx(1.0, abs=1e-12)
    Z = _X(d=20, seed=5)
    assert linear_cka(X, Z) == pytest.approx(linear_cka(Z, X), abs=1e-12)


def test_cka_matches_feature_space_formula():
    X, Y = _X(seed=1), _X(d=25, seed=2)
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    ref = np.linalg.norm(Yc.T @ Xc) ** 2 / (np.linalg.norm(Xc.T @ Xc) * np.linalg.norm(Yc.T @ Yc))
    assert linear_cka(X, Y) == pytest.approx(ref, rel=1e-10)


def test_cka_independent_is_small():
    X, Y = _X(n=2000, seed=3), _X(n=2000, seed=4)
    assert linear_cka(X, Y) < 0.05


# ---- mutual kNN ------------------------------------------------------------------------------------

def test_mutual_knn_self_and_rotation_is_one():
    X = _X()
    assert mutual_knn(X, X, k=10) == pytest.approx(1.0)
    assert mutual_knn(X, X @ _orth(30, 3) * 4.0, k=10) == pytest.approx(1.0)  # cosine: rotation and scale


def test_mutual_knn_excludes_self_and_counts_overlap():
    # 4 points on a line in 2D: neighbours by cosine are well defined
    X = np.array([[1.0, 0.0], [1.0, 0.1], [1.0, 0.3], [0.0, 1.0]])
    Y = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.1], [1.0, 0.3]])
    # k=1: X neighbours 0->1, 1->0, 2->1, 3->2 ; Y neighbours 0->2, 1->3, 2->0, 3->2
    # overlaps: 0: {1} vs {2} 0; 1: {0} vs {3} 0; 2: {1} vs {0} 0; 3: {2} vs {2} 1  -> 1/4
    assert mutual_knn(X, Y, k=1) == pytest.approx(0.25)


def test_mutual_knn_random_is_near_chance():
    rng = np.random.default_rng(0)
    X, Y = rng.standard_normal((500, 20)), rng.standard_normal((500, 20))
    assert mutual_knn(X, Y, k=10) < 0.05  # chance = k / (n - 1) = 0.02


def test_mutual_knn_rejects_too_few_points():
    with pytest.raises(ValueError):
        mutual_knn(np.ones((5, 3)), np.ones((5, 3)), k=10)


# ---- Procrustes distance (Williams et al. 2021, angular) --------------------------------------------

def test_procrustes_distance_invariant_to_rotation():
    X = _X()
    Q = _orth(30, 4)
    assert procrustes_distance(X, X @ Q) == pytest.approx(0.0, abs=1e-6)
    Y = _X(seed=9)
    assert procrustes_distance(X @ Q, Y) == pytest.approx(procrustes_distance(X, Y), abs=1e-10)
    assert procrustes_similarity(X, 2 * X @ Q + 1) == pytest.approx(1.0, abs=1e-10)


def test_procrustes_distance_matches_direct_formula():
    X, Y = _X(n=50, d=12, seed=1), _X(n=50, d=8, seed=2)
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    Xc, Yc = Xc / np.linalg.norm(Xc), Yc / np.linalg.norm(Yc)
    nuc = np.linalg.svd(Xc.T @ Yc, compute_uv=False).sum()
    assert procrustes_similarity(X, Y) == pytest.approx(nuc, rel=1e-10)
    assert procrustes_distance(X, Y) == pytest.approx(np.arccos(nuc), rel=1e-8)


# ---- key versions: raw, z-scored (train statistics), top-m PCs removed ---------------------------------

def test_key_stats_from_train_only_and_zscore():
    rng = np.random.default_rng(0)
    train = rng.standard_normal((200, 6)) * [1, 2, 3, 4, 5, 100] + 10
    other = rng.standard_normal((50, 6))
    st = KeyStats.fit(train)
    z = transform_keys(train, st, "zscore")
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(z.std(0, ddof=0), 1, atol=1e-12)
    np.testing.assert_allclose(transform_keys(other, st, "zscore"), (other - st.mean) / st.std)


def test_zscore_refuses_constant_dimension():
    train = np.ones((10, 3))
    train[:, 0] = np.arange(10)
    with pytest.raises(ValueError):
        transform_keys(train, KeyStats.fit(train), "zscore")


def test_raw_is_identity_and_unknown_version_fails():
    X = _X()
    st = KeyStats.fit(X)
    np.testing.assert_array_equal(transform_keys(X, st, "raw"), X)
    with pytest.raises(ValueError):
        transform_keys(X, st, "whiten")


def test_pc_removal_projects_out_top_m_train_components_after_centering():
    X = _X(n=400, d=10)  # column scales 5 ... 0.5: PCs ~ coordinate axes in order
    st = KeyStats.fit(X)
    for m in (1, 2, 4):
        Y = transform_keys(X, st, f"pcrm{m}")
        # centred, and no variance left along the top-m train PCs
        assert np.abs(Y @ st.pcs[:m].T).max() < 1e-9
        np.testing.assert_allclose(Y + (X - st.mean) @ st.pcs[:m].T @ st.pcs[:m], X - st.mean, atol=1e-9)
    np.testing.assert_allclose(transform_keys(X, st, "centered"), X - st.mean)


def test_key_stats_eigenvalues_are_covariance_spectrum():
    X = _X(n=300, d=8)
    st = KeyStats.fit(X)
    ev = np.sort(np.linalg.eigvalsh(np.cov(X.T)))[::-1]
    np.testing.assert_allclose(st.eigenvalues, ev, rtol=1e-10)
    assert st.pcs.shape == (8, 8)


def test_key_stats_wide_keys_keep_n_minus_1_components():
    X = np.random.default_rng(0).standard_normal((20, 50))
    st = KeyStats.fit(X)
    assert st.eigenvalues.shape == (19,) and st.pcs.shape == (19, 50)


# ---- spectra (P4) --------------------------------------------------------------------------------

def test_cumulative_explained_variance():
    c = cumulative_explained_variance(np.array([3.0, 1.0, 0.0]))
    np.testing.assert_allclose(c, [0.75, 1.0, 1.0])


def test_spectral_mismatch_zero_for_same_shape_and_known_value():
    a = np.array([4.0, 2.0, 1.0, 1.0])
    assert spectral_mismatch(a, 10 * a, n_components=4) == 0.0
    b = np.array([1.0, 1.0, 1.0, 1.0])
    # cumulative a: .5 .75 .875 1 ; b: .25 .5 .75 1 -> |diff| .25 .25 .125 0 -> mean over 3 comps = 0.625/3
    assert spectral_mismatch(a, b, n_components=3) == pytest.approx((0.25 + 0.25 + 0.125) / 3)


def test_spectral_mismatch_needs_enough_components():
    with pytest.raises(ValueError):
        spectral_mismatch(np.ones(3), np.ones(5), n_components=4)


# ---- per-layer precomputation (grid sweeps) must give the same numbers ---------------------------------
from pkt.metrics import LayerSimilarityFactors, similarity_from_factors  # noqa: E402


def test_factors_reproduce_direct_measures():
    X, Y = _X(n=80, d=30, seed=1), _X(n=80, d=20, seed=2)
    Y[:, :5] += X[:, :5]  # some shared structure
    fx, fy = LayerSimilarityFactors.build(X, k=10), LayerSimilarityFactors.build(Y, k=10)
    got = similarity_from_factors(fx, fy)
    assert got["mknn"] == pytest.approx(mutual_knn(X, Y, k=10), abs=1e-12)
    assert got["cka"] == pytest.approx(linear_cka(X, Y), rel=1e-10)
    assert got["procrustes"] == pytest.approx(procrustes_similarity(X, Y), rel=1e-10)


def test_factors_require_same_facts():
    with pytest.raises(ValueError):
        similarity_from_factors(LayerSimilarityFactors.build(_X(n=40), 10), LayerSimilarityFactors.build(_X(n=41), 10))
