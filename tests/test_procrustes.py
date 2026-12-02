"""Maps: orthogonal Procrustes + scale, rescaled ridge, random semi-orthogonal, shuffled correspondences."""
from __future__ import annotations

import numpy as np
import pytest

from pkt.maps import (
    LinearMap,
    constant_map,
    fit_procrustes,
    fit_ridge,
    fit_shuffled_procrustes,
    random_semi_orthogonal,
    random_rotation_map,
)


def _orthogonal(d: int, seed: int) -> np.ndarray:
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
    return q


def test_recovers_known_rotation_and_scale():
    rng = np.random.default_rng(0)
    n, d = 500, 32
    K_A = rng.standard_normal((n, d)) + 3.0
    Q = _orthogonal(d, 1)
    K_B = 2.5 * K_A @ Q.T + 1.0  # z_B = 2.5 Q z_A, plus a shift absorbed by the means
    m = fit_procrustes(K_A, K_B)
    assert np.abs(m.W - Q).max() < 1e-6
    assert abs(m.s - 2.5) < 1e-6
    assert np.abs(m.apply(K_A) - K_B).max() < 1e-6


def test_identical_inputs_give_identity_and_unit_scale():
    K = np.random.default_rng(0).standard_normal((200, 16))
    m = fit_procrustes(K, K)
    assert np.allclose(m.W, np.eye(16), atol=1e-8)
    assert abs(m.s - 1.0) < 1e-10


def test_semi_orthogonal_when_recipient_narrower():
    rng = np.random.default_rng(0)
    K_A = rng.standard_normal((300, 24))
    K_B = rng.standard_normal((300, 12))
    m = fit_procrustes(K_A, K_B)
    assert m.W.shape == (12, 24)
    assert np.allclose(m.W @ m.W.T, np.eye(12), atol=1e-8)


def test_semi_orthogonal_when_recipient_wider():
    rng = np.random.default_rng(0)
    K_A = rng.standard_normal((300, 12))
    K_B = rng.standard_normal((300, 24))
    m = fit_procrustes(K_A, K_B)
    assert m.W.shape == (24, 12)
    assert np.allclose(m.W.T @ m.W, np.eye(12), atol=1e-8)


def test_procrustes_is_float64_and_rejects_bad_shapes():
    K = np.random.default_rng(0).standard_normal((50, 8)).astype(np.float16)
    m = fit_procrustes(K, K)
    assert m.W.dtype == np.float64 and m.mu_A.dtype == np.float64
    with pytest.raises(ValueError):
        fit_procrustes(K[:10], K[:11])


def test_ridge_recovers_linear_map_with_small_lambda():
    rng = np.random.default_rng(0)
    K_A = rng.standard_normal((2000, 10))
    W_true = rng.standard_normal((6, 10))
    K_B = K_A @ W_true.T + 0.5
    m = fit_ridge(K_A, K_B, lam=1e-8, rescale=False)
    assert m.W.shape == (6, 10)
    assert np.abs(m.apply(K_A) - K_B).max() < 1e-5


def test_ridge_rescale_matches_recipient_centered_norm():
    rng = np.random.default_rng(1)
    K_A = rng.standard_normal((400, 20))
    K_B = K_A[:, :10] @ rng.standard_normal((10, 15)) + rng.standard_normal((400, 15))  # noisy target
    m_plain = fit_ridge(K_A, K_B, lam=10.0, rescale=False)
    m_scaled = fit_ridge(K_A, K_B, lam=10.0, rescale=True)
    Z_B = K_B - K_B.mean(0)
    pred_plain = m_plain.apply(K_A) - m_plain.mu_B
    pred_scaled = m_scaled.apply(K_A) - m_scaled.mu_B
    assert np.linalg.norm(pred_plain) < np.linalg.norm(Z_B)  # ridge shrinks
    assert abs(np.linalg.norm(pred_scaled) - np.linalg.norm(Z_B)) < 1e-8  # rescaling undoes the shrinkage
    assert m_scaled.s > 1.0


def test_random_semi_orthogonal_rows_orthonormal_and_seeded():
    R = random_semi_orthogonal(12, 24, seed=3)
    assert R.shape == (12, 24)
    assert np.allclose(R @ R.T, np.eye(12), atol=1e-10)
    assert np.allclose(R, random_semi_orthogonal(12, 24, seed=3))
    assert not np.allclose(R, random_semi_orthogonal(12, 24, seed=4))
    R2 = random_semi_orthogonal(24, 12, seed=0)
    assert np.allclose(R2.T @ R2, np.eye(12), atol=1e-10)


def test_random_rotation_control_keeps_means_and_scale_but_not_direction():
    rng = np.random.default_rng(0)
    K_A = rng.standard_normal((300, 16)) + 2
    Q = _orthogonal(16, 5)
    K_B = 1.7 * K_A @ Q.T - 1
    fitted = fit_procrustes(K_A, K_B)
    ctrl = random_rotation_map(fitted, seed=0)
    assert np.allclose(ctrl.mu_A, fitted.mu_A) and np.allclose(ctrl.mu_B, fitted.mu_B)
    assert abs(ctrl.s - fitted.s) < 1e-12
    assert np.allclose(ctrl.W @ ctrl.W.T, np.eye(16), atol=1e-10)
    assert np.abs(ctrl.apply(K_A) - K_B).max() > 1.0  # it does not fit


def test_shuffled_correspondences_differ_from_fitted_map():
    rng = np.random.default_rng(0)
    K_A = rng.standard_normal((300, 16))
    K_B = K_A @ _orthogonal(16, 2).T
    fitted = fit_procrustes(K_A, K_B)
    shuffled = fit_shuffled_procrustes(K_A, K_B, seed=0)
    assert np.allclose(shuffled.mu_A, fitted.mu_A) and np.allclose(shuffled.mu_B, fitted.mu_B)
    assert np.allclose(shuffled.W @ shuffled.W.T, np.eye(16), atol=1e-8)
    assert np.abs(shuffled.W - fitted.W).max() > 0.1
    assert np.allclose(shuffled.W, fit_shuffled_procrustes(K_A, K_B, seed=0).W)


def test_constant_map_returns_recipient_mean():
    K_B = np.random.default_rng(0).standard_normal((100, 8))
    m = constant_map(K_B, d_A=5)
    out = m.apply(np.ones((7, 5)))
    assert out.shape == (7, 8)
    assert np.allclose(out, K_B.mean(0))


def test_apply_single_vector_and_batch_agree():
    rng = np.random.default_rng(0)
    m = LinearMap(mu_A=rng.standard_normal(4), mu_B=rng.standard_normal(3), W=rng.standard_normal((3, 4)), s=1.3)
    X = rng.standard_normal((5, 4))
    batch = m.apply(X)
    for i in range(5):
        assert np.allclose(batch[i], m.apply(X[i]))


# ---------------------------------------------------------------------------------------------
# Span-restricted Procrustes (exploratory sensitivity analysis, see DEVIATIONS.md 2026-11-30)
# ---------------------------------------------------------------------------------------------
from pkt.maps import fit_procrustes_span_restricted, load_map, save_map  # noqa: E402


def test_span_restricted_equals_full_when_full_rank():
    rng = np.random.default_rng(0)
    K_A = rng.standard_normal((500, 16))
    K_B = 1.5 * K_A @ _orthogonal(16, 1).T + 0.3
    full = fit_procrustes(K_A, K_B)
    restricted, info = fit_procrustes_span_restricted(K_A, K_B)
    assert info["rank"] == 16 and info["n_train"] == 500
    assert info["tolerance"] > 0
    assert np.allclose(restricted.W, full.W, atol=1e-8)
    assert restricted.s == full.s


def test_span_restricted_drops_directions_outside_training_span():
    rng = np.random.default_rng(0)
    n, d = 10, 40  # rank-deficient: at most n-1 = 9 centered directions
    K_A = rng.standard_normal((n, d))
    Q = _orthogonal(d, 3)
    K_B = K_A @ Q.T
    full = fit_procrustes(K_A, K_B)
    restricted, info = fit_procrustes_span_restricted(K_A, K_B)
    assert info["rank"] == n - 1
    # W_r = U_r V_rᵀ has rank n-1 and W_r W_rᵀ is a projector, not the identity
    assert np.linalg.matrix_rank(restricted.W) == n - 1
    P = restricted.W @ restricted.W.T
    assert np.allclose(P @ P, P, atol=1e-8) and not np.allclose(P, np.eye(d))
    # a key orthogonal to the training span maps exactly to the recipient mean
    Z_A = K_A - K_A.mean(0)
    _, _, Vt = np.linalg.svd(Z_A, full_matrices=True)
    z_perp = Vt[-1] * 5.0  # in the null space of Z_A
    assert np.allclose(restricted.apply(K_A.mean(0) + z_perp), restricted.mu_B, atol=1e-8)
    assert not np.allclose(full.apply(K_A.mean(0) + z_perp), full.mu_B, atol=1e-3)
    # on the training facts both maps agree (the training keys lie in the span)
    assert np.allclose(restricted.apply(K_A), full.apply(K_A), atol=1e-6)


def test_save_and_load_map_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    m = LinearMap(mu_A=rng.standard_normal(4), mu_B=rng.standard_normal(3), W=rng.standard_normal((3, 4)), s=1.7)
    save_map(str(tmp_path / "m"), m, {"kind": "test", "rank": 3})
    m2, meta = load_map(str(tmp_path / "m"))
    assert np.array_equal(m2.W, m.W) and np.array_equal(m2.mu_A, m.mu_A) and np.array_equal(m2.mu_B, m.mu_B)
    assert m2.s == m.s and meta["kind"] == "test" and meta["rank"] == 3
    assert m2.W.dtype == np.float64


def test_svd_falls_back_to_gesvd_loudly_when_gesdd_does_not_converge(monkeypatch, capsys):
    """numpy's SVD (LAPACK gesdd) can fail to converge on rank-deficient Z_Bᵀ Z_A (seen once in step 04,
    granite -> llama, ℓA=8, ℓB=9). The fit then uses LAPACK gesvd for the same SVD and says so on stderr."""
    import pkt.maps as maps

    rng = np.random.default_rng(0)
    K_A = rng.normal(size=(30, 12))
    K_B = rng.normal(size=(30, 16))
    reference = maps.fit_procrustes(K_A, K_B)
    reference_span, info_ref = maps.fit_procrustes_span_restricted(K_A, K_B)

    def failing_svd(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(maps.np.linalg, "svd", failing_svd)
    m = maps.fit_procrustes(K_A, K_B)
    assert "gesvd" in capsys.readouterr().err
    np.testing.assert_allclose(m.W, reference.W, atol=1e-10)
    assert m.s == pytest.approx(reference.s)
    m_span, info = maps.fit_procrustes_span_restricted(K_A, K_B)
    assert "gesvd" in capsys.readouterr().err
    np.testing.assert_allclose(m_span.W, reference_span.W, atol=1e-10)
    assert info["rank"] == info_ref["rank"]
