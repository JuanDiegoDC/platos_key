"""Block G helpers (exploratory, after Milestone 2): outlier rule, the two scale variants of the span-restricted
map, the cached fitter used by the sweep, and the stacked-batch ordering."""
from __future__ import annotations

import numpy as np
import pytest

from pkt import scale
from pkt.maps import fit_procrustes_span_restricted, random_semi_orthogonal


def _pair(n=40, d_A=64, d_B=48, c=3.0, seed=0):
    """K_B = c · K_A Qᵀ + offset, Q with orthonormal rows (d_B <= d_A), so the true scale is c."""
    rng = np.random.default_rng(seed)
    K_A = rng.standard_normal((n, d_A)) + 2.0
    Q = random_semi_orthogonal(d_B, d_A, seed=seed + 1)
    K_B = c * K_A @ Q.T + 0.5
    return K_A, K_B, Q


def test_outlier_rule_is_strictly_above_five_times_the_median():
    K = np.zeros((5, 3))
    K[:, 0] = [1.0, 1.0, 1.0, 5.0, 5.0001]
    assert scale.outlier_keys(K).tolist() == [False, False, False, False, True]
    with pytest.raises(ValueError):
        scale.outlier_keys(np.zeros(3))


def test_keep_mask_drops_a_fact_that_is_an_outlier_on_either_side():
    K_A, K_B, _ = _pair()
    K_A[3] *= 100
    K_B[7] *= 100
    keep = scale.keep_mask(K_A, K_B)
    assert (~keep).nonzero()[0].tolist() == [3, 7]


def test_variant_a_without_outliers_is_the_span_restricted_map():
    K_A, K_B, _ = _pair()
    m, info = scale.fit_outlier_excluded(K_A, K_B)
    ref, _ = fit_procrustes_span_restricted(K_A, K_B)
    assert info["n_excluded"] == 0
    assert np.array_equal(m.W, ref.W) and np.array_equal(m.mu_A, ref.mu_A) and np.array_equal(m.mu_B, ref.mu_B) and m.s == ref.s


def test_variant_a_equals_span_restricted_fit_on_the_kept_rows():
    K_A, K_B, _ = _pair()
    K_A[3] *= 100
    K_B[7] *= 100
    m, info = scale.fit_outlier_excluded(K_A, K_B)
    keep = np.ones(len(K_A), dtype=bool)
    keep[[3, 7]] = False
    ref, _ = fit_procrustes_span_restricted(K_A[keep], K_B[keep])
    assert info["n_excluded"] == 2 and info["excluded_rows"] == [3, 7] and info["n_train_kept"] == len(K_A) - 2
    np.testing.assert_allclose(m.W, ref.W, atol=1e-10)
    np.testing.assert_allclose(m.mu_A, K_A[keep].mean(axis=0))
    np.testing.assert_allclose(m.mu_B, K_B[keep].mean(axis=0))
    assert m.s == pytest.approx(np.linalg.norm(K_B[keep] - K_B[keep].mean(0)) / np.linalg.norm(K_A[keep] - K_A[keep].mean(0)))


def test_variant_a_recovers_the_true_scale_when_the_frobenius_scale_is_inflated():
    K_A, K_B, Q = _pair(d_A=48, c=3.0)  # square Q: norms are preserved, the true scale is exactly c
    K_B[:2] *= 200  # two giant recipient keys, as Qwen's first-position keys
    frob, _ = fit_procrustes_span_restricted(K_A, K_B)
    m, _ = scale.fit_outlier_excluded(K_A, K_B)
    assert frob.s > 10 * 3.0
    assert m.s == pytest.approx(3.0, rel=1e-9)
    # every key, outlier or not, is mapped with the fitted mean and scale: a normal training key lands on its target
    np.testing.assert_allclose(m.apply(K_A[5]), K_B[5], atol=1e-8)
    # and an outlier donor key is mapped by the same formula, whatever its own norm
    z = 50 * K_A[0]
    np.testing.assert_allclose(m.apply(z), m.mu_B + m.s * (z - m.mu_A) @ m.W.T)


def test_variant_b_keeps_mean_and_rotation_and_uses_the_median_scale():
    K_A, K_B, _ = _pair()
    K_B[:2] *= 200
    m, info = scale.fit_scale_only(K_A, K_B)
    ref, _ = fit_procrustes_span_restricted(K_A, K_B)
    assert np.array_equal(m.W, ref.W) and np.array_equal(m.mu_A, ref.mu_A) and np.array_equal(m.mu_B, ref.mu_B)
    med = np.median(np.linalg.norm(K_B - K_B.mean(0), axis=1)) / np.median(np.linalg.norm(K_A - K_A.mean(0), axis=1))
    assert m.s == pytest.approx(med) and info["s_frobenius"] == pytest.approx(ref.s)
    assert m.s < ref.s / 3  # the median is far less inflated than the Frobenius norm


def test_median_scale_is_exact_for_a_scaled_rotation():
    K_A, K_B, _ = _pair(d_A=48, c=2.5)  # square Q preserves norms
    assert scale.median_scale(K_A, K_B) == pytest.approx(2.5)
    with pytest.raises(ValueError):
        scale.median_scale(K_A, K_B[:-1])


def test_fitter_matches_the_reference_functions_with_and_without_exclusion():
    rng = np.random.default_rng(3)
    A = {l: rng.standard_normal((30, 40)) for l in range(3)}
    B = {l: rng.standard_normal((30, 36)) for l in range(2)}
    A[1][4] *= 80   # donor outlier at layer 1 only
    B[1][9] *= 80   # recipient outlier at layer 1 only
    fitter = scale.VariantFitter(lambda l: A[l], lambda l: B[l], device="cpu")
    for lA in range(3):
        for lB in range(2):
            ma, ia = fitter.fit("A", lA, lB)
            ra, ja = scale.fit_outlier_excluded(A[lA], B[lB])
            np.testing.assert_allclose(ma.W, ra.W, atol=1e-10)
            np.testing.assert_allclose(ma.mu_B, ra.mu_B)
            assert ma.s == pytest.approx(ra.s) and ia["n_excluded"] == ja["n_excluded"]
            assert ia["same_as_span_restricted"] == (ja["n_excluded"] == 0)
            mb, ib = fitter.fit("B", lA, lB)
            rb, jb = scale.fit_scale_only(A[lA], B[lB])
            np.testing.assert_allclose(mb.W, rb.W, atol=1e-10)
            assert mb.s == pytest.approx(rb.s) and ib["s_frobenius"] == pytest.approx(jb["s_frobenius"])
            ms, _ = fitter.fit("span", lA, lB)
            rs, _ = fit_procrustes_span_restricted(A[lA], B[lB])
            np.testing.assert_allclose(ms.W, rs.W, atol=1e-10)
            assert ms.s == pytest.approx(rs.s)
    with pytest.raises(ValueError):
        fitter.fit("C", 0, 0)


def test_stacked_order_keeps_each_standard_batch_together_and_unstacks():
    n, k, bs = 10, 2, 4
    order = scale.stacked_order(n, k, bs)
    # standard batches are rows [0..3], [4..7], [8, 9]; each stacked batch holds one of them k times
    assert order[:8].tolist() == [[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 1], [1, 2], [1, 3]]
    assert order[16:].tolist() == [[0, 8], [0, 9], [1, 8], [1, 9]]
    flat = [f"v{v}r{r}" for v, r in order]
    out = scale.unstack(flat, order, n, k)
    assert out == [[f"v{v}r{r}" for r in range(n)] for v in range(k)]
