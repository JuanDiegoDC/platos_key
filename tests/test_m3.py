"""Milestone 3 helpers (pkt.m3): template construction, interpolation, selection."""
import numpy as np
import pandas as pd
import pytest

from pkt import m3
from pkt.m2x import from_matrix


def _surface(fn, nA, nB):
    la, lb = list(range(nA)), list(range(nB))
    M = np.array([[fn((a + 1) / nA, (b + 1) / nB) for b in lb] for a in la])
    return from_matrix(M, la, lb)


def test_build_template_recovers_rank1_surface():
    # a separable surface sampled on two different grids: T is separable and nonnegative
    f = lambda a, b: a * (1.2 - b)  # noqa: E731
    out = m3.build_template([(_surface(f, 20, 30), 20, 30), (_surface(f, 40, 20), 40, 20)])
    T = out["T"]
    assert T.shape == (10, 10) and (out["f_donor"] >= 0).all() and (out["g_recipient"] >= 0).all()
    np.testing.assert_allclose(T, np.outer(out["f_donor"], out["g_recipient"]), atol=1e-12)
    assert np.linalg.matrix_rank(T, tol=1e-9) == 1
    assert (np.diff(T[:, 0]) > 0).all() and (np.diff(T[0]) < 0).all()  # rises with donor depth, falls with recipient depth
    # every surface is normalised to its maximum before averaging: scaling one input changes nothing
    s2 = _surface(f, 40, 20)
    s2["value"] *= 7.0
    out2 = m3.build_template([(_surface(f, 20, 30), 20, 30), (s2, 40, 20)])
    np.testing.assert_allclose(out2["T"], T, atol=1e-12)


def test_template_surface_interpolates_and_clamps():
    T = np.outer(np.arange(1, 11), np.ones(10)).astype(float)  # value = donor bin index + 1
    s = m3.template_surface(T, 20, 20)
    assert len(s) == 400
    v = s.set_index(["layer_A", "layer_B"])["value"]
    assert v[(0, 0)] == pytest.approx(1.0)       # depth 0.05 = first bin centre
    assert v[(19, 5)] == pytest.approx(10.0)     # depth 1.0 is beyond the last centre (0.95): held constant
    assert v[(1, 3)] == pytest.approx(1.5)       # depth 0.10, halfway between centres 0.05 and 0.15
    assert v[(18, 0)] == pytest.approx(10.0)     # depth 0.95


def test_template_surface_uses_registration2_grid():
    T = np.ones((10, 10))
    s = m3.template_surface(T, 32, 28)
    assert sorted(s.layer_A.unique()) == list(range(0, 32, 2)) and sorted(s.layer_B.unique()) == list(range(28))


def test_template_cell_ties_lower_donor_then_lower_recipient():
    s = pd.DataFrame({"layer_A": [2, 2, 1, 1, 0], "layer_B": [0, 1, 3, 2, 0], "value": [5.0, 5.0, 5.0, 5.0, 1.0]})
    assert m3.template_cell(s) == (1, 2)


def test_template_sha256_is_of_the_values():
    T = np.arange(100, dtype=np.float64).reshape(10, 10)
    assert m3.template_sha256(T) == m3.template_sha256(T.astype(np.float32).astype(np.float64))
    assert m3.template_sha256(T) != m3.template_sha256(T.T)
    with pytest.raises(ValueError):
        m3.template_sha256(T[:5])


def _keys(n=40, dA=12, dB=10, seed=0, outliers=()):
    rng = np.random.default_rng(seed)
    KA, KB = rng.standard_normal((n, dA)), rng.standard_normal((n, dB))
    for i in outliers:
        KA[i] *= 50.0
    return KA, KB


def test_shuffled_control_has_map_A_means_and_scale_and_a_different_rotation():
    from pkt.scale import fit_outlier_excluded

    KA, KB = _keys(outliers=(3, 17))
    mA, info = fit_outlier_excluded(KA, KB)
    assert info["n_excluded"] == 2
    m, sinfo = m3.fit_shuffled_map_A(KA, KB, mA, seed=0)
    assert sinfo["n_train_kept"] == 38
    assert (m.mu_A == mA.mu_A).all() and (m.mu_B == mA.mu_B).all() and m.s == mA.s
    assert not np.allclose(m.W, mA.W)
    m2, _ = m3.fit_shuffled_map_A(KA, KB, mA, seed=0)
    np.testing.assert_allclose(m2.W, m.W)


def test_shuffled_control_without_outliers_is_the_block_g_control():
    # no key excluded: the same permutation and fit as Block G (commit 53f163a): variant A fitted on permuted donor rows
    from pkt.scale import fit_outlier_excluded

    KA, KB = _keys()
    mA, _ = fit_outlier_excluded(KA, KB)
    m, _ = m3.fit_shuffled_map_A(KA, KB, mA, seed=0)
    perm = np.random.default_rng(0).permutation(len(KA))
    ref, _ = fit_outlier_excluded(KA[perm], KB)
    np.testing.assert_allclose(m.W, ref.W, atol=1e-10)


def test_shuffled_control_refuses_a_map_fitted_on_other_keys():
    from pkt.scale import fit_outlier_excluded

    KA, KB = _keys()
    mA, _ = fit_outlier_excluded(KA + 1.0, KB)
    with pytest.raises(RuntimeError):
        m3.fit_shuffled_map_A(KA, KB, mA, seed=0)


def test_milestone3_pairs():
    names = m3.milestone3_pair_names()
    assert len(names) == 12 and len(set(names)) == 12
    assert names[0] == "llama-3.1-8b__to__olmo-2-7b"


def test_load_template_checks_the_hash(tmp_path):
    import json

    T = m3.load_template()
    assert T.shape == (10, 10)
    assert m3.template_sha256(T) == "94a2a4c7c56ce1088cd678b57a01639c559fdd3bb139a09abc683ff4aa28e8fa"
    d = json.load(open("results/m3_template/template.json"))
    d["T"][0][0] += 1e-9
    json.dump(d, open(tmp_path / "t.json", "w"))
    with pytest.raises(ValueError):
        m3.load_template(str(tmp_path / "t.json"))
