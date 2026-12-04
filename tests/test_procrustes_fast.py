"""The fast Procrustes path (SVD in the span of the training facts) against the numpy reference.

Reference = numpy's thin SVD of the d_B x d_A matrix Z_Bᵀ Z_A (Milestone 1). Fast = QR of Z_Aᵀ and Z_Bᵀ, then the
SVD of an n x n matrix (Registration 2, Section 4, "Computation"). When n < min(d_A, d_B) the rotation is not
unique on the complement of the training span, so the two can only be compared where the rotation is defined:
on the training span (mapped training keys, R Z_Aᵀ), on the Procrustes objective, and on semi-orthogonality.
When n > min(d_A, d_B) the rotation is unique and the two must agree entry by entry.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

import pkt.maps as maps
from pkt.maps import fit_procrustes, fit_procrustes_span_restricted

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _keys(n, d_A, d_B, seed, spectrum_decay=0.0):
    """Correlated donor/recipient keys with an anisotropic spectrum, like real hidden states."""
    rng = np.random.default_rng(seed)
    r = min(d_A, d_B)
    latent = rng.standard_normal((n, r)) * np.exp(-spectrum_decay * np.arange(r))
    K_A = latent @ rng.standard_normal((r, d_A)) + 0.1 * rng.standard_normal((n, d_A)) + 3.0
    K_B = latent @ rng.standard_normal((r, d_B)) + 0.1 * rng.standard_normal((n, d_B)) - 1.0
    return K_A, K_B


def _objective(m, K_A, K_B):
    return float(np.linalg.norm(m.apply(K_A) - K_B))


def _assert_semi_orthogonal(W):
    d_B, d_A = W.shape
    G = W @ W.T if d_B <= d_A else W.T @ W
    np.testing.assert_allclose(G, np.eye(min(d_A, d_B)), atol=1e-8)


@pytest.mark.parametrize("n,d_A,d_B", [(200, 40, 24), (200, 24, 40), (300, 32, 32)])
def test_fast_equals_reference_when_rotation_is_unique(n, d_A, d_B):
    """n > min(d_A, d_B): the rotation is unique and the fast path must return the same matrix."""
    K_A, K_B = _keys(n, d_A, d_B, seed=1)
    ref = fit_procrustes(K_A, K_B, method="reference")
    fast = fit_procrustes(K_A, K_B, method="span")
    np.testing.assert_allclose(fast.W, ref.W, atol=1e-8)
    assert fast.s == ref.s
    np.testing.assert_array_equal(fast.mu_A, ref.mu_A)
    np.testing.assert_array_equal(fast.mu_B, ref.mu_B)


@pytest.mark.parametrize("n,d_A,d_B,decay", [(30, 80, 60, 0.0), (30, 60, 80, 0.0), (50, 64, 64, 0.05),
                                             (120, 400, 300, 0.02)])
def test_fast_matches_reference_on_training_span_when_rank_deficient(n, d_A, d_B, decay):
    K_A, K_B = _keys(n, d_A, d_B, seed=2, spectrum_decay=decay)
    ref = fit_procrustes(K_A, K_B, method="reference")
    fast = fit_procrustes(K_A, K_B, method="span")
    assert fast.W.shape == ref.W.shape == (d_B, d_A)
    _assert_semi_orthogonal(fast.W)
    # training keys map to the same points (the rotation is unique on the training span)
    np.testing.assert_allclose(fast.apply(K_A), ref.apply(K_A), atol=1e-8 * np.abs(K_B).max())
    # same optimum of the Procrustes objective
    assert _objective(fast, K_A, K_B) == pytest.approx(_objective(ref, K_A, K_B), rel=1e-10)
    assert fast.s == ref.s


def test_fast_map_is_isometric_on_the_complement_of_the_training_span():
    """Off the span both paths pick an arbitrary isometry; the fast one must still be an isometry there."""
    n, d = 20, 50
    K_A, K_B = _keys(n, d, d, seed=3)
    fast = fit_procrustes(K_A, K_B, method="span")
    Z_A = K_A - K_A.mean(0)
    _, _, Vt = np.linalg.svd(Z_A, full_matrices=True)
    z_perp = Vt[n:].T @ np.random.default_rng(0).standard_normal(d - n)
    out = fast.W @ z_perp
    assert np.linalg.norm(out) == pytest.approx(np.linalg.norm(z_perp), rel=1e-10)
    Z_B = K_B - K_B.mean(0)
    # and it lands outside the recipient's training span (as numpy's completion does)
    assert np.abs(Z_B @ out).max() < 1e-8 * np.linalg.norm(Z_B) * np.linalg.norm(out)


def test_span_restricted_fast_equals_reference():
    K_A, K_B = _keys(40, 90, 70, seed=4, spectrum_decay=0.01)
    ref, info_ref = fit_procrustes_span_restricted(K_A, K_B, method="reference")
    fast, info_fast = fit_procrustes_span_restricted(K_A, K_B, method="span")
    assert info_fast["rank"] == info_ref["rank"] == 39
    # the restricted rotation is unique, so the matrices must match
    np.testing.assert_allclose(fast.W, ref.W, atol=1e-8)
    assert info_fast["tolerance"] == pytest.approx(info_ref["tolerance"], rel=1e-8)


def test_default_method_is_span_and_unknown_method_fails():
    K_A, K_B = _keys(30, 40, 50, seed=5)
    np.testing.assert_array_equal(fit_procrustes(K_A, K_B).W, fit_procrustes(K_A, K_B, method="span").W)
    with pytest.raises(ValueError):
        fit_procrustes(K_A, K_B, method="gpu-magic")


def test_fast_path_keeps_the_gesvd_fallback(monkeypatch, capsys):
    K_A, K_B = _keys(30, 60, 50, seed=6)
    ref = fit_procrustes(K_A, K_B, method="span")

    def failing_svd(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(maps.np.linalg, "svd", failing_svd)
    m = fit_procrustes(K_A, K_B, method="span")
    assert "gesvd" in capsys.readouterr().err
    np.testing.assert_allclose(m.apply(K_A), ref.apply(K_A), atol=1e-8)
    _assert_semi_orthogonal(m.W)


# ---------------------------------------------------------------------------------------------
# Cached Milestone 1 keys (skipped when the cache is absent, e.g. on a laptop without step 03)
# ---------------------------------------------------------------------------------------------

M1_CELLS = [  # (donor, recipient, layer_A, layer_B): selected cells of two pairs plus the SVD-failure cell
    ("qwen2.5-1.5b", "llama-3.2-3b", 10, 9),
    ("granite-3.1-2b", "llama-3.2-3b", 8, 9),
    ("llama-3.2-3b", "qwen2.5-1.5b", 18, 9),
]


@pytest.mark.parametrize("donor,recipient,lA,lB", M1_CELLS)
def test_fast_matches_reference_on_cached_m1_keys(donor, recipient, lA, lB):
    from pkt.data import cap_train
    from pkt.evaluate import load_pair
    from pkt.run import load_yaml

    cache = os.path.join(ROOT, "cache", "keys")
    if not all(os.path.isdir(os.path.join(cache, m)) for m in (donor, recipient)):
        pytest.skip("cached Milestone 1 keys not found (run step 03)")
    cfg = load_yaml(os.path.join(ROOT, "configs", "m1_sweep.yaml"))
    pair = load_pair(cache, donor, recipient, os.path.join(ROOT, cfg["facts_run"], "facts.parquet"))
    train_all, val = pair.facts("train"), pair.facts("val")
    train = train_all.iloc[cap_train(list(range(len(train_all))), cap=int(cfg["train_cap"]), seed=0)].reset_index(drop=True)
    K_A, K_B = pair.keys("A", train, lA), pair.keys("B", train, lB)
    assert K_A.shape[0] < min(pair.d_A, pair.d_B)  # the rank-deficient regime the fast path is for
    ref = fit_procrustes(K_A, K_B, method="reference")
    fast = fit_procrustes(K_A, K_B, method="span")
    _assert_semi_orthogonal(fast.W)
    scale = np.abs(K_B - K_B.mean(0)).max()
    np.testing.assert_allclose(fast.apply(K_A), ref.apply(K_A), atol=1e-7 * scale)
    assert _objective(fast, K_A, K_B) == pytest.approx(_objective(ref, K_A, K_B), rel=1e-9)
    # validation keys: their in-span part maps identically, so the two predictions differ only through the
    # out-of-span part. Both paths send it to the recipient's complement; when d_B >= d_A that map is an isometry
    # (same norm in both paths), when d_B < d_A it is a partial isometry whose kept directions are arbitrary in
    # both paths (norms differ; only the bound ||R z_perp|| <= ||z_perp|| holds). The effect on transfer is
    # measured on the GPU (scripts/m2prep_procrustes_transfer_check.py).
    V_A = pair.keys("A", val, lA)
    Z_tr = K_A - K_A.mean(0)
    _, sv, Vt_tr = np.linalg.svd(Z_tr, full_matrices=False)
    Q = Vt_tr[sv > sv[0] * max(Z_tr.shape) * np.finfo(np.float64).eps].T  # row space of Z_tr (rank n - 1 after centering)
    assert Q.shape[1] <= K_A.shape[0] - 1
    V_in = (V_A - ref.mu_A) @ Q @ Q.T + ref.mu_A
    np.testing.assert_allclose(fast.apply(V_in), ref.apply(V_in), atol=1e-7 * scale)
    dev_fast = np.linalg.norm(fast.apply(V_A) - fast.apply(V_in), axis=1)
    dev_ref = np.linalg.norm(ref.apply(V_A) - ref.apply(V_in), axis=1)
    if pair.d_B >= pair.d_A:
        np.testing.assert_allclose(dev_fast, dev_ref, rtol=1e-8)
    else:
        perp = np.linalg.norm(V_A - V_in, axis=1) * ref.s
        assert (dev_fast <= perp * (1 + 1e-9)).all() and (dev_ref <= perp * (1 + 1e-9)).all()


# ---------------------------------------------------------------------------------------------
# Factored form for sweeps: one QR per layer, reused across grid cells (torch float64, CPU or GPU)
# ---------------------------------------------------------------------------------------------
from pkt.maps import SpanFactor, fit_procrustes_factored  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if __import__("torch").cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n,d_A,d_B", [(30, 80, 60), (30, 60, 80), (50, 64, 64)])
def test_factored_matches_reference_on_training_span(device, n, d_A, d_B):
    K_A, K_B = _keys(n, d_A, d_B, seed=7, spectrum_decay=0.02)
    ref = fit_procrustes(K_A, K_B, method="reference")
    fa, fb = SpanFactor(K_A, device=device), SpanFactor(K_B, device=device)
    m = fit_procrustes_factored(fa, fb)
    assert m.W.dtype == np.float64 and isinstance(m.W, np.ndarray)
    _assert_semi_orthogonal(m.W)
    np.testing.assert_allclose(m.apply(K_A), ref.apply(K_A), atol=1e-8 * np.abs(K_B).max())
    assert m.s == pytest.approx(ref.s, rel=1e-12)
    np.testing.assert_allclose(m.mu_A, ref.mu_A, atol=1e-12)
    # same factors give the same map twice (deterministic)
    np.testing.assert_array_equal(fit_procrustes_factored(fa, fb).W, m.W)


@pytest.mark.parametrize("device", DEVICES)
def test_factored_falls_back_to_reference_when_rotation_is_unique(device):
    K_A, K_B = _keys(200, 40, 24, seed=8)
    m = fit_procrustes_factored(SpanFactor(K_A, device=device), SpanFactor(K_B, device=device))
    np.testing.assert_allclose(m.W, fit_procrustes(K_A, K_B, method="reference").W, atol=1e-8)


def test_factored_rejects_mismatched_facts():
    K_A, _ = _keys(30, 40, 50, seed=9)
    _, K_B = _keys(31, 40, 50, seed=9)
    with pytest.raises(ValueError):
        fit_procrustes_factored(SpanFactor(K_A, device="cpu"), SpanFactor(K_B, device="cpu"))


def test_fit_procrustes_span_uses_the_factored_path():
    K_A, K_B = _keys(30, 60, 50, seed=10)
    a = fit_procrustes(K_A, K_B, method="span")
    b = fit_procrustes_factored(SpanFactor(K_A, device="cpu"), SpanFactor(K_B, device="cpu"))
    np.testing.assert_allclose(a.W, b.W, atol=1e-12)


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("donor,recipient,lA,lB", M1_CELLS)
def test_gpu_factored_matches_reference_on_cached_m1_keys(donor, recipient, lA, lB):
    from pkt.data import cap_train
    from pkt.evaluate import load_pair
    from pkt.run import load_yaml

    cache = os.path.join(ROOT, "cache", "keys")
    if not all(os.path.isdir(os.path.join(cache, m)) for m in (donor, recipient)):
        pytest.skip("cached Milestone 1 keys not found (run step 03)")
    cfg = load_yaml(os.path.join(ROOT, "configs", "m1_sweep.yaml"))
    pair = load_pair(cache, donor, recipient, os.path.join(ROOT, cfg["facts_run"], "facts.parquet"))
    train_all = pair.facts("train")
    train = train_all.iloc[cap_train(list(range(len(train_all))), cap=int(cfg["train_cap"]), seed=0)].reset_index(drop=True)
    K_A, K_B = pair.keys("A", train, lA), pair.keys("B", train, lB)
    ref = fit_procrustes(K_A, K_B, method="reference")
    m = fit_procrustes_factored(SpanFactor(K_A, device="cuda"), SpanFactor(K_B, device="cuda"))
    _assert_semi_orthogonal(m.W)
    scale = np.abs(K_B - K_B.mean(0)).max()
    np.testing.assert_allclose(m.apply(K_A), ref.apply(K_A), atol=1e-7 * scale)


# ---------------------------------------------------------------------------------------------
# Random completions (diagnostic): the rotation off the training span is arbitrary; a seeded random choice
# measures how much transfer depends on it.
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n,d_A,d_B", [(30, 80, 60), (30, 60, 80), (40, 64, 64)])
def test_random_completion_is_a_valid_procrustes_solution(n, d_A, d_B):
    K_A, K_B = _keys(n, d_A, d_B, seed=11, spectrum_decay=0.02)
    fa, fb = SpanFactor(K_A, device="cpu"), SpanFactor(K_B, device="cpu")
    base = fit_procrustes_factored(fa, fb)
    c1 = fit_procrustes_factored(fa, fb, completion_seed=1)
    c1b = fit_procrustes_factored(fa, fb, completion_seed=1)
    c2 = fit_procrustes_factored(fa, fb, completion_seed=2)
    for m in (c1, c2):
        _assert_semi_orthogonal(m.W)
        np.testing.assert_allclose(m.apply(K_A), base.apply(K_A), atol=1e-8 * np.abs(K_B).max())
        assert _objective(m, K_A, K_B) == pytest.approx(_objective(base, K_A, K_B), rel=1e-10)
    np.testing.assert_array_equal(c1.W, c1b.W)  # seeded
    assert np.abs(c1.W - c2.W).max() > 1e-3  # and the completion really differs
    assert np.abs(c1.W - base.W).max() > 1e-3


# ---------------------------------------------------------------------------------------------
# The Milestone 2 primary completion (DEVIATIONS.md, 2026-12-03, "Procrustes completion off the training span"):
# R = R_span + Q_B⊥ G Q_A⊥ᵀ with G = random_semi_orthogonal(d_B − n, d_A − n, seed).
# ---------------------------------------------------------------------------------------------
from pkt.maps import fit_shuffled_procrustes, random_semi_orthogonal  # noqa: E402


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n,d_A,d_B", [(30, 80, 60), (30, 60, 80), (40, 64, 64)])
def test_seeded_completion_is_the_documented_formula(device, n, d_A, d_B):
    K_A, K_B = _keys(n, d_A, d_B, seed=12, spectrum_decay=0.02)
    fa, fb = SpanFactor(K_A, device=device), SpanFactor(K_B, device=device)
    m = fit_procrustes_factored(fa, fb, completion_seed=0)
    Q_A, Q_B = fa.Q.cpu().numpy(), fb.Q.cpu().numpy()
    P_A, P_B = Q_A[:, :n] @ Q_A[:, :n].T, Q_B[:, :n] @ Q_B[:, :n].T  # projectors on the two training spans
    G = random_semi_orthogonal(d_B - n, d_A - n, seed=0)
    np.testing.assert_allclose(m.W - P_B @ m.W @ P_A, Q_B[:, n:] @ G @ Q_A[:, n:].T, atol=1e-10)
    # the on-span part does not depend on the seed, and it is the reference solution there
    other = fit_procrustes_factored(fa, fb, completion_seed=5)
    np.testing.assert_allclose(P_B @ m.W @ P_A, P_B @ other.W @ P_A, atol=1e-10)
    ref = fit_procrustes(K_A, K_B, method="reference")
    np.testing.assert_allclose(m.apply(K_A), ref.apply(K_A), atol=1e-8 * np.abs(K_B).max())
    _assert_semi_orthogonal(m.W)


def test_seeded_completion_randomizes_the_recipient_side_when_recipient_is_wider():
    # d_B > d_A: R has orthonormal columns and R Rᵀ projects on its image in recipient space. Which directions of
    # the recipient's complement receive the off-span donor directions is part of the arbitrary completion, so it
    # must change with the seed (a completion that only rotates the donor side would leave the image fixed).
    K_A, K_B = _keys(30, 60, 80, seed=13, spectrum_decay=0.02)
    fa, fb = SpanFactor(K_A, device="cpu"), SpanFactor(K_B, device="cpu")
    c1 = fit_procrustes_factored(fa, fb, completion_seed=1)
    c2 = fit_procrustes_factored(fa, fb, completion_seed=2)
    assert np.abs(c1.W @ c1.W.T - c2.W @ c2.W.T).max() > 1e-3


def test_fit_procrustes_passes_the_completion_seed():
    K_A, K_B = _keys(30, 60, 50, seed=14)
    fa, fb = SpanFactor(K_A, device="cpu"), SpanFactor(K_B, device="cpu")
    a = fit_procrustes(K_A, K_B, method="span", completion_seed=0)
    np.testing.assert_allclose(a.W, fit_procrustes_factored(fa, fb, completion_seed=0).W, atol=1e-12)
    assert np.abs(a.W - fit_procrustes(K_A, K_B, method="span").W).max() > 1e-3
    # the shuffled-correspondence control uses the same completion rule
    s0 = fit_shuffled_procrustes(K_A, K_B, seed=0, method="span", completion_seed=0)
    perm = np.random.default_rng(0).permutation(30)
    np.testing.assert_allclose(s0.W, fit_procrustes(K_A[perm], K_B, method="span", completion_seed=0).W, atol=1e-12)


def test_completion_seed_is_unused_when_the_rotation_is_unique():
    # n >= min(d_A, d_B): nothing to complete; the seed must not change the map (DEVIATIONS.md 2026-12-03)
    K_A, K_B = _keys(200, 40, 24, seed=15)
    a = fit_procrustes(K_A, K_B, method="span", completion_seed=0)
    np.testing.assert_allclose(a.W, fit_procrustes(K_A, K_B, method="reference").W, atol=1e-8)


def test_reference_path_refuses_a_completion_seed():
    K_A, K_B = _keys(30, 60, 50, seed=16)
    with pytest.raises(ValueError):
        fit_procrustes(K_A, K_B, method="reference", completion_seed=0)


def test_completion_band_summary():
    from pkt.stats import completion_band

    band = completion_band({1: [1, 0, 1, 1], 2: [0, 0, 1, 1], 3: [1, 1, 1, 1]}, primary=[1, 0, 1, 0])
    assert band["per_seed"] == {"1": 0.75, "2": 0.5, "3": 1.0}
    assert band["min"] == 0.5 and band["max"] == 1.0 and band["n_completions"] == 3
    assert band["flip_share_vs_primary"] == {"1": 0.25, "2": 0.5, "3": 0.5}
    with pytest.raises(ValueError):
        completion_band({}, primary=[1, 0])
