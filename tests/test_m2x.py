"""Block F helpers (exploratory, after Milestone 2): chance rates, symmetry, templates, scale and z-score maps,
completion / reading-finished layers, attention knockout."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from pkt import m2x
from pkt.evaluate import same_relation_chance_rate
from pkt.stats import spearman


# ---- 1b chance ------------------------------------------------------------------------------------


def test_chance_with_and_without_replacement():
    rel = ["a"] * 4 + ["b"] * 2 + ["c"]
    obj = ["x", "x", "y", "z", "p", "q", "only"]
    w = m2x.chance_within_relation(rel, obj, replacement=True)
    # a: (2/4)^2 + 2 (1/4)^2 = 0.375; b: 0.5; c: 1.0 -> weighted by 4, 2, 1
    assert w["rate"] == pytest.approx((4 * 0.375 + 2 * 0.5 + 1 * 1.0) / 7)
    wo = m2x.chance_within_relation(rel, obj, replacement=False)
    # a: 2*1/(4*3) = 1/6; b: 0; c excluded
    assert wo["rate"] == pytest.approx((4 / 6 + 0) / 6)
    assert wo["n_excluded_singleton"] == 1 and wo["n_weighted"] == 6


def test_chance_without_replacement_matches_controls_definition_on_one_split():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"relation": rng.choice(["r1", "r2", "r3"], 200), "object": rng.choice(list("abcdefg"), 200),
                       "split": "test"})
    ours = m2x.chance_within_relation(df["relation"], df["object"], replacement=False)["rate"]
    assert ours == pytest.approx(same_relation_chance_rate(df)["rate"])


# ---- 1c symmetry ----------------------------------------------------------------------------------


def test_matrix_round_trip_and_transpose():
    M = np.arange(6.0).reshape(2, 3)
    s = m2x.from_matrix(M, [0, 2], [1, 3, 5])
    M2, la, lb = m2x.to_matrix(s)
    assert (M2 == M).all() and la == [0, 2] and lb == [1, 3, 5]
    Mt, la_t, lb_t = m2x.to_matrix(m2x.transpose_surface(s))
    assert (Mt == M.T).all() and la_t == [1, 3, 5] and lb_t == [0, 2]


def test_symmetric_bound_holds_and_is_attained():
    rng = np.random.default_rng(1)
    t1, t2 = rng.standard_normal(300), rng.standard_normal(300)
    c = spearman(t1, t2)
    bound = m2x.symmetric_rho_bound(c)
    from scipy.stats import rankdata
    best = rankdata(t1) + rankdata(t2)  # the sum of ranks attains the bound up to re-ranking
    for s in [best, t1, t2, rng.standard_normal(300)]:
        assert (spearman(s, t1) + spearman(s, t2)) / 2 <= bound + 1e-9
    assert (spearman(best, t1) + spearman(best, t2)) / 2 == pytest.approx(bound, abs=0.02)
    assert m2x.symmetric_rho_bound(1.0) == 1.0 and m2x.symmetric_rho_bound(-1.0) == 0.0


def test_antisymmetric_share_is_half_one_minus_rho():
    rng = np.random.default_rng(2)
    t1, t2 = rng.standard_normal(500), rng.standard_normal(500)
    assert m2x.antisymmetric_rank_share(t1, t2) == pytest.approx((1 - spearman(t1, t2)) / 2)
    assert m2x.antisymmetric_rank_share(t1, t1) == pytest.approx(0.0)
    assert m2x.antisymmetric_rank_share(t1, -t1) == pytest.approx(1.0)


# ---- 1d templates ---------------------------------------------------------------------------------


def test_depth_bins():
    assert m2x.depth_bin(np.array([0.01, 0.1, 0.1001, 0.5, 0.95, 1.0])).tolist() == [0, 0, 1, 4, 9, 9]
    with pytest.raises(ValueError):
        m2x.depth_bin(np.array([0.0]))


def _surface(n_a, n_b, f):
    la, lb = np.meshgrid(np.arange(n_a), np.arange(n_b), indexing="ij")
    return pd.DataFrame({"layer_A": la.ravel(), "layer_B": lb.ravel(),
                         "value": f((la.ravel() + 1) / n_a, (lb.ravel() + 1) / n_b)})


def test_binned_surface_is_normalised_and_template_recovers_shape():
    f = lambda a, b: 3.0 * a * (1.1 - b)  # noqa: E731  rank-1, late donor, early recipient
    binned = [m2x.binned_normalised_surface(_surface(n, m, f), n, m) for n, m in [(28, 20), (40, 32)]]
    for b in binned:
        assert b.shape == (10, 10) and b.max() <= 1.0 + 1e-12
    T = m2x.mean_template(binned)
    R, fd, gr = m2x.rank1_template(T)
    assert np.abs(R - T).max() < 0.02  # the surface is rank-1 up to binning
    assert np.all(np.diff(fd) > 0) and np.all(np.diff(gr) < 0)
    held = _surface(24, 24, f)
    dA, dB = (held.layer_A + 1) / 24, (held.layer_B + 1) / 24
    assert spearman(m2x.interpolate_template(T, dA.to_numpy(), dB.to_numpy()), held["value"]) > 0.99
    assert spearman(m2x.interpolate_template(R, dA.to_numpy(), dB.to_numpy()), held["value"]) > 0.99


def test_binned_surface_fails_on_coarse_grid_or_zero_surface():
    with pytest.raises(ValueError, match="no grid cell"):
        m2x.binned_normalised_surface(_surface(4, 4, lambda a, b: a + b), 4, 4)
    with pytest.raises(ValueError, match="not positive"):
        m2x.binned_normalised_surface(_surface(20, 20, lambda a, b: 0 * a), 20, 20)


def test_interpolation_at_bin_centres_and_edges():
    T = np.arange(100.0).reshape(10, 10)
    c = (np.arange(10) + 0.5) / 10
    assert m2x.interpolate_template(T, np.array([c[3]]), np.array([c[7]]))[0] == pytest.approx(37.0)
    assert m2x.interpolate_template(T, np.array([0.01]), np.array([1.0]))[0] == pytest.approx(9.0)  # clamped
    assert m2x.matched_depth_template(np.array([0.2, 0.5]), np.array([0.5, 0.5])).tolist() == pytest.approx([-0.3, 0.0])


# ---- 2b scale map ---------------------------------------------------------------------------------


def test_scale_map_is_identity_on_the_diagonal_and_matches_norms():
    rng = np.random.default_rng(3)
    K = rng.standard_normal((50, 16)).astype(np.float16).astype(np.float64)  # float16-representable, like cached keys
    m = m2x.fit_scale_map(K, K)
    assert m.s == 1.0
    assert (m.apply(K).astype(np.float32) == K.astype(np.float32)).all()  # exact after the float32 cast used for patching
    K2 = 3.0 * rng.standard_normal((50, 16)) + 5.0
    m = m2x.fit_scale_map(K, K2)
    out = m.apply(K)
    assert np.allclose(out.mean(axis=0), K2.mean(axis=0))
    assert np.linalg.norm(out - out.mean(axis=0)) == pytest.approx(np.linalg.norm(K2 - K2.mean(axis=0)))
    with pytest.raises(ValueError):
        m2x.fit_scale_map(K, K2[:, :8])


# ---- 2c z-score Procrustes ------------------------------------------------------------------------


def test_zscore_procrustes_recovers_rotation_between_rescaled_spaces():
    rng = np.random.default_rng(4)
    n, d = 200, 12  # n >= d: the rotation is unique
    Z = rng.standard_normal((n, d))
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    sd_A, sd_B = rng.uniform(0.1, 50, d), rng.uniform(0.1, 50, d)
    # A = wildly rescaled dims of Z; B = wildly rescaled dims of a rotation of Z: plain Procrustes is dominated by
    # the large dims, the z-scored one sees the rotation.
    K_A = Z * sd_A + 3.0
    ZB = Z @ Q.T
    K_B = ZB * sd_B - 1.0
    fa, fb = m2x.ZscoreFactor.build(K_A), m2x.ZscoreFactor.build(K_B)
    m = m2x.fit_zscore_procrustes(fa, fb, completion_seed=0)
    pred = m.apply(K_A)
    # the z-scored spaces are Z/std(Z) and ZB/std(ZB): related by a rotation only approximately (per-dim stds
    # differ slightly from 1), so require a close, not exact, fit.
    rel = np.linalg.norm(pred - K_B) / np.linalg.norm(K_B - K_B.mean(axis=0))
    assert rel < 0.25
    assert np.allclose(pred.mean(axis=0), K_B.mean(axis=0))
    # identical inputs -> identity map
    same = m2x.fit_zscore_procrustes(fa, fa, completion_seed=0)
    assert np.allclose(same.apply(K_A), K_A)


def test_zscore_factor_rejects_constant_dimension():
    K = np.random.default_rng(5).standard_normal((20, 4))
    K[:, 2] = 1.0
    with pytest.raises(ValueError, match="constant"):
        m2x.ZscoreFactor.build(K)


def test_key_statistics():
    rng = np.random.default_rng(6)
    K = rng.standard_normal((400, 10))
    K[:, 0] *= 100.0  # one dominant direction
    K[7, 3] = 60.0  # one outlier on dimension 3
    st = m2x.key_statistics(K)
    assert st["var_share_top1"] > 0.99 and st["var_share_top8"] <= 1.0
    assert st["n_dims_absz_gt_10"] == 1 and st["n_constant_dims"] == 0
    assert st["mean_norm"] == pytest.approx(np.linalg.norm(K, axis=1).mean())


# ---- 2e layers ------------------------------------------------------------------------------------


def test_completion_and_reading_finished_layers():
    assert m2x.first_layer_reaching([0, 2, 4, 6], [0.1, 0.55, 0.6, 0.58]) == 2  # 0.55 >= 0.9 * 0.6
    assert m2x.first_layer_reaching([4, 0, 2], [0.6, 0.1, 0.5]) == 4
    assert m2x.reading_finished_layer([0, 2, 4, 6], [0.0, 0.3, 0.92, 1.0], normal_recall=1.0) == 4
    assert m2x.reading_finished_layer([0, 2], [0.0, 0.3], normal_recall=1.0) is None


# ---- 2e attention knockout (tiny random Llama, CPU, eager) -----------------------------------------


@pytest.fixture(scope="module")
def tiny_eager():
    from conftest import TINY_MODEL, hub_skip
    from pkt.models import load_model_and_tokenizer

    try:
        return load_model_and_tokenizer(TINY_MODEL, device="cpu", dtype=torch.float32, attn_implementation="eager")
    except Exception as exc:  # noqa: BLE001
        hub_skip(exc, TINY_MODEL)


PROMPTS = ["The capital city of France is", "AT&T is headquartered in the city of"]
SPANS = [(20, 26), (0, 4)]


def _last_logits(model, tok, prompts, spans, from_layer, which="last"):
    """Logits of the final position of the prefill, with knockout hooks from `from_layer` (None = none)."""
    from pkt.positions import encode_batch

    enc = encode_batch(tok, prompts, spans)
    handles = []
    if from_layer is not None:
        keypos = torch.zeros_like(enc.input_ids, dtype=torch.bool)
        keypos[torch.arange(len(prompts)), enc.positions] = True
        handles = m2x.register_attention_knockout(model, from_layer, keypos, enc.positions + 1)
    try:
        with torch.no_grad():
            out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask).logits[:, -1]
    finally:
        for h in handles:
            h.remove()
    return out, enc


def test_knockout_from_above_the_top_layer_changes_nothing(tiny_eager):
    model, tok = tiny_eager
    n = len(model.model.layers)
    base, _ = _last_logits(model, tok, PROMPTS, SPANS, None)
    same, _ = _last_logits(model, tok, PROMPTS, SPANS, n)
    assert torch.equal(base, same)
    for blk in model.model.layers:
        assert len(blk.self_attn._forward_pre_hooks) == 0


def test_knockout_at_every_layer_hides_the_token_from_later_positions(tiny_eager):
    """With attention to the last subject token blocked at every layer, positions after it cannot depend on which
    token sits there; without blocking they do."""
    model, tok = tiny_eager
    from pkt.positions import encode_batch

    enc = encode_batch(tok, PROMPTS, SPANS)
    ids2 = enc.input_ids.clone()
    rows = torch.arange(len(PROMPTS))
    ids2[rows, enc.positions] = (ids2[rows, enc.positions] + 7) % model.config.vocab_size  # another token there
    keypos = torch.zeros_like(enc.input_ids, dtype=torch.bool)
    keypos[rows, enc.positions] = True

    def run(ids, from_layer):
        handles = [] if from_layer is None else m2x.register_attention_knockout(model, from_layer, keypos, enc.positions + 1)
        try:
            with torch.no_grad():
                return model(input_ids=ids, attention_mask=enc.attention_mask).logits[:, -1]
        finally:
            for h in handles:
                h.remove()

    assert not torch.allclose(run(enc.input_ids, None), run(ids2, None), atol=1e-6)
    assert torch.allclose(run(enc.input_ids, 0), run(ids2, 0), atol=1e-6)
    # blocking only the top layer still lets lower layers read the token
    top = len(model.model.layers) - 1
    assert not torch.allclose(run(enc.input_ids, top), run(ids2, top), atol=1e-6)


def test_knockout_generate_matches_plain_generation_when_off_and_covers_decode_steps(tiny_eager):
    model, tok = tiny_eager
    from pkt.patching import greedy_generate

    n = len(model.model.layers)
    plain = greedy_generate(model, tok, PROMPTS, max_new_tokens=5, batch_size=2)
    assert m2x.knockout_generate(model, tok, PROMPTS, SPANS, None, "last", 5, 2) == plain
    assert m2x.knockout_generate(model, tok, PROMPTS, SPANS, n, "last", 5, 2) == plain
    for which in ("last", "all"):  # runs through cached decode steps (Q = 1) without a shape error
        out = m2x.knockout_generate(model, tok, PROMPTS, SPANS, 0, which, 5, 1)
        assert len(out) == 2
    for blk in model.model.layers:
        assert len(blk.self_attn._forward_pre_hooks) == 0


def test_knockout_requires_eager(tiny_model_and_tokenizer):
    model, _ = tiny_model_and_tokenizer
    if getattr(model.config, "_attn_implementation", None) == "eager":
        pytest.skip("default attention is eager in this build")
    with pytest.raises(ValueError, match="eager"):
        m2x.register_attention_knockout(model, 0, torch.zeros(1, 3, dtype=torch.bool), torch.zeros(1, dtype=torch.long))
