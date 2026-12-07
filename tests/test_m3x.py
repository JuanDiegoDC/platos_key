"""Block I helpers (pkt.m3x): norm ratios, Frobenius inflation, measured-affected decisions, start-token variant."""
import numpy as np
import pytest

from pkt import m3x
from pkt.scale import outlier_keys


def _keys(n=200, d=16, seed=0):
    return np.random.default_rng(seed).normal(size=(n, d))


def test_norm_ratios_are_norm_over_median():
    K = np.diag([1.0, 2.0, 3.0, 4.0, 100.0])
    r = m3x.norm_ratios(K)
    np.testing.assert_allclose(r, np.array([1, 2, 3, 4, 100]) / 3.0)


def test_inflation_is_one_without_flagged_keys():
    K = _keys()
    assert not outlier_keys(K).any()
    out = m3x.frobenius_inflation(K)
    assert out["n_flagged"] == 0 and out["inflation"] == 1.0


def test_inflation_matches_the_definition_and_uses_map_A_rule():
    K = _keys()
    K[3] *= 60.0  # one massive key
    K[7] *= 4.0   # large, but under 5 x the median: not flagged
    flagged = outlier_keys(K)
    assert flagged.sum() == 1 and flagged[3]
    out = m3x.frobenius_inflation(K)
    kept = K[~flagged]
    want = np.linalg.norm(K - K.mean(0)) / np.linalg.norm(kept - kept.mean(0))
    assert out["n_flagged"] == 1 and out["inflation"] == pytest.approx(want, rel=1e-12)
    assert out["inflation"] > 3.0
    # an explicit mask (the union of both sides' flags, as map A drops them) is honoured
    mask = flagged.copy()
    mask[7] = True
    kept2 = K[~mask]
    assert m3x.frobenius_inflation(K, mask)["inflation"] == pytest.approx(
        np.linalg.norm(K - K.mean(0)) / np.linalg.norm(kept2 - kept2.mean(0)), rel=1e-12)


def test_inflation_is_scale_invariant_and_rejects_bad_input():
    K = _keys()
    K[0] *= 50
    assert m3x.frobenius_inflation(3.0 * K)["inflation"] == pytest.approx(m3x.frobenius_inflation(K)["inflation"], rel=1e-12)
    with pytest.raises(ValueError):
        m3x.frobenius_inflation(K, np.ones(len(K), dtype=bool))  # nothing left
    with pytest.raises(ValueError):
        m3x.frobenius_inflation(K, np.zeros(3, dtype=bool))


def test_measured_h5_parts():
    gains = {"a": 10.0, "b": 6.0, "c": 1.0, "d": -1.5, "e": 0.5}
    flagged = {"a": (0, 3), "b": (2, 0), "c": (0, 0), "d": (0, 0), "e": (1, 1)}
    out = m3x.measured_h5(gains, flagged)
    assert out["b_pairs"] == ["a", "b", "e"] and out["b_median_gain"] == 6.0 and out["b_median_gain_ge_5_points"] is True
    assert out["c_pairs"] == ["c", "d"] and out["c_median_abs_gain"] == 1.25 and out["c_median_abs_gain_le_2_points"] is True
    none = m3x.measured_h5({"a": 1.0}, {"a": (1, 0)})
    assert none["c_median_abs_gain"] is None and none["c_median_abs_gain_le_2_points"] is None
    with pytest.raises(ValueError):
        m3x.measured_h5(gains, {"a": (0, 0)})


def test_unpaired_reasons():
    import pandas as pd

    from pkt.evaluate import make_pairing

    facts = pd.DataFrame({"fact_id": list("abcdef"), "relation": ["r1", "r1", "r2", "r3", "r3", "r3"],
                          "object": ["x", "y", "z", "w", "w", "w"], "split": "test"})
    pairs = make_pairing(facts, seed=0)
    out = m3x.unpaired_facts(facts, pairs)
    assert out["fact_id"].tolist() == ["c", "d", "e", "f"]
    assert out["reason"].tolist() == ["only fact of its relation in the split"] + ["every other fact of its relation in the split has the same answer"] * 3
    assert out["n_same_relation_in_split"].tolist() == [1, 3, 3, 3]


@pytest.mark.hf
def test_start_token_variant_prepends_one_token_and_shifts_positions(tiny_model_and_tokenizer):
    """On a tokenizer made to add no start token, the variant adds exactly the configured one, with an empty
    character span, and the last-subject-token position moves by one."""
    from tokenizers import processors

    from pkt.models import load_tokenizer
    from pkt.positions import encode_batch

    tok = load_tokenizer("hf-internal-testing/tiny-random-LlamaForCausalLM")  # a fresh copy; the session fixture stays untouched
    tok._tokenizer.post_processor = processors.TemplateProcessing(single="$A", pair="$A $B", special_tokens=[])
    prompts, spans = ["France is a country", "The capital city of Germany is"], [(0, 6), (20, 27)]
    plain = tok(prompts[0], return_offsets_mapping=True)
    assert plain["input_ids"][0] != tok.bos_token_id
    base = encode_batch(tok, prompts, spans)
    var = m3x.with_start_token(tok, tok.bos_token, tok.bos_token_id)
    enc = var(prompts[0], return_offsets_mapping=True)
    assert enc["input_ids"] == [tok.bos_token_id] + plain["input_ids"]
    assert tuple(enc["offset_mapping"][0]) == (0, 0) and enc["offset_mapping"][1:] == plain["offset_mapping"]
    shifted = encode_batch(var, prompts, spans)
    assert shifted.input_ids.shape[1] == base.input_ids.shape[1] + 1
    n_pad = lambda e: e.attention_mask.shape[1] - e.attention_mask.sum(dim=1)  # noqa: E731
    assert ((shifted.positions - n_pad(shifted)) == (base.positions - n_pad(base)) + 1).all()
    # left padding stays to the left of the start token
    row = shifted.input_ids[0].tolist()
    first_real = int(n_pad(shifted)[0])
    assert row[first_real] == tok.bos_token_id and var.padding_side == "left"
    # applying it twice, or to a tokenizer that already adds the token, is refused
    with pytest.raises(ValueError):
        m3x.with_start_token(var, tok.bos_token, tok.bos_token_id)
    with pytest.raises(ValueError):
        m3x.with_start_token(tok, tok.bos_token, tok.bos_token_id + 1)


DEEPSEEK = "deepseek-ai/deepseek-llm-7b-base"


@pytest.fixture(scope="module")
def deepseek_variant():
    from conftest import hub_skip
    from pkt.models import load_tokenizer

    try:
        tok = load_tokenizer(DEEPSEEK)
        st = m3x.configured_start_token(DEEPSEEK)
    except Exception as exc:  # noqa: BLE001 - converted to a skip with reason, re-raised otherwise
        hub_skip(exc, DEEPSEEK)
    return tok, st, m3x.with_start_token(tok, st["bos_token"], st["bos_token_id"])


@pytest.mark.hf
def test_deepseek_start_token_comes_from_its_files(deepseek_variant):
    tok, st, var = deepseek_variant
    assert st["bos_token"] == tok.bos_token and st["bos_token_id"] == tok.bos_token_id  # the tokenizer agrees with its files
    assert st["bos_token_id"] in var.all_special_ids
    assert var.padding_side == "left" and var.pad_token == tok.pad_token


@pytest.mark.hf
def test_deepseek_variant_changes_nothing_but_the_first_token(deepseek_variant):
    """On the position-test prompts: ids = [start] + original ids, offsets unchanged, positions shifted by one."""
    from test_positions import TEMPLATES, TRICKY_SUBJECTS

    from pkt.positions import last_subject_token_index

    tok, st, var = deepseek_variant
    for template in TEMPLATES:
        for subject in TRICKY_SUBJECTS:
            start = template.index("{}")
            prompt, end = template.replace("{}", subject, 1), start + len(subject)
            a, b = tok(prompt, return_offsets_mapping=True), var(prompt, return_offsets_mapping=True)
            assert b["input_ids"] == [st["bos_token_id"]] + a["input_ids"], prompt
            assert tuple(b["offset_mapping"][0]) == (0, 0) and b["offset_mapping"][1:] == a["offset_mapping"], prompt
            pa, pb = (last_subject_token_index(e["offset_mapping"], start, end) for e in (a, b))
            assert pb == pa + 1 and pb >= 1, prompt


@pytest.mark.hf
@pytest.mark.parametrize("template_idx", range(4))
def test_deepseek_variant_passes_the_position_tests(deepseek_variant, template_idx):
    """tests/test_positions.py's real-tokenizer checks, run on the variant."""
    import test_positions as tp

    _, _, var = deepseek_variant
    for subject in tp.TRICKY_SUBJECTS:
        tp_fn = tp.test_real_tokenizer_position_decodes_to_subject
        getattr(tp_fn, "__wrapped__", tp_fn)(("deepseek-7b+start", var), tp.TEMPLATES[template_idx], subject)
    if template_idx == 0:
        tp_fn = tp.test_batch_positions_match_single_after_left_padding
        getattr(tp_fn, "__wrapped__", tp_fn)(("deepseek-7b+start", var))


# ---- Block J helpers ------------------------------------------------------------------------------------------------
def test_threshold_gap_reports_both_sides_of_the_rule():
    r = np.array([0.5, 1.0, 1.2, 2.5, 7.0, 40.0])
    out = m3x.threshold_gap(r, r > 5.0)
    assert out == {"n_flagged": 2, "max_unflagged": 2.5, "min_flagged": 7.0}
    none = m3x.threshold_gap(r[:4], np.zeros(4, dtype=bool))
    assert none["n_flagged"] == 0 and none["max_unflagged"] == 2.5 and np.isnan(none["min_flagged"])
    with pytest.raises(ValueError):
        m3x.threshold_gap(r, np.zeros(3, dtype=bool))
    with pytest.raises(ValueError):
        m3x.threshold_gap(r, np.ones(6, dtype=bool))


def test_dropped_rows_follow_map_A_rule_at_any_factor():
    K_A, K_B = _keys(seed=1), _keys(seed=2)
    K_A[3] *= 4.0    # about 4 x the median: dropped at 3x only
    K_B[9] *= 8.0    # dropped at 3x and 5x
    K_A[20] *= 50.0  # dropped at every factor used
    from pkt.scale import keep_mask
    got = {f: m3x.dropped_rows(K_A, K_B, f).tolist() for f in (3.0, 5.0, 10.0, 20.0)}
    assert got == {3.0: [3, 9, 20], 5.0: [9, 20], 10.0: [20], 20.0: [20]}
    for f, rows in got.items():
        assert rows == np.flatnonzero(~keep_mask(K_A, K_B, f)).tolist()


def test_useful_cells_are_at_least_half_the_maximum():
    import pandas as pd
    g = pd.DataFrame({"layer_A": [0, 0, 1, 1], "layer_B": [0, 1, 0, 1], "acc": [0.10, 0.20, 0.40, 0.19]})
    u = m3x.useful_cells(g)
    assert list(zip(u["layer_A"], u["layer_B"])) == [(0, 1), (1, 0)]  # 0.20 = half of 0.40 is included
    assert len(m3x.useful_cells(g, share=1.0)) == 1
    with pytest.raises(ValueError):
        m3x.useful_cells(g.assign(acc=0.0))


def test_fitter_with_another_factor_matches_the_reference_fit():
    """Block J refits map A with 3x, 10x and 20x through the sweep's VariantFitter; it must agree with the
    reference function at a factor other than 5."""
    from pkt import scale
    rng = np.random.default_rng(3)
    K_A, K_B = rng.normal(size=(60, 24)), rng.normal(size=(60, 20))
    K_A[5] *= 4.0
    K_B[11] *= 30.0
    for f in (3.0, 10.0):
        fitter = scale.VariantFitter(lambda l: K_A, lambda l: K_B, device="cpu", factor=f)
        m, info = fitter.fit("A", 0, 0)
        ref, ref_info = scale.fit_outlier_excluded(K_A, K_B, device="cpu", factor=f)
        assert info["excluded_rows"] == ref_info["excluded_rows"] == m3x.dropped_rows(K_A, K_B, f).tolist()
        x = rng.normal(size=(7, 24))
        np.testing.assert_allclose(m.apply(x), ref.apply(x), atol=1e-8)
    assert len(m3x.dropped_rows(K_A, K_B, 3.0)) == 2 and len(m3x.dropped_rows(K_A, K_B, 10.0)) == 1


# =================================================================================================
# Block K: directional linear predictivity; donor-only facts, the three "stored" checks
# (written before the helpers, as the Block asks)
# =================================================================================================
import pandas as pd  # noqa: E402

from pkt.data import build_prompt  # noqa: E402


def _orth(d, seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))
    return q


def test_ridge_predictivity_exact_linear_map():
    rng = np.random.default_rng(0)
    X, W = rng.normal(size=(300, 12)), rng.normal(size=(12, 7))
    Xe = rng.normal(size=(80, 12))
    assert m3x.ridge_predictivity(X, X @ W, Xe, Xe @ W, alpha=1e-8) > 0.999


def test_ridge_predictivity_independent_noise_is_not_predictive():
    rng = np.random.default_rng(1)
    r2 = m3x.ridge_predictivity(rng.normal(size=(300, 20)), rng.normal(size=(300, 9)), rng.normal(size=(150, 20)),
                                rng.normal(size=(150, 9)), alpha=0.1)
    assert r2 <= 0.05


def test_ridge_predictivity_is_directional():
    rng = np.random.default_rng(2)
    X, Xe = rng.normal(size=(400, 52)), rng.normal(size=(200, 52))
    Y, Ye = X[:, :2], Xe[:, :2]  # Y is 2 of X's 52 dimensions: X predicts Y, Y cannot predict X
    assert m3x.ridge_predictivity(X, Y, Xe, Ye, alpha=0.1) > 0.9
    assert m3x.ridge_predictivity(Y, X, Ye, Xe, alpha=0.1) < 0.2


def test_ridge_predictivity_is_invariant_to_rotations_of_either_side():
    rng = np.random.default_rng(3)
    X, Xe = rng.normal(size=(120, 10)), rng.normal(size=(60, 10))
    W = rng.normal(size=(10, 6))
    Y, Ye = X @ W + rng.normal(size=(120, 6)), Xe @ W + rng.normal(size=(60, 6))
    base = m3x.ridge_predictivity(X, Y, Xe, Ye, alpha=0.1)
    QX, QY = _orth(10, 4), _orth(6, 5)
    assert m3x.ridge_predictivity(X @ QX, Y, Xe @ QX, Ye, alpha=0.1) == pytest.approx(base, abs=1e-8)
    assert m3x.ridge_predictivity(X, Y @ QY, Xe, Ye @ QY, alpha=0.1) == pytest.approx(base, abs=1e-8)


def test_ridge_predictivity_matches_the_closed_form_and_the_batched_variant():
    rng = np.random.default_rng(6)
    X, Xe = rng.normal(size=(50, 8)), rng.normal(size=(30, 8))
    Ys = [rng.normal(size=(50, 5)) + X[:, :5] * k for k in (0.5, 2.0)]
    Yes = [rng.normal(size=(30, 5)) + Xe[:, :5] * k for k in (0.5, 2.0)]
    alphas = (0.01, 0.1, 1.0)
    # the definition, written out: dual ridge with lambda = alpha * tr(Xc Xc^T) / n, R^2 against the training mean of Y
    Xc = X - X.mean(0)
    for li, (Y, Ye) in enumerate(zip(Ys, Yes)):
        for ai, a in enumerate(alphas):
            lam = a * np.trace(Xc @ Xc.T) / len(X)
            pred = Y.mean(0) + (Xe - X.mean(0)) @ Xc.T @ np.linalg.solve(Xc @ Xc.T + lam * np.eye(len(X)), Y - Y.mean(0))
            want = 1 - ((Ye - pred) ** 2).sum() / ((Ye - Y.mean(0)) ** 2).sum()
            assert m3x.ridge_predictivity(X, Y, Xe, Ye, alpha=a) == pytest.approx(want, abs=1e-9)
            got = m3x.ridge_predictivity_batched(X, Xe, Ys, Yes, alphas)
            assert got.shape == (2, 3) and got[li, ai] == pytest.approx(want, abs=1e-9)
    # evaluation masks: one per recipient layer, rows left out of both sums
    mask = np.ones(30, dtype=bool)
    mask[:7] = False
    got = m3x.ridge_predictivity_batched(X, Xe, Ys, Yes, alphas, eval_masks=[mask, np.ones(30, dtype=bool)])
    assert got[0, 1] == pytest.approx(m3x.ridge_predictivity(X, Ys[0], Xe[mask], Yes[0][mask], alpha=0.1), abs=1e-9)
    assert got[1, 1] == pytest.approx(m3x.ridge_predictivity(X, Ys[1], Xe, Yes[1], alpha=0.1), abs=1e-9)
    with pytest.raises(ValueError):
        m3x.ridge_predictivity(X, Ys[0][:-1], Xe, Yes[0], alpha=0.1)


def test_eval_keep_mask_uses_the_training_median():
    train = np.ones((9, 4))
    ev = np.ones((3, 4)) * np.array([[1.0], [4.9], [5.1]])
    np.testing.assert_array_equal(m3x.eval_keep_mask(train, ev), [True, True, False])


def _toy_facts():
    rows = []
    for rel, n in (("r1", 12), ("r2", 6)):
        for i in range(n):
            split = ("train", "val", "test")[i % 3]
            rows.append({"fact_id": f"{rel}::s{i}", "relation": rel, "subject": f"s{i}", "object": f"{rel}_o{i % 4}",
                         "prompt": f"The {rel} of s{i} is", "subj_start": 8 + len(rel), "subj_end": 8 + len(rel) + len(f"s{i}"),
                         "split": split, "source": "lre", "primary": True})
    rows.append({"fact_id": "x::e", "relation": "x", "subject": "e", "object": "o", "prompt": "e is", "subj_start": 0, "subj_end": 1,
                 "split": "val", "source": "lre", "primary": False})
    return pd.DataFrame(rows)


def test_donor_only_facts():
    f = _toy_facts()
    donor = set(f["fact_id"]) - {"r1::s1"}
    recipient = {"r1::s0", "r1::s3", "r1::s4", "r1::s5", "r1::s8", "r2::s1", "r2::s2", "r2::s0", "x::e"}
    d = m3x.donor_only_facts(f, donor, recipient)
    assert not set(d["fact_id"]) & recipient                       # no recipient-recalled fact
    assert set(d["fact_id"]) <= donor and d["primary"].all()       # donor recalls each; primary only
    assert set(d["split"]) <= {"val", "test"}                      # validation and test
    assert "r1::s1" not in set(d["fact_id"]) and "x::e" not in set(d["fact_id"])
    assert list(d.index) == list(range(len(d)))
    want = [x for x in f["fact_id"] if x in donor and x not in recipient and x.split("::")[0] != "x"
            and f.set_index("fact_id").loc[x, "split"] != "train"]
    assert d["fact_id"].tolist() == want


def test_cross_pairing():
    f = _toy_facts()
    f = f[f["primary"]]
    rec_ids = {"r1::s4", "r1::s5", "r1::s8", "r1::s1", "r2::s1"}
    rec = f[f["fact_id"].isin(rec_ids)].reset_index(drop=True)
    don = f[~f["fact_id"].isin(rec_ids) & (f["split"] != "train")].reset_index(drop=True)
    pairs, skipped = m3x.cross_pairing(don, rec, seed=0)
    assert pairs == m3x.cross_pairing(don, rec, seed=0)[0]         # deterministic under the seed
    assert sorted([d for d, _ in pairs] + skipped) == list(range(len(don)))  # every donor-only fact is paired or counted
    assert pairs and skipped
    for d, r in pairs:
        a, b = don.iloc[d], rec.iloc[r]
        assert a["relation"] == b["relation"] and a["split"] == b["split"] and a["object"] != b["object"]
    for d in skipped:
        a = don.iloc[d]
        assert not ((rec["relation"] == a["relation"]) & (rec["split"] == a["split"]) & (rec["object"] != a["object"])).any()
    other = [m3x.cross_pairing(don, rec, seed=s)[0] for s in range(1, 6)]
    assert all(sorted(d for d, _ in o) == sorted(d for d, _ in pairs) for o in other)  # the seed changes partners only


def test_cross_chance_rate():
    don = pd.DataFrame({"relation": ["r", "r", "q"], "object": ["a", "z", "b"]})
    shared = pd.DataFrame({"relation": ["r", "r", "r", "r", "q", "q"], "object": ["a", "a", "b", "c", "b", "c"]})
    out = m3x.cross_chance_rate(don, shared)
    assert out["rate"] == pytest.approx((2 / 4 + 0 + 1 / 2) / 3) and out["n"] == 3


def test_few_shot_prompt_format_and_rules():
    f = _toy_facts()
    pool = f[f["fact_id"] != "r1::s9"]            # the recipient's recalled facts (any split; only training ones may be used)
    q = f[f["fact_id"] == "r1::s1"].iloc[0]       # a validation fact with answer r1_o1
    out = m3x.few_shot_prompt(q, pool, seed=0, index=17)
    ex = f.set_index("fact_id").loc[out["example_fact_ids"]]
    assert len(ex) == 3 and len(set(out["example_fact_ids"])) == 3
    assert out["prompt"] == "".join(f"{p} {o}\n" for p, o in zip(ex["prompt"], ex["object"])) + q["prompt"]
    assert q["fact_id"] not in out["example_fact_ids"]
    assert (ex["object"] != q["object"]).all() and (ex["split"] == "train").all() and (ex["relation"] == "r1").all()
    assert "r1::s9" not in out["example_fact_ids"]
    assert out == m3x.few_shot_prompt(q, pool, seed=0, index=17)
    drawn = {tuple(m3x.few_shot_prompt(q, pool, seed=0, index=i)["example_fact_ids"]) for i in range(20)}
    assert len(drawn) > 1                          # the fact's index enters the seed
    # a training query never serves as its own example
    qt = f[f["fact_id"] == "r1::s0"].iloc[0]
    assert all(qt["fact_id"] not in m3x.few_shot_prompt(qt, f, seed=0, index=i)["example_fact_ids"] for i in range(20))
    # fewer than three eligible examples: no prompt (the caller counts the skip)
    q2 = f[f["fact_id"] == "r2::s1"].iloc[0]       # r2 has two training facts
    assert m3x.few_shot_prompt(q2, pool, seed=0, index=0) is None


def test_lre_paraphrase_template():
    assert m3x.lre_paraphrase_template(["{}'s mother is named", "Name of mother of {} is"], "{}'s mother is named") == "Name of mother of {} is"
    assert m3x.lre_paraphrase_template(["A {} b", "C {} d"], "E {} f") == "A {} b"
    assert m3x.lre_paraphrase_template(["A {} b"], "A {} b") is None


def _cf(case_id, pid, subject, paraphrases):
    return {"case_id": case_id, "requested_rewrite": {"prompt": "{} is in", "relation_id": pid, "subject": subject,
                                                      "target_true": {"str": "X"}}, "paraphrase_prompts": paraphrases}


def test_paraphrase_prompt_for_lre_and_counterfact_facts():
    lre = {"rel": {"prompt_templates": ["The capital of {} is"], "prompt_templates_zs": ["The capital of {} is", "{}'s capital is the city of"]}}
    recs = [_cf(9, "P1", "Rome", ["later record. Rome lies in"]), _cf(3, "P1", "Rome", ["Blah. Rome is located in", "second"]),
            _cf(4, "P2", "Rome", ["other relation Rome"]), _cf(5, "P1", "Oslo", []), _cf(6, "P1", "Bern", ["no subject here, in"])]
    idx = m3x.counterfact_index(recs, {"P1": "cf_a", "P2": "cf_b"})
    assert idx[("cf_a", "Rome")]["case_id"] == 3 and idx[("cf_b", "Rome")]["case_id"] == 4  # first record by case_id per relation and subject
    fact = {"fact_id": "rel::France", "relation": "rel", "subject": "France", "prompt": "The capital of France is", "source": "lre"}
    out = m3x.paraphrase_prompt(fact, lre, idx)
    assert out["prompt"] == "France's capital is the city of" and "France" in out["prompt"] and out["skip_reason"] is None
    assert out["prompt"][out["subj_start"]:out["subj_end"]] == "France"
    cf = {"fact_id": "cf_a::Rome", "relation": "cf_a", "subject": "Rome", "prompt": "Rome is in", "source": "counterfact"}
    out = m3x.paraphrase_prompt(cf, lre, idx)
    assert out["prompt"] == "Blah. Rome is located in" and out["case_id"] == 3 and "Rome" in out["prompt"]
    for subject in ("Oslo", "Bern"):
        out = m3x.paraphrase_prompt({**cf, "fact_id": f"cf_a::{subject}", "subject": subject}, lre, idx)
        assert out["prompt"] is None and out["skip_reason"]
    with pytest.raises(KeyError):
        m3x.paraphrase_prompt({**cf, "subject": "Nowhere"}, lre, idx)
    with pytest.raises(ValueError):  # an LRE prompt that none of the relation's templates produces
        m3x.paraphrase_prompt({**fact, "prompt": "France: capital?"}, lre, idx)


def test_every_primary_lre_relation_has_a_zero_shot_paraphrase():
    import json
    import os

    import yaml

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rel_dir = os.path.join(root, "data", "relations_repo", "data", "factual")
    if not os.path.isdir(rel_dir):
        pytest.skip("run scripts/00_download_data.sh first")
    with open(os.path.join(root, "configs", "relations.yaml")) as f:
        cfg = yaml.safe_load(f)
    for name in cfg["primary"]:
        with open(os.path.join(rel_dir, f"{name}.json"), encoding="utf-8") as f:
            rel = json.load(f)
        own = rel["prompt_templates"][cfg["template_index"]]
        t = m3x.lre_paraphrase_template(rel["prompt_templates_zs"], own)
        assert t is not None and t != own and t.count("{}") == 1
        prompt, s, e = build_prompt(own, "Some Subject")
        out = m3x.paraphrase_prompt({"fact_id": f"{name}::Some Subject", "relation": name, "subject": "Some Subject", "prompt": prompt, "source": "lre"},
                                    {name: rel}, {})
        assert "Some Subject" in out["prompt"] and out["prompt"] != prompt


def test_ranking_candidates():
    answers = [f"a{i}" for i in range(120)] + ["a3", "a7"]
    c = m3x.ranking_candidates("a7", answers, seed=0)
    assert "a7" in c and len(c) == 50 and len(set(c)) == 50 and set(c) <= set(answers)
    assert c == m3x.ranking_candidates("a7", answers, seed=0) and c != m3x.ranking_candidates("a7", answers, seed=1)
    # the same seeded order of the relation's answers serves every fact: two facts differ by at most the correct answers
    c2 = m3x.ranking_candidates("a8", answers, seed=0)
    assert len(set(c) ^ set(c2)) <= 4
    few = m3x.ranking_candidates("b", ["a", "b", "c", "b"], seed=0)
    assert sorted(few) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        m3x.ranking_candidates("zz", ["a", "b"], seed=0)


class _ToyTok:
    """Words -> ids; "is" + " X" merges into one token for X = "merge" (a prompt that is not a prefix)."""
    vocab = {"the": 1, "cap": 2, "is": 3, "paris": 4, "rome": 5, "new": 6, "york": 7, "ismerge": 8}

    def __call__(self, text):
        words = text.lower().replace("is merge", "ismerge").split()
        return {"input_ids": [self.vocab[w] for w in words]}


def test_candidate_ids_flags_a_prompt_that_is_not_a_prefix():
    tok = _ToyTok()
    ids, n, flagged = m3x.candidate_ids(tok, "the cap is", "New York")
    assert ids == [1, 2, 3, 6, 7] and n == 3 and not flagged
    _, _, flagged = m3x.candidate_ids(tok, "the cap is", "merge")
    assert flagged


def test_score_continuations_equals_a_manual_sum_of_token_log_probabilities():
    import torch

    V = 9
    table = torch.randn(V, V, generator=torch.Generator().manual_seed(0), dtype=torch.float64)  # logits of the next token given the current one

    def forward(input_ids, attention_mask):
        return table[input_ids]

    seqs = [[1, 2, 3, 6, 7], [1, 2, 3, 4], [2, 3, 5]]
    n_prompt = [3, 3, 2]
    got = m3x.score_continuations(forward, seqs, n_prompt, pad_id=0, batch_size=2)
    logp = torch.log_softmax(table, dim=-1)
    want = [float(sum(logp[s[t - 1], s[t]] for t in range(n, len(s)))) for s, n in zip(seqs, n_prompt)]
    np.testing.assert_allclose(got, want, atol=1e-10)
    np.testing.assert_allclose(m3x.score_continuations(forward, seqs, n_prompt, pad_id=0, batch_size=8), want, atol=1e-10)
    with pytest.raises(ValueError):
        m3x.score_continuations(forward, [[1, 2]], [2], pad_id=0, batch_size=2)  # nothing after the prompt


def test_rank_of_correct_is_strict():
    assert m3x.rank_of_correct(-1.0, [-2.0, -3.0]) == 1
    assert m3x.rank_of_correct(-2.0, [-2.0, -3.0]) == 2   # a tie is not "strictly the highest"
    assert m3x.rank_of_correct(-5.0, [-2.0, -3.0]) == 3


def test_stored_split_partitions_the_facts():
    c = pd.DataFrame({"fact_id": list("abcde"), "pass_a": [True, False, False, False, True], "pass_b": [False, False, True, False, True],
                      "pass_c": [False, False, False, False, True]})
    out = m3x.stored_split(c)
    stored, not_stored = set(out[out["stored"]]["fact_id"]), set(out[~out["stored"]]["fact_id"])
    assert stored == {"a", "c", "e"} and not_stored == {"b", "d"}
    assert not stored & not_stored and stored | not_stored == set(c["fact_id"])
    assert out.set_index("fact_id")["checks_passed"].to_dict() == {"a": "a", "b": "", "c": "b", "d": "", "e": "a+b+c"}
    with pytest.raises(ValueError):
        m3x.stored_split(pd.concat([c, c.iloc[:1]]))
    with pytest.raises(ValueError):
        m3x.stored_split(c.assign(pass_b=[None] * 5))


def test_row_peak_depth():
    assert m3x.row_peak_depth([0, 2, 4, 6], [0.1, 0.5, 0.46, 0.2], n_layers=8) == pytest.approx(((2 + 1) / 8 + (4 + 1) / 8) / 2)
    assert np.isnan(m3x.row_peak_depth([0, 2], [0.0, 0.0], n_layers=8))


def test_answer_verdict():
    assert m3x.answer_verdict(30.0, 12.0, 2.0, diff_lo=4.0) == "answer carried"
    assert m3x.answer_verdict(30.0, 12.0, 2.0, diff_lo=0.0) == "mixed"       # the paired CI must lie above zero
    assert m3x.answer_verdict(30.0, 2.0, 22.0, diff_lo=9.0) == "mixed"       # 8 points over the best control
    assert m3x.answer_verdict(14.9, 2.0, 10.0, diff_lo=9.0) == "address only"
    assert m3x.answer_verdict(15.0, 2.0, 10.0, diff_lo=9.0) == "mixed"       # exactly 5: not "less than 5"
    assert m3x.answer_verdict(20.0, 2.0, 10.0, diff_lo=9.0) == "answer carried"  # exactly 10


def test_q1_reading():
    assert m3x.q1_reading([0.8, 0.75, 0.7, 0.9], [0.1, 0.1, 0.1, 0.5], [0.2, 0.2, 0.2, 0.2])["reading"] == "direction suffices"
    assert m3x.q1_reading([0.3, 0.35, 0.5, 0.2], [0.1, 0.1, 0.1, 0.1], [0.2] * 4)["reading"] == "geometry misses even with direction"
    assert m3x.q1_reading([0.8, 0.9, 0.9, 0.9], [0.3, 0.3, 0.3, 0.1], [0.2] * 4)["reading"] == "geometry misses even with direction"
    assert m3x.q1_reading([0.8, 0.9, 0.9, 0.9], [0.3, 0.3, 0.1, 0.1], [0.2] * 4)["reading"] == "partial"
    assert m3x.q1_reading([0.5, 0.5, 0.5, 0.5], [0.1] * 4, [0.2] * 4)["reading"] == "partial"
    out = m3x.q1_reading([0.8, 0.9, 0.9, 0.9], [0.1, 0.1, 0.1, float("nan")], [0.2] * 4)  # an undefined miss counts on neither side
    assert out["reading"] == "direction suffices" and out["n_miss_undefined"] == 1 and out["n_miss_below_half_D"] == 3


def test_q2_reading():
    A, B, M = "answer carried", "address only", "mixed"
    assert m3x.q2_reading([A, A, A, M], [20.0] * 4)["reading"] == "answer"
    assert m3x.q2_reading([B, B, B, M], [20.0, 12.0, 11.0, 3.0])["reading"] == "address"
    assert m3x.q2_reading([B, B, B, M], [20.0, 9.0, 8.0, 3.0])["reading"] == "mixed"   # stored facts do not transfer in the median pair
    assert m3x.q2_reading([A, A, B, M], [20.0] * 4)["reading"] == "mixed"
    assert m3x.q2_reading([], [20.0])["reading"] == "undefined (no evaluable pair)"
