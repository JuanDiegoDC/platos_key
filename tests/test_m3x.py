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
