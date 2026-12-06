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
