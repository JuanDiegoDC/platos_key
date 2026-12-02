"""Layer grid, donor/recipient pairing, validation selection, depth fractions, pair-count report."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pkt.evaluate import (
    depth_fraction,
    layer_grid,
    make_pairing,
    pair_count_report,
    select_best_cell,
)


def test_layer_grid_rules():
    assert layer_grid(28) == list(range(0, 19))  # (ℓ+1)/28 <= 0.70 -> ℓ <= 18
    assert layer_grid(40) == list(range(0, 27, 2))  # every second layer, (ℓ+1)/40 <= 0.70 -> ℓ <= 26
    assert layer_grid(32) == list(range(0, 22, 2))
    assert layer_grid(16) == list(range(0, 11))


def test_depth_fraction():
    assert depth_fraction(27, 28) == pytest.approx(1.0)
    assert depth_fraction(0, 28) == pytest.approx(1 / 28)


def _facts():
    rows = []
    for r, answers in [("rel1", list("ABCDEFGH")), ("rel2", list("AAAAB"))]:
        for i, a in enumerate(answers):
            rows.append({"fact_id": f"{r}::s{i}", "relation": r, "subject": f"s{i}", "object": a, "split": "val"})
    return pd.DataFrame(rows)


def test_pairing_same_relation_different_answer_deterministic():
    df = _facts()
    pairs = make_pairing(df, seed=0)
    assert len(pairs) == len(df)  # every donor appears once
    for d, r in pairs:
        assert df.relation[d] == df.relation[r]
        assert df.object[d] != df.object[r]
        assert d != r
    assert pairs == make_pairing(df, seed=0)
    assert pairs != make_pairing(df, seed=1)


def test_pairing_skips_donor_without_partner():
    df = pd.DataFrame(
        [
            {"fact_id": "r::a", "relation": "r", "subject": "a", "object": "X", "split": "val"},
            {"fact_id": "r::b", "relation": "r", "subject": "b", "object": "X", "split": "val"},
            {"fact_id": "q::c", "relation": "q", "subject": "c", "object": "Y", "split": "val"},
            {"fact_id": "q::d", "relation": "q", "subject": "d", "object": "Z", "split": "val"},
        ]
    )
    pairs = make_pairing(df, seed=0)
    assert sorted(d for d, _ in pairs) == [2, 3]


def test_pairing_refuses_mixed_splits():
    df = _facts()
    df.loc[0, "split"] = "test"
    with pytest.raises(ValueError):
        make_pairing(df, seed=0)


def test_select_best_cell_argmax_with_lowest_layer_tiebreak():
    grid = pd.DataFrame(
        {"layer_A": [0, 0, 4, 4, 8], "layer_B": [0, 4, 0, 4, 8], "acc": [0.1, 0.5, 0.5, 0.2, 0.5]}
    )
    assert select_best_cell(grid) == (0, 4)


def _recall(model: str, recalled_ids: set[str], facts: pd.DataFrame) -> pd.DataFrame:
    df = facts.copy()
    df["recalled"] = df["fact_id"].isin(recalled_ids)
    return df


def test_pair_count_report_flags_small_pairs():
    rng = np.random.default_rng(0)
    n = 2000
    facts = pd.DataFrame(
        {
            "fact_id": [f"r{i % 3}::s{i}" for i in range(n)],
            "relation": [f"r{i % 3}" for i in range(n)],
            "subject": [f"s{i}" for i in range(n)],
            "object": ["o"] * n,
            "split": rng.choice(["train", "val", "test"], size=n, p=[0.6, 0.2, 0.2]),
            "source": "lre",
            "primary": True,
        }
    )
    ids = facts["fact_id"].tolist()
    a = set(ids[:1800])
    b = set(ids[200:2000])
    c = set(ids[:400])
    recalls = {"A": _recall("A", a, facts), "B": _recall("B", b, facts), "C": _recall("C", c, facts)}
    rep = pair_count_report(recalls, facts, min_shared=1500, min_test=200)
    assert set(rep["per_model"]) == {"A", "B", "C"}
    assert rep["per_model"]["A"]["n_recalled"] == 1800
    ab = rep["pairs"]["A|B"]
    assert ab["n_shared"] == 1600
    assert ab["flags"] == []
    assert set(ab["per_split"]) == {"train", "val", "test"}
    assert sum(ab["per_split"].values()) == 1600
    assert set(ab["per_relation"]) == {"r0", "r1", "r2"}
    ac = rep["pairs"]["A|C"]
    assert ac["n_shared"] == 400
    assert "shared<1500" in ac["flags"] and "test<200" in ac["flags"]
    assert "A|B" in rep["pairs"] and "B|A" not in rep["pairs"]  # unordered: counts are symmetric


def _mixed_facts() -> pd.DataFrame:
    """Two primary relations (one per source) and one exploratory relation, all in the test split."""
    rows = []
    for i, o in enumerate(["X", "X", "Y", "Z"]):
        rows.append({"fact_id": f"p1::a{i}", "relation": "p1", "subject": f"a{i}", "object": o, "split": "test",
                     "source": "lre", "primary": True})
    for i, o in enumerate(["U", "V"]):
        rows.append({"fact_id": f"cf_p2::b{i}", "relation": "cf_p2", "subject": f"b{i}", "object": o, "split": "test",
                     "source": "counterfact", "primary": True})
    for i in range(3):
        rows.append({"fact_id": f"x::c{i}", "relation": "x", "subject": f"c{i}", "object": "W", "split": "test",
                     "source": "lre", "primary": False})
    return pd.DataFrame(rows)


def test_pair_count_report_counts_primary_only_and_reports_sources_and_chance():
    facts = _mixed_facts()
    everything = set(facts["fact_id"])
    rep = pair_count_report({"A": _recall("A", everything, facts), "B": _recall("B", everything, facts)}, facts,
                            min_shared=1, min_test=1)
    assert rep["n_facts"] == 6 and rep["n_facts_exploratory"] == 3
    pm = rep["per_model"]["A"]
    assert pm["n_recalled"] == 6
    assert pm["per_source"] == {"counterfact": {"n": 2, "recalled": 2}, "lre": {"n": 4, "recalled": 4}}
    assert pm["n_recalled_exploratory"] == 3
    ab = rep["pairs"]["A|B"]
    assert ab["n_shared"] == 6 and ab["n_shared_exploratory"] == 3
    assert ab["per_source"] == {"counterfact": 2, "lre": 4}
    # pooled over the test answers X, X, Y, Z, U, V: (2/6)^2 + 4 * (1/6)^2
    assert ab["test_chance_hit_rate"] == pytest.approx(4 / 36 + 4 / 36)
    # within relation, weighted by facts: p1 has X,X,Y,Z -> 0.25+0.0625*2 = 0.375; cf_p2 has U,V -> 0.5
    assert ab["test_chance_hit_rate_within_relation"] == pytest.approx((4 * 0.375 + 2 * 0.5) / 6)


def test_pair_count_report_requires_primary_and_source_columns():
    facts = _mixed_facts().drop(columns=["primary"])
    with pytest.raises(KeyError):
        pair_count_report({"A": _recall("A", set(), facts)}, facts)


def test_pair_data_loads_primary_facts_only(tmp_path):
    from pkt.evaluate import PairData

    facts = _mixed_facts()
    facts_path = tmp_path / "facts.parquet"
    facts.to_parquet(facts_path, index=False)
    for model, d in (("mA", 4), ("mB", 6)):
        for rel, sub in facts.groupby("relation"):
            out = tmp_path / "cache" / model
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / f"{rel}.npy", np.zeros((len(sub), 3, d), dtype=np.float16))
            sub[["fact_id"]].assign(row=range(len(sub))).to_parquet(out / f"{rel}.index.parquet", index=False)
    pair = PairData(str(tmp_path / "cache"), "mA", "mB", str(facts_path))
    assert set(pair.table["relation"]) == {"p1", "cf_p2"}
    assert len(pair.table) == 6
    pair_all = PairData(str(tmp_path / "cache"), "mA", "mB", str(facts_path), primary_only=False)
    assert len(pair_all.table) == 9


def test_same_relation_chance_rate_without_replacement():
    from pkt.evaluate import same_relation_chance_rate

    # relation r1 (all splits): answers X, X, X, Y -> sum c(c-1)/(n(n-1)) = 3*2/12 = 0.5
    # relation r2: answers U, V, V -> 2*1/6 = 1/3
    # test set: 3 facts of r1 and 1 of r2 -> weighted (3*0.5 + 1*(1/3)) / 4
    table = pd.DataFrame({
        "relation": ["r1", "r1", "r1", "r1", "r2", "r2", "r2"],
        "object": ["X", "X", "X", "Y", "U", "V", "V"],
        "split": ["test", "train", "test", "test", "val", "test", "train"],
    })
    out = same_relation_chance_rate(table)
    assert out["rate"] == pytest.approx((3 * 0.5 + 1 / 3) / 4)
    assert out["per_relation"]["r1"] == {"n_all_splits": 4, "n_test": 3, "rate": pytest.approx(0.5)}
    assert out["n_test_excluded_singleton_relation"] == 0


def test_same_relation_chance_rate_singleton_relation_is_excluded_and_counted():
    from pkt.evaluate import same_relation_chance_rate

    # r2 has one shared fact: no other fact of the relation exists, so it has no rate and no recipient
    table = pd.DataFrame({"relation": ["r1", "r1", "r2"], "object": ["X", "Y", "Z"], "split": ["test", "test", "test"]})
    out = same_relation_chance_rate(table)
    assert out["rate"] == pytest.approx(0.0)
    assert out["n_test_excluded_singleton_relation"] == 1


def test_same_relation_chance_rate_requires_test_facts():
    from pkt.evaluate import same_relation_chance_rate

    with pytest.raises(ValueError):
        same_relation_chance_rate(pd.DataFrame({"relation": ["r"], "object": ["X"], "split": ["train"]}))


def _summary(test_n: int, passes: bool) -> dict:
    return {"n_test_pairs": test_n, "shared_facts": {"train": 1, "val": 1, "test": test_n},
            "gate1": {"transfer_ge_10x_best_control": passes, "transfer_ge_half_self_swap": passes,
                      "layers_in_depth_range": passes, "pass": passes}}


def test_gate1_outcome_counts_pairs_and_reports_exclusion_of_small_pairs():
    from pkt.evaluate import gate1_outcome

    summaries = {"a->b": _summary(250, True), "b->a": _summary(250, False), "a->c": _summary(182, True),
                 "c->a": _summary(182, False), "b->c": _summary(210, False), "c->b": _summary(210, False)}
    out = gate1_outcome(summaries, min_pairs=2, min_test=200)
    assert out["all_pairs"]["n_pass"] == 2 and out["all_pairs"]["n_pairs"] == 6 and out["all_pairs"]["pass"] is True
    assert out["excluding_small"]["excluded"] == ["a->c", "c->a"]
    assert out["excluding_small"]["n_pass"] == 1 and out["excluding_small"]["pass"] is False
    assert out["changes_when_small_excluded"] is True


def test_gate1_outcome_uses_shared_test_facts_not_pairs():
    """The 200 rule counts the pair's shared test facts, not donor-recipient pairings (which can be fewer)."""
    from pkt.evaluate import gate1_outcome

    s = _summary(205, True)
    s["n_test_pairs"] = 198
    out = gate1_outcome({"x->y": s, "y->x": _summary(205, True)}, min_pairs=2, min_test=200)
    assert out["excluding_small"]["excluded"] == []
