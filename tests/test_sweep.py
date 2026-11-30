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
