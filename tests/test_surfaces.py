"""Registration 2 machinery: full-depth grid, peak-region centroid, P5 Δ with bootstrap CI, per-pair replication
criteria, Gate 1b and the included-pairs rule."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pkt.evaluate import gate1b_outcome, included_pairs, layer_grid, replication_criteria
from pkt.surfaces import (
    peak_centroid,
    p5_delta,
    p5_decision,
    role_depths,
    surface_from_outcomes,
)


# ---- full-depth grid ------------------------------------------------------------------------------

def test_full_depth_grid_every_layer_up_to_28_layers():
    assert layer_grid(28, max_depth=1.0) == list(range(28))  # Qwen2.5-7B, Falcon3-7B
    assert layer_grid(16, max_depth=1.0) == list(range(16))


def test_full_depth_grid_every_second_layer_above_28():
    assert layer_grid(32, max_depth=1.0) == list(range(0, 32, 2))  # Mistral-7B
    assert layer_grid(42, max_depth=1.0) == list(range(0, 42, 2))  # Gemma-2-9B
    assert layer_grid(40, max_depth=1.0) == list(range(0, 40, 2))


def test_m1_grid_unchanged():
    assert layer_grid(28) == list(range(19))


# ---- peak region ----------------------------------------------------------------------------------

def _surface(values: dict[tuple[int, int], float]) -> pd.DataFrame:
    return pd.DataFrame([{"layer_A": a, "layer_B": b, "value": v} for (a, b), v in values.items()])


def test_peak_centroid_single_peak_is_that_cell_in_depth_units():
    s = _surface({(0, 0): 0.1, (1, 0): 0.2, (0, 1): 0.3, (1, 1): 1.0, (3, 3): 0.5})
    p = peak_centroid(s, n_layers_A=4, n_layers_B=8)
    assert p["depth_A"] == pytest.approx(2 / 4) and p["depth_B"] == pytest.approx(2 / 8)
    assert p["n_cells"] == 1 and p["max"] == 1.0


def test_peak_centroid_averages_all_cells_at_or_above_90_percent():
    s = _surface({(0, 0): 0.90, (2, 0): 1.0, (2, 2): 0.95, (4, 4): 0.899})
    p = peak_centroid(s, n_layers_A=10, n_layers_B=10)
    # cells (0,0), (2,0), (2,2): depths A (1,3,3)/10, B (1,1,3)/10
    assert p["n_cells"] == 3
    assert p["depth_A"] == pytest.approx(np.mean([0.1, 0.3, 0.3]))
    assert p["depth_B"] == pytest.approx(np.mean([0.1, 0.1, 0.3]))


def test_peak_centroid_threshold_is_inclusive_and_configurable():
    s = _surface({(0, 0): 0.5, (1, 1): 1.0})
    assert peak_centroid(s, 2, 2, frac=0.5)["n_cells"] == 2
    assert peak_centroid(s, 2, 2, frac=0.51)["n_cells"] == 1


def test_peak_centroid_undefined_on_flat_zero_surface():
    s = _surface({(0, 0): 0.0, (1, 1): 0.0})
    p = peak_centroid(s, 2, 2)
    assert np.isnan(p["depth_A"]) and np.isnan(p["depth_B"]) and p["undefined"]


def test_peak_centroid_rejects_nan():
    with pytest.raises(ValueError):
        peak_centroid(_surface({(0, 0): np.nan, (1, 1): 1.0}), 2, 2)


# ---- surfaces from per-fact outcomes -------------------------------------------------------------

def _outcomes():
    # 3 cells x 4 val pairs
    return pd.DataFrame({
        "layer_A": [0] * 4 + [1] * 4 + [2] * 4,
        "layer_B": [0] * 4 + [0] * 4 + [1] * 4,
        "pair_idx": [0, 1, 2, 3] * 3,
        "success": [1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0],
    })


def test_surface_from_outcomes_is_mean_per_cell():
    s = surface_from_outcomes(_outcomes())
    got = {(r.layer_A, r.layer_B): r.value for r in s.itertuples()}
    assert got == {(0, 0): 0.25, (1, 0): 0.75, (2, 1): 0.5}


def test_surface_from_outcomes_rejects_unequal_fact_sets():
    o = _outcomes().iloc[:-1]
    with pytest.raises(ValueError):
        surface_from_outcomes(o)


# ---- P5 ---------------------------------------------------------------------------------------

def _synthetic_outcomes(peak_A: int, peak_B: int, nA: int, nB: int, n_facts: int, seed: int) -> pd.DataFrame:
    """Success probability peaked at (peak_A, peak_B), so the surface peak is near that cell."""
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(nA):
        for b in range(nB):
            p = 0.6 * np.exp(-((a - peak_A) ** 2 + (b - peak_B) ** 2) / 2.0)
            s = rng.random(n_facts) < p
            rows += [{"layer_A": a, "layer_B": b, "pair_idx": i, "success": bool(s[i])} for i in range(n_facts)]
    return pd.DataFrame(rows)


def test_p5_delta_point_estimate_and_ci():
    o = _synthetic_outcomes(peak_A=14, peak_B=5, nA=20, nB=20, n_facts=300, seed=0)
    r = p5_delta(o, n_layers_A=20, n_layers_B=20, n_boot=200, seed=0)
    # donor peak depth ≈ 15/20, recipient ≈ 6/20 -> Δ ≈ 0.45
    assert r["delta"] == pytest.approx(r["donor_peak_depth"] - r["recipient_peak_depth"])
    assert 0.35 < r["delta"] < 0.55
    assert r["lo"] <= r["delta"] <= r["hi"] and r["hi"] - r["lo"] < 0.3
    assert r["n_boot"] == 200 and r["n_facts"] == 300
    # deterministic given the seed
    assert p5_delta(o, 20, 20, n_boot=200, seed=0) == r


def test_p5_bootstrap_resamples_facts_jointly_across_cells():
    """If every cell has the same per-fact outcomes, every bootstrap surface is flat -> Δ is the grid centroid's."""
    rows = []
    succ = [True, False, True, True]
    for a in range(3):
        for b in range(2):
            rows += [{"layer_A": a, "layer_B": b, "pair_idx": i, "success": succ[i]} for i in range(4)]
    r = p5_delta(pd.DataFrame(rows), n_layers_A=3, n_layers_B=2, n_boot=50, seed=1)
    assert r["lo"] == pytest.approx(r["delta"]) and r["hi"] == pytest.approx(r["delta"])


def test_p5_decision_thresholds():
    ok = p5_decision([0.2, 0.3, 0.16, -0.05])  # median 0.18, 3/4 positive
    assert ok["support"] and ok["median_delta"] == pytest.approx(0.18)
    assert not p5_decision([0.2, 0.3, -0.1, -0.05])["support"]  # only 2/4 positive
    assert not p5_decision([0.1, 0.12, 0.14, 0.2])["support"]  # median 0.13 < 0.15
    assert p5_decision([0.15, 0.15, 0.15, 0.15])["support"]  # both thresholds inclusive


def test_role_depths_per_model():
    peaks = {("a", "b"): (0.6, 0.3), ("b", "a"): (0.5, 0.2), ("a", "c"): (0.4, 0.4)}
    r = role_depths(peaks)
    assert r["a"]["mean_donor_depth"] == pytest.approx(0.5) and r["a"]["mean_recipient_depth"] == pytest.approx(0.2)
    assert r["a"]["donor_minus_recipient"] == pytest.approx(0.3)
    assert r["c"]["mean_donor_depth"] is None and r["c"]["donor_minus_recipient"] is None


# ---- replication criteria, Gate 1b and included pairs ----------------------------------------------

def test_replication_criteria():
    assert replication_criteria(0.30, 0.01, 0.55)["pass"]
    assert not replication_criteria(0.0, 0.0, 0.5)["pass"]  # transfer must be above zero
    assert not replication_criteria(0.30, 0.031, 0.55)["pass"]  # < 10x control
    assert replication_criteria(0.30, 0.03, 0.60)["pass"]  # inclusive thresholds
    assert not replication_criteria(0.29, 0.01, 0.60)["pass"]  # < 0.5x self-swap


def _summary(test_n, transfer, control, self_ref):
    return {"shared_facts": {"test": test_n}, "selected": {"test": {"mean": transfer}},
            "best_control_acc": control, "self_swap_reference_test": self_ref}


def test_gate1b_counts_pairs_meeting_criteria():
    good, bad = _summary(250, 0.4, 0.01, 0.6), _summary(250, 0.1, 0.01, 0.6)
    s = {f"p{i}": good for i in range(6)} | {f"q{i}": bad for i in range(6)}
    g = gate1b_outcome(s)
    assert g["n_pairs"] == 12 and g["n_pass"] == 6 and g["pass"]
    s["p0"] = bad
    assert not gate1b_outcome(s)["pass"]


def test_gate1b_requires_all_12_pairs():
    with pytest.raises(ValueError):
        gate1b_outcome({"p": _summary(250, 0.4, 0.01, 0.6)})
    assert gate1b_outcome({"p": _summary(250, 0.4, 0.01, 0.6)}, expected_pairs=1)["pass"] is False  # 1 < 6


def test_included_pairs_need_criteria_and_200_test_facts():
    s = {"a": _summary(250, 0.4, 0.01, 0.6), "b": _summary(199, 0.4, 0.01, 0.6), "c": _summary(400, 0.1, 0.01, 0.6),
         "d": _summary(200, 0.4, 0.01, 0.6)}
    r = included_pairs(s)
    assert r["included"] == ["a", "d"]
    assert r["excluded"] == {"b": ["test<200"], "c": ["criteria"]}


# ---- Milestone 2 run helpers: pair names and the pipeline stop checks --------------------------------------
from pkt.evaluate import milestone2_pair_names, pipeline_stop_reasons  # noqa: E402


def test_milestone2_pair_names_are_the_12_directed_pairs():
    names = milestone2_pair_names()
    assert len(names) == 12 and len(set(names)) == 12
    models = {"qwen2.5-7b", "mistral-7b-v0.3", "gemma-2-9b", "falcon3-7b"}
    for n in names:
        d, r = n.split("__to__")
        assert d in models and r in models and d != r


def _controls(rand_accs):
    return {"random_rotation": {"per_seed": [{"mean": a} for a in rand_accs], "max_acc": max(rand_accs)}}


def test_pipeline_stop_reasons_none_for_a_healthy_pair():
    assert pipeline_stop_reasons(_controls([0.0, 0.01, 0.029, 0.0, 0.0]), {"val_by_layer_B": {"0": 0.0, "4": 0.1, "8": 0.5}}) == []


def test_pipeline_stop_when_random_rotation_reaches_3_percent():
    r = pipeline_stop_reasons(_controls([0.0, 0.03, 0.0, 0.0, 0.0]), {"val_by_layer_B": {"0": 0.5}})
    assert len(r) == 1 and "random-rotation" in r[0]


def test_pipeline_stop_when_self_swap_is_under_10_percent_at_every_layer():
    r = pipeline_stop_reasons(_controls([0.0]), {"val_by_layer_B": {"0": 0.0, "4": 0.099}})
    assert len(r) == 1 and "self-swap" in r[0]
    with pytest.raises(ValueError):
        pipeline_stop_reasons(_controls([0.0]), {"val_by_layer_B": {}})
