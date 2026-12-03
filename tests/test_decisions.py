"""Registration 2 decision rules for P1-P4 (P5 is in test_surfaces.py)."""
from __future__ import annotations

import numpy as np
import pytest

from pkt.decisions import median_pair_diff_ci, p1_decision, p2_decision, p3_decision, p4_decision


def test_p1_both_criteria_on_medians():
    # distances raw (.5,.6,.4) median .5 ; z (.3,.2,.5) median .3 -> shrink .2 >= .1
    # rho raw (.1,.2,.0) median .1 ; z (.4,.3,.5) median .4 -> rise .3 >= .2
    d = p1_decision(dist_raw=[.5, .6, .4], dist_z=[.3, .2, .5], rho_raw=[.1, .2, .0], rho_z=[.4, .3, .5])
    assert d["support"] and d["a_distance_shrink"] == pytest.approx(0.2) and d["b_rho_rise"] == pytest.approx(0.3)
    assert not p1_decision([.5, .6, .4], [.45, .55, .35], [.1, .2, .0], [.4, .3, .5])["support"]  # shrink .05
    assert not p1_decision([.5, .6, .4], [.3, .2, .5], [.1, .2, .0], [.2, .3, .25])["support"]  # rise .15


def test_p1_thresholds_inclusive():
    assert p1_decision([0.3], [0.2], [0.1], [0.3])["support"]


def test_p2_three_criteria():
    ok = p2_decision(rho_rpa=[.8, .7, .9, .75], rho_mknn_raw=[.3, .45, .5, .1], test_diff=[.01, .04, .05, .2])
    assert ok["a_median_rho_ge_0.70"] and ok["b_share_rho_gap_ge_0.30"] == pytest.approx(0.75)
    assert ok["c_share_within_5_points"] == pytest.approx(0.75) and ok["support"]
    assert not p2_decision([.6, .7, .6, .65], [.3, .4, .2, .1], [0, 0, 0, 0])["support"]  # median .625
    assert not p2_decision([.8, .8, .8, .8], [.6, .6, .3, .3], [0, 0, 0, 0])["support"]  # gap >= .3 in 2/4
    assert not p2_decision([.8, .8, .8, .8], [.3, .3, .3, .3], [.06, .06, 0, 0])["support"]  # within 5 in 2/4


def test_p2_nan_rho_counts_as_failure_not_dropped():
    d = p2_decision([.8, np.nan, .9, .9], [.3, .3, .3, .3], [0, 0, 0, 0])
    assert d["n_pairs"] == 4 and d["n_undefined_rho"] == 1


def test_p3_rule():
    ks = [8, 16, 32, 64, 128, 256]
    good = {k: 0.10 for k in ks}
    bad = {**good, 16: 0.04}
    d = p3_decision([good, good, good, bad], ci_k32=(0.02, 0.2))
    assert d["share_pairs_ge_5_all_k_le_64"] == pytest.approx(0.75) and d["support"]
    assert not p3_decision([good, good, bad, bad], ci_k32=(0.02, 0.2))["support"]
    assert not p3_decision([good] * 4, ci_k32=(-0.01, 0.2))["support"]  # CI includes zero
    assert p3_decision([good] * 4, ci_k32=(-0.2, -0.01))["b_ci_excludes_zero"]  # excludes zero (negative side)


def test_median_pair_diff_ci_paired_resampling():
    rng = np.random.default_rng(0)
    pairs = []
    for _ in range(3):
        a = rng.random(300) < 0.5
        pairs.append((a, a.copy()))  # identical outcomes -> every resample has diff 0
    r = median_pair_diff_ci(pairs, n_boot=200, seed=0)
    assert r["median"] == 0 and r["lo"] == 0 and r["hi"] == 0
    b = [(np.ones(100, bool), np.zeros(100, bool))] * 3
    r = median_pair_diff_ci(b, n_boot=50, seed=0)
    assert r["median"] == 1 and r["lo"] == 1


def test_p4_rule():
    d = p4_decision(gap=[0.1, 0.2, 0.3, 0.4], mismatch=[0.01, 0.02, 0.03, 0.05])
    assert d["rho"] == pytest.approx(1.0) and d["support"] and d["n_pairs"] == 4
    assert not p4_decision([0.4, 0.3, 0.2, 0.1], [0.01, 0.02, 0.03, 0.05])["support"]
