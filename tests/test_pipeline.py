"""pkt.pipeline: analysis steps must reuse the sweep's Procrustes completion (DEVIATIONS.md 2026-12-03)."""
from __future__ import annotations

import numpy as np
import pytest

from pkt.maps import SpanFactor, fit_procrustes_factored
from pkt.pipeline import fit_map, sweep_completion


def test_sweep_completion_returns_the_sweeps_seed_and_checks_the_device():
    sweep = {"summary": {"completion_seed": 0, "device": "cuda"}}
    assert sweep_completion(sweep, "cuda") == 0
    with pytest.raises(ValueError):
        sweep_completion(sweep, "cpu")  # a different device would give a different completion


def test_sweep_completion_is_none_for_runs_without_an_explicit_completion():
    assert sweep_completion({"summary": {"device": "cuda"}}, "cpu") is None


def test_fit_map_uses_the_completion_seed():
    rng = np.random.default_rng(0)
    K_A, K_B = rng.standard_normal((20, 40)), rng.standard_normal((20, 50))
    want = fit_procrustes_factored(SpanFactor(K_A, "cpu"), SpanFactor(K_B, "cpu"), completion_seed=0)
    np.testing.assert_allclose(fit_map(K_A, K_B, "span", "cpu", 0).W, want.W, atol=1e-12)
    assert np.abs(fit_map(K_A, K_B, "span", "cpu").W - want.W).max() > 1e-3
