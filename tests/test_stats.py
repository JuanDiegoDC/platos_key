import numpy as np
import pytest

from pkt.stats import bootstrap_ci


def test_bootstrap_ci_brackets_mean_and_is_deterministic():
    x = np.array([1] * 40 + [0] * 60, dtype=bool)
    ci = bootstrap_ci(x, n_boot=1000, seed=0)
    assert ci["mean"] == pytest.approx(0.4)
    assert ci["lo"] < 0.4 < ci["hi"]
    assert 0.28 < ci["lo"] < 0.36 and 0.44 < ci["hi"] < 0.52
    assert ci == bootstrap_ci(x, n_boot=1000, seed=0)
    assert ci["n"] == 100


def test_bootstrap_ci_degenerate_and_empty():
    assert bootstrap_ci(np.ones(10, dtype=bool), n_boot=100, seed=0)["lo"] == 1.0
    with pytest.raises(ValueError):
        bootstrap_ci(np.zeros(0, dtype=bool), n_boot=100, seed=0)
