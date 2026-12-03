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


def test_flip_share():
    from pkt.stats import flip_share

    a = np.array([True, True, False, False])
    b = np.array([True, False, False, True])
    r = flip_share(a, b)
    assert r["n_flipped"] == 2 and r["flip_share"] == 0.5 and r["n"] == 4
    with pytest.raises(ValueError):
        flip_share(a, b[:3])


def test_spearman_known_values_and_ties():
    from pkt.stats import spearman

    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    # ties use average ranks: x ranks 1,2.5,2.5,4 ; y ranks 1,2,3,4 -> Pearson of ranks
    rx, ry = np.array([1, 2.5, 2.5, 4]), np.array([1, 2, 3, 4])
    assert spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(np.corrcoef(rx, ry)[0, 1])


def test_spearman_constant_input_is_nan_and_length_checked():
    from pkt.stats import spearman

    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))
    with pytest.raises(ValueError):
        spearman([1, 2], [1, 2, 3])
