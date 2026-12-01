import matplotlib
import numpy as np
import pandas as pd
import pytest

from rul.stats import average_ranks, cliques, friedman, holm, pairwise_wilcoxon, plot_critical_difference

matplotlib.use("Agg")


def scores(n_blocks=20, seed=0):
    """A clearly best, B and C tied, D clearly worst."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(10, 20, n_blocks)
    return pd.DataFrame({"A": base - 2 + rng.normal(0, 0.3, n_blocks),
                         "B": base + rng.normal(0, 0.3, n_blocks),
                         "C": base + rng.normal(0, 0.3, n_blocks),
                         "D": base + 3 + rng.normal(0, 0.3, n_blocks)})


def test_average_ranks_order_and_sum():
    r = average_ranks(scores())
    assert list(r.index[[0, -1]]) == ["A", "D"]
    assert r.sum() == pytest.approx(1 + 2 + 3 + 4)


def test_friedman_detects_differences_and_not_noise():
    assert friedman(scores())["p_value"] < 1e-6
    rng = np.random.default_rng(1)
    noise = pd.DataFrame(rng.normal(size=(20, 4)), columns=list("ABCD"))
    assert friedman(noise)["p_value"] > 0.05


def test_holm_matches_hand_computation():
    # sorted p: 0.01*3=0.03, 0.02*2=0.04, 0.04*1=0.04 (monotone)
    assert np.allclose(holm([0.04, 0.01, 0.02]), [0.04, 0.03, 0.04])
    assert holm([0.9, 0.8]).max() <= 1


def test_cliques_join_only_tied_models():
    s = scores()
    r = average_ranks(s)
    pw = pairwise_wilcoxon(s)
    assert not pw.set_index(["a", "b"]).loc[("B", "C"), "significant"]
    assert pw.set_index(["a", "b"]).loc[("A", "D"), "significant"]
    assert [set(g) for g in cliques(r, pw)] == [{"B", "C"}]
    plot_critical_difference(r, cliques(r, pw))
