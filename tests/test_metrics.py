import numpy as np
import pytest

from rul.metrics import bootstrap_ci, late_share, mae, nasa_score, paired_bootstrap, rmse, rmse_capped


def test_perfect_prediction_scores_zero():
    y = np.array([10.0, 50.0, 100.0])
    assert rmse(y, y) == 0 and mae(y, y) == 0 and nasa_score(y, y) == 0


def test_rmse_value():
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))


def test_nasa_score_penalises_late_predictions_more():
    early = nasa_score([50.0], [40.0])   # predicted 10 cycles too few
    late = nasa_score([50.0], [60.0])    # predicted 10 cycles too many
    assert late > early > 0


def test_rmse_capped_ignores_error_above_cap():
    y = np.array([200.0, 50.0])
    pred = np.array([125.0, 50.0])
    assert rmse_capped(y, pred, cap=125) == 0
    assert rmse(y, pred) > 0


def test_late_share_counts_only_engines_near_failure():
    y = np.array([10.0, 20.0, 100.0, 5.0])
    pred = np.array([15.0, 10.0, 150.0, 5.0])     # late, early, late but far, exact
    assert late_share(y, pred, horizon=30) == pytest.approx(1 / 3)
    assert np.isnan(late_share(np.array([100.0]), np.array([120.0])))


def test_bootstrap_ci_contains_estimate_and_shrinks_with_more_engines():
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 125, 400)
    pred = y + rng.normal(0, 10, 400)
    lo_small, hi_small = bootstrap_ci(y[:50], pred[:50], n_boot=1000)
    lo, hi = bootstrap_ci(y, pred, n_boot=1000)
    assert lo <= rmse(y, pred) <= hi
    assert hi - lo < hi_small - lo_small


def test_paired_bootstrap_detects_the_better_model():
    rng = np.random.default_rng(1)
    y = rng.uniform(0, 125, 200)
    good, bad = y + rng.normal(0, 5, 200), y + rng.normal(0, 15, 200)
    res = paired_bootstrap(y, good, bad, n_boot=1000)
    assert res["diff"] > 0 and res["ci_low"] > 0 and res["share_b_not_worse"] == 0
