import numpy as np
import pytest

from rul.policy import (
    age_outcomes,
    conformal_quantile,
    cp_bins_halfwidth,
    first_crossing,
    normalised_cost,
    oracle_outcomes,
    outcomes,
    weibull_optimal_age,
)


def test_first_crossing_per_engine_and_threshold():
    unit = np.array([1, 1, 1, 1, 1, 2, 2, 2])
    cycle = np.array([30, 31, 32, 33, 34, 30, 31, 32])
    est = np.array([100, 50, 20, 30, 5, 80, 70, 60], float)
    fire = first_crossing(unit, cycle, est, [10, 25, 200, 1])
    assert fire.shape == (1, 4, 2)
    assert fire[0, :, 0].tolist() == [34, 32, 30, np.inf]
    assert fire[0, :, 1].tolist() == [np.inf, np.inf, 30, np.inf]
    # several estimates at once (rows), one threshold
    two = first_crossing(unit, cycle, np.vstack([est, est - 50]), [25])
    assert two[:, 0, 0].tolist() == [32, 31] and two[:, 0, 1].tolist() == [np.inf, 31]


def test_outcomes_respect_the_lead_time():
    life = np.array([40.0, 40.0, 40.0])
    failed, used = outcomes(np.array([30.0, 31.0, np.inf]), life, lead=10)
    assert failed.tolist() == [False, True, True]          # 30 + 10 = 40 is still in time
    assert used.tolist() == [40, 40, 40]
    failed, used = outcomes(np.array([20.0]), np.array([40.0]), lead=10)
    assert not failed[0] and used[0] == 30


def test_normalised_cost_scale():
    life = np.array([100.0, 200.0, 300.0])
    assert normalised_cost(*oracle_outcomes(life), life, ratio=50) == pytest.approx(1.0)
    run_to_failure = (np.ones(3, bool), life)
    assert normalised_cost(*run_to_failure, life, ratio=50) == pytest.approx(50.0)
    # replacing every engine at half its life doubles the replacement rate
    assert normalised_cost(np.zeros(3, bool), life / 2, life, ratio=50) == pytest.approx(2.0)


def test_age_outcomes():
    failed, used = age_outcomes(150, np.array([100.0, 150.0, 200.0]))
    assert failed.tolist() == [True, False, False] and used.tolist() == [100, 150, 150]


def test_weibull_age_moves_earlier_as_failures_get_dearer():
    life = np.random.default_rng(0).weibull(5.0, 500) * 200
    ages = [weibull_optimal_age(life, r) for r in (1, 5, 20, 100)]
    assert ages[0] > life.max()                               # C_f = C_p: never replace early
    assert ages[1] > ages[2] > ages[3]
    assert ages[3] < np.quantile(life, 0.1)


def test_conformal_quantile():
    s = np.arange(1.0, 101.0)                                 # 1 .. 100
    assert conformal_quantile(s, 0.1) == 91                   # ceil(0.9 * 101) = 91
    assert conformal_quantile(np.array([1.0, 2.0]), 0.1) == np.inf


def test_cp_bins_halfwidth_follows_the_band():
    rng = np.random.default_rng(1)
    cal_pred = rng.uniform(0, 150, 5000)
    scores = np.abs(rng.normal(0, np.where(cal_pred < 50, 2.0, 20.0)))
    q = cp_bins_halfwidth(np.array([10.0, 120.0]), cal_pred, scores, np.array([0.5, 0.1]))
    assert q.shape == (2, 2)
    assert q[1, 0] == pytest.approx(2 * 1.645, rel=0.1) and q[1, 1] == pytest.approx(20 * 1.645, rel=0.1)
    assert (q[0] < q[1]).all()                                # larger alpha, smaller margin
    assert np.isinf(cp_bins_halfwidth(np.array([10.0]), np.array([120.0]), np.array([1.0]), 0.1)).all()


def test_decision_bound_and_recommendation():
    from rul.policy import decision_bound, recommend
    assert decision_bound(30.0, 12.0) == 18.0
    assert decision_bound(5.0, 12.0) == 0.0
    assert recommend(10.0, lead=10, horizon=20) == "replace"     # the Phase 5 rule fires at bound <= lead
    assert recommend(10.5, lead=10, horizon=20) == "plan"
    assert recommend(30.0, lead=10, horizon=20) == "plan"
    assert recommend(30.5, lead=10, horizon=20) == "ok"
    # monotone: a larger prediction never gives a more urgent recommendation
    urgency = {"ok": 0, "plan": 1, "replace": 2}
    levels = [urgency[recommend(decision_bound(p, 12.0))] for p in np.linspace(0, 125, 501)]
    assert np.all(np.diff(levels) <= 0)
