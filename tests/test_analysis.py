import numpy as np
import pandas as pd
import pytest

from rul.analysis import (
    between_engine_share,
    degradation_onset,
    end_of_life_signature,
    hinge_fit,
    life_fraction_observed,
    monotonicity,
    prognosability,
    residual_autocorr,
    sensor_quality,
    trendability,
)
from rul.conditions import OperatingRegimes, variance_explained_by_regime
from rul.data import SENSOR_COLS, SETTING_COLS


def fleet(n_units=12, seed=0, onset_before_failure=60, offset_sd=1.0):
    """Engines with a per-engine offset, white noise, and wear that starts
    `onset_before_failure` cycles before the end ("good"); "flat" is pure noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_units + 1):
        life = int(rng.integers(150, 250))
        t = np.arange(1, life + 1)
        wear = np.maximum(0, t - (life - onset_before_failure)) * 0.05
        rows.append(pd.DataFrame({"unit": u, "cycle": t,
                                  "good": rng.normal(0, offset_sd) + wear + rng.normal(0, 0.1, life),
                                  "flat": rng.normal(0, 1, life)}))
    return pd.concat(rows, ignore_index=True)


def test_quality_criteria_rank_degrading_sensor_above_noise():
    q = sensor_quality(fleet(), ["good", "flat"])
    assert q.index[0] == "good"
    for crit in ("monotonicity", "trendability", "prognosability"):
        assert q.loc["good", crit] > q.loc["flat", crit]


def test_criteria_on_ideal_signals():
    df = pd.DataFrame({"unit": np.repeat([1, 2], 50), "cycle": np.tile(np.arange(1, 51), 2),
                       "x": np.tile(np.arange(50.0), 2)})
    assert monotonicity(df, "x", span=None) == 1
    assert trendability(df, "x", span=None) == pytest.approx(1)
    assert prognosability(df, "x") == 1          # identical end values


def test_hinge_fit_recovers_onset():
    t = np.arange(1, 201)
    y = 3 + 0.2 * np.maximum(0, t - 120) + np.random.default_rng(0).normal(0, 0.05, 200)
    f = hinge_fit(t, y)
    assert abs(f["onset"] - 120) <= 3 and f["slope"] == pytest.approx(0.2, abs=0.02)


def test_degradation_onset_in_cycles_before_failure():
    res = degradation_onset(fleet(onset_before_failure=60, offset_sd=0.0), "good")
    assert res.onset_before_failure.median() == pytest.approx(60, abs=5)


def test_between_engine_share_and_white_noise():
    df = fleet(offset_sd=1.0)
    assert between_engine_share(df, ["good"])["good"] > 0.9   # offsets dominate the healthy phase
    assert abs(residual_autocorr(df, ["flat"])["flat"]) < 0.1


def test_life_fraction_and_signature():
    test = pd.DataFrame({"unit": [1, 1, 2, 2, 2], "cycle": [1, 2, 1, 2, 3]})
    frac = life_fraction_observed(test, np.array([2.0, 3.0]))
    assert list(frac) == [0.5, 0.5]
    sig = end_of_life_signature(fleet(offset_sd=0.0), ["good"], first=30, last=10)
    assert (sig["good"] > 1).all()


def test_regimes_remove_operating_condition_offsets():
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0, 100], [20, 0.7, 100], [42, 0.84, 60]])
    regime = rng.integers(0, 3, 3000)
    df = pd.DataFrame(centres[regime] + rng.normal(0, 0.001, (3000, 3)), columns=SETTING_COLS)
    df["unit"], df["cycle"] = 1, np.arange(3000)
    for i, s in enumerate(SENSOR_COLS):
        df[s] = 100 * regime * (i + 1) + rng.normal(0, 1, 3000)

    reg = OperatingRegimes(k=3).fit(df)
    labels = reg.predict(df)
    assert len(set(zip(labels, regime, strict=True))) == 3            # one-to-one with true regimes
    assert variance_explained_by_regime(df, labels, ["s_2"])["s_2"] > 0.99
    out = reg.normalise(df)
    assert abs(out["s_2"].mean()) < 1e-6 and out["s_2"].std() == pytest.approx(1, abs=0.01)
