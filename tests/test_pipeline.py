import numpy as np
import pandas as pd
import pytest

from rul.cv import cross_val_predict, engine_folds, validation_metrics
from rul.data import SENSOR_COLS, SETTING_COLS
from rul.metrics import cluster_bootstrap_rmse
from rul.models import make_baseline
from rul.pipeline import SELECTED, FeatureConfig, FeaturePipeline, count_regimes

CENTRES = np.array([[0, 0, 100], [20, 0.7, 100], [42, 0.84, 60]])


def fleet(n_units=12, n_regimes=3, seed=0, min_life=40, max_life=90):
    """Engines with regime offsets on every sensor and a wear trend on s_2..s_4."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_units + 1):
        life = int(rng.integers(min_life, max_life))
        reg = rng.integers(0, n_regimes, life)
        df = pd.DataFrame(CENTRES[reg] + rng.normal(0, 1e-3, (life, 3)), columns=SETTING_COLS)
        df.insert(0, "cycle", np.arange(1, life + 1))
        df.insert(0, "unit", u)
        wear = np.linspace(0, 1, life) ** 2
        for i, s in enumerate(SENSOR_COLS):
            trend = wear * 3 if s in ("s_2", "s_3", "s_4") else 0
            df[s] = 50 * reg * (i + 1) + rng.normal(0, 0.1, life) + trend
        df["s_1"] = 518.67                                   # constant everywhere
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def test_count_regimes():
    assert count_regimes(fleet(n_regimes=3)) == 3
    assert count_regimes(fleet(n_regimes=1)) == 1


def test_train_windows_bookkeeping_matches_rows():
    df = fleet()
    pipe = FeaturePipeline(FeatureConfig(window=10)).fit(df)
    ws = pipe.train_windows(df)
    life = df.groupby("unit").cycle.max()
    assert len(ws.X) == sum(n - 10 + 1 for n in life)
    assert np.allclose(ws.rul, life.loc[ws.unit].to_numpy() - ws.cycle)   # RUL at the window's last cycle
    assert ws.target.max() <= 125 and (ws.weight == 1).all()
    assert "s_1" not in pipe.sensors


def test_optional_features_add_the_expected_columns():
    df = fleet()
    n_sensors = len(FeaturePipeline(FeatureConfig()).fit(df).sensors)
    base = FeaturePipeline(FeatureConfig(window=10)).fit(df).train_windows(df).X.shape[1]
    full = FeaturePipeline(FeatureConfig(window=10, baseline_cycles=5, age=True, regime_history=True,
                                         drop=("s_2",), weighting=True)).fit(df)
    ws = full.train_windows(df)
    # 4 statistics per sensor (one sensor fewer) + baseline deltas + age + 3 regime shares
    assert ws.X.shape[1] == base - 4 + (n_sensors - 1) + 1 + 3
    shares = ws.X[:, -3:]
    assert np.allclose(shares.sum(axis=1), 1)
    assert ws.weight.max() == pytest.approx(2) and ws.weight.min() >= 1


def test_last_windows_one_per_engine_and_short_histories_padded():
    df = fleet(min_life=5, max_life=9)
    pipe = FeaturePipeline(FeatureConfig(window=10, age=True)).fit(fleet())
    ws = pipe.last_windows(df)
    assert len(ws.X) == df.unit.nunique()
    assert np.array_equal(ws.cycle, df.groupby("unit").cycle.max().to_numpy())
    assert np.isnan(ws.rul).all()


def test_regime_normalisation_removes_condition_offsets():
    df = fleet()
    norm = FeaturePipeline().fit(df).normalise(df)
    early = norm[norm.cycle <= 10]
    assert df.s_5.std() > 50                                     # raw: dominated by regime jumps
    assert early.s_5.std() < 2                                   # standardised within each regime
    assert early.groupby("regime").s_5.mean().abs().max() < 1


def test_engine_folds_are_disjoint_and_complete():
    folds = engine_folds(np.arange(1, 23), n_splits=5, seed=1)
    allu = np.concatenate(folds)
    assert len(allu) == 22 and len(set(allu)) == 22


def test_cross_val_predict_covers_every_window_out_of_fold():
    df = fleet(n_units=10)
    cfg = FeatureConfig(window=10)
    oof = cross_val_predict(df, cfg, n_splits=5,
                            model_factory=lambda s: make_baseline(s).set_params(max_iter=20))
    assert len(oof) == len(FeaturePipeline(cfg).fit(df).train_windows(df).X)
    assert oof.groupby("unit").fold.nunique().max() == 1          # an engine lives in one fold only
    m = validation_metrics(oof)
    assert m["rmse"] >= 0 and 0 <= m["late_share_30"] <= 1


def test_cluster_bootstrap_resamples_engines():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(40), 50)
    y = rng.uniform(0, 125, 2000)
    engine_bias = rng.normal(0, 8, 40)[groups]                  # errors correlated within an engine
    good, bad = y + engine_bias, y + engine_bias + rng.normal(0, 10, 2000)
    res = cluster_bootstrap_rmse(y, good, bad, groups=groups, n_boot=500)
    assert res["ci_low"] <= res["rmse"] <= res["ci_high"]
    assert res["diff"]["ci_low"] > 0


def test_selected_configs_cover_every_subset_and_keep_the_cap():
    assert set(SELECTED) == {"FD001", "FD002", "FD003", "FD004"}
    assert all(c.cap == 125 and c.window == 30 for c in SELECTED.values())
    assert SELECTED["FD001"] == FeatureConfig()                 # nothing beat the default on FD001


def test_pipeline_round_trip_through_json():
    import json
    df = fleet(n_regimes=3)
    pipe = FeaturePipeline(FeatureConfig(window=10, baseline_cycles=5, age=True, drop=("s_9",))).fit(df)
    back = FeaturePipeline.from_dict(json.loads(json.dumps(pipe.to_dict())))
    assert back.config == pipe.config and back.sensors == pipe.sensors
    assert np.array_equal(back.last_windows(df).X, pipe.last_windows(df).X)
