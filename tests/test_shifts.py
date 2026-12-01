import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from test_pipeline import fleet
from threadpoolctl import threadpool_limits

import rul.serve
from rul.drift import build_monitor
from rul.pipeline import FeatureConfig, FeaturePipeline
from rul.serve import calibrate
from rul.shifts import (
    EARLY_LIFE,
    Scenario,
    batch_metrics,
    batch_scores,
    draw_batches,
    engine_bin_counts,
    engine_scores,
    fold_batches,
    monitor_frame,
    run_seed,
    scenarios,
    shift,
)


@pytest.fixture(scope="module", params=[1, 3], ids=["one regime", "three regimes"])
def setup(request):
    train = fleet(n_units=40, n_regimes=request.param, min_life=60, max_life=120)
    pipe = FeaturePipeline(FeatureConfig()).fit(train[train.unit <= 30])
    monitor = build_monitor(monitor_frame(pipe, train[train.unit <= 30]), pipe.sensors, seed=0)
    return pipe, monitor, train[train.unit > 30]


def test_scores_from_bin_counts_equal_the_monitor_on_the_batch(setup):
    pipe, monitor, held = setup
    frame = monitor_frame(pipe, held)
    units = np.sort(held.unit.unique())
    counts = engine_bin_counts(monitor, frame, units)
    batches = draw_batches(len(units), seed=0, n_batches=20)
    fast = batch_scores(monitor, counts, batches)
    slow = [monitor.score(frame[frame.unit.isin(units[b])]) for b in batches]
    assert np.allclose(fast, slow)
    assert counts.sum() == len(frame) * len(monitor.features)


def test_offset_moves_one_sensor_by_its_within_regime_std(setup):
    pipe, _, held = setup
    s = pipe.sensors[0]
    moved, cut = shift(Scenario("offset", s, 2.0), held, pipe, seed=0)
    assert cut is None
    before, after = pipe.normalise(held), pipe.normalise(moved)
    assert np.allclose(after[s] - before[s], 2.0)                   # standardised units
    others = [x for x in pipe.sensors if x != s]
    assert np.allclose(after[others], before[others])


def test_spread_triples_the_sensor_spread(setup):
    pipe, _, held = setup
    s = pipe.sensors[1]
    noisy, _ = shift(Scenario("spread", s, 3.0), held, pipe, seed=0)
    added = pipe.normalise(noisy)[s] - pipe.normalise(held)[s]
    assert np.isclose(added.std(), np.sqrt(8), rtol=0.05)


def test_early_life_cut_keeps_a_share_of_each_life(setup):
    pipe, monitor, held = setup
    _, cut = shift(Scenario("early life"), held, pipe, seed=0)
    life = held.groupby("unit").cycle.max()
    share = cut / life
    assert (cut >= pipe.config.window).all() and (share <= EARLY_LIFE[1] + 1e-9).all()
    assert ((share >= EARLY_LIFE[0] - 0.01) | (cut == pipe.config.window)).all()


def test_engine_scores_add_up_to_the_batch():
    train = fleet(n_units=30, n_regimes=1, min_life=100, max_life=220)
    fit, held = train[train.unit <= 20], train[train.unit > 20]
    pipe = FeaturePipeline(FeatureConfig()).fit(fit)
    ws = pipe.train_windows(fit)
    model = HistGradientBoostingRegressor(max_iter=20, random_state=0).fit(ws.X, ws.target)
    pred = np.clip(model.predict(ws.X), 0, 125)
    interval = calibrate(pred, ws.rul, 125, levels=(0.9,))
    monitor = build_monitor(fit, pipe.sensors, seed=0)
    _, cut = shift(Scenario("early life"), held, pipe, seed=1)
    table, counts = engine_scores(pipe, model, monitor, interval, 0.9, held, cut)

    va = pipe.train_windows(held)
    keep = (va.rul <= 150) & (va.cycle <= cut.loc[va.unit].to_numpy())
    err = np.clip(model.predict(va.X[keep]), 0, 125) - np.minimum(va.rul[keep], 125)
    everyone = np.arange(len(table))[None, :]
    m = batch_metrics(table, counts, everyone, monitor).iloc[0]
    assert m.windows == keep.sum() and np.isclose(m.rmse, np.sqrt(np.mean(err ** 2)))
    assert np.isclose(m.bias, err.mean())
    seen = held[held.cycle.to_numpy() <= cut.loc[held.unit].to_numpy()]
    assert np.isclose(m.score, monitor.score(seen))
    assert counts.sum() == len(seen) * len(monitor.features)


def test_run_seed_and_batches_end_to_end(monkeypatch):
    def small(seed=0):
        return HistGradientBoostingRegressor(max_iter=20, learning_rate=0.2, random_state=seed)

    monkeypatch.setattr(rul.serve, "make_baseline", small)
    train = fleet(n_units=40, n_regimes=1, min_life=100, max_life=220)
    other = fleet(n_units=15, n_regimes=1, seed=3, min_life=100, max_life=220)
    pipe = FeaturePipeline(FeatureConfig()).fit(train)
    sensor = pipe.sensors[0]
    with threadpool_limits(1):                  # many tiny fits: threads only add overhead
        table, counts, meta = run_seed("FD001", train, other, seed=0, sensors=[sensor], log=lambda m: None)

    names = [sc.name for sc in scenarios([sensor])]
    assert meta["scenario_names"] == names and len(meta["folds"]) == 5
    # every fold: 8 held-out engines per paired scenario, plus the 15 engines of the other fleet
    assert len(counts) == 5 and len(table) == sum(map(len, counts)) == 5 * (8 * (len(names) - 1) + 15)
    b = pd.concat([fold_batches(table[table.fold == f["fold"]].reset_index(drop=True), counts[f["fold"]],
                                f, seed=0) for f in meta["folds"]])
    none = b[b.scenario == "none"]
    assert np.allclose(none.rmse_ratio, 1) and np.allclose(none.coverage_change, 0)
    assert none.harm.mean() <= 0.06                                 # 2.5 % tails, by construction
    assert b[b.kind == "other fleet"].rmse_ratio.isna().all()
    big = b[b.scenario == f"offset {sensor} +2 std"]
    assert big.alarm.mean() > none.alarm.mean()
