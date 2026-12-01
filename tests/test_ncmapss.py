"""N-CMAPSS flights in the C-MAPSS layout (rul.ncmapss) and the streaming reduction."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rul.data import SENSOR_COLS
from rul.ncmapss import (
    CENTER,
    CONDITIONS,
    SCALE,
    SENSORS,
    ConditionModel,
    FlightStats,
    cmapss_frame,
    flight_stats,
    n_terms,
    poly_terms,
)

pytest.importorskip("pyarrow")


def fake_file(path: Path, n_units=4, flights=12, seconds=60, seed=0, wear=0.05):
    """Sensors = a cubic function of the conditions + a drift that grows after hs turns 0."""
    rng = np.random.default_rng(seed)
    rows = []
    for split, units in (("dev", range(1, n_units + 1)), ("test", range(n_units + 1, n_units + 3))):
        for u in units:
            for c in range(1, flights + 1):
                w = np.column_stack([CENTER[k] + SCALE[k] * rng.uniform(-1.5, 1.5, seconds)
                                     for k in CONDITIONS])
                rows.append(pd.DataFrame({"split": split, "unit": u, "cycle": c, "Fc": 1 + u % 3,
                                          "hs": int(c <= flights // 2), "RUL": float(flights - c),
                                          **{k: w[:, i] for i, k in enumerate(CONDITIONS)}}))
    df = pd.concat(rows, ignore_index=True)
    phi = poly_terms(df[CONDITIONS].to_numpy(), 3)
    coef = rng.normal(size=(phi.shape[1], len(SENSORS)))
    drift = wear * np.maximum(df.cycle.to_numpy() - flights // 2, 0)[:, None] * np.ones(len(SENSORS))
    x = phi @ coef + drift
    for i, s in enumerate(SENSORS):
        df[s] = x[:, i]
    df.to_parquet(path, index=False)
    return df, coef


def test_poly_terms_are_ordered_by_degree():
    w = np.array([[CENTER[k] + SCALE[k] for k in CONDITIONS]])     # every scaled condition = 1
    assert poly_terms(w, 2).shape == (1, n_terms(2)) == (1, 15)
    assert np.allclose(poly_terms(w, 4), 1)
    assert np.allclose(poly_terms(w, 4)[:, :n_terms(2)], poly_terms(w, 2))


def test_condition_model_recovers_the_healthy_map_from_sums(tmp_path):
    df, coef = fake_file(tmp_path / "N-CMAPSS_DS01-005.parquet")
    stats = flight_stats([tmp_path / "N-CMAPSS_DS01-005.parquet"], batch_rows=1_000)  # flights cut by batches
    dev = stats.flights.loc[stats.flights.split == "dev", "unit"].unique()
    assert list(dev) == [101, 102, 103, 104]
    assert len(stats.flights) == 6 * 12 and (stats.flights.n == 60).all()
    model = ConditionModel(degree=3, ridge=0).fit(stats, dev[:2])
    assert np.allclose(model.coef, coef, atol=1e-6)
    assert np.allclose(model.heldout_r2(stats, dev[2:]), 1)
    # residual = mean drift of the flight, which is zero while healthy
    res = model.residuals(stats)
    expected = np.maximum(stats.flights.cycle.to_numpy() - 6, 0) * 0.05
    assert np.allclose(res, expected[:, None], atol=1e-6)
    # the flight table agrees with a direct computation
    g = df.assign(unit=100 + df.unit).groupby(["unit", "cycle"])
    assert np.allclose(stats.mean_x, g[SENSORS].mean().to_numpy())
    assert (stats.flights.hs.to_numpy() == g.hs.min().to_numpy()).all()
    assert np.allclose(stats.flights.rul.to_numpy(), g.RUL.first().to_numpy())


def test_stats_round_trip_and_cmapss_layout(tmp_path):
    fake_file(tmp_path / "N-CMAPSS_DS08a-009.parquet")
    stats = flight_stats([tmp_path / "N-CMAPSS_DS08a-009.parquet"])
    stats.save(tmp_path / "flights.npz")
    back = FlightStats.load(tmp_path / "flights.npz")
    pd.testing.assert_frame_equal(back.flights, stats.flights)
    assert np.array_equal(back.gram, stats.gram)
    assert back.flights.unit.min() == 801
    res = ConditionModel(3).fit(stats, back.engines).residuals(stats)
    frame = cmapss_frame(stats, res, (stats.flights.split == "test").to_numpy())
    assert list(frame.columns[:5]) == ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    assert frame[SENSOR_COLS[len(SENSORS):]].eq(0).all().all() and len(frame) == 2 * 12


def test_keep_rows_follows_flights_across_blocks():
    spec = importlib.util.spec_from_file_location(
        "download_ncmapss", Path(__file__).resolve().parents[1] / "scripts" / "download_ncmapss.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = np.array([[1, 1]] * 25 + [[1, 2]] * 13 + [[2, 1]] * 30)
    ref, _, _ = mod.keep_rows(a, None, 0)
    out, prev, pos = [], None, 0
    for lo in range(0, len(a), 7):
        k, prev, pos = mod.keep_rows(a[lo:lo + 7], prev, pos)
        out.append(k)
    assert np.array_equal(np.concatenate(out), ref)
    assert list(np.flatnonzero(ref)) == [0, 10, 20, 25, 35, 38, 48, 58]
