import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingRegressor
from test_pipeline import fleet

from rul import api, serve
from rul.data import SETTING_COLS
from rul.pipeline import FeatureConfig, FeaturePipeline
from rul.shifts import Scenario, shift

LEVELS = (0.5, 0.9)


def build(model_dir, n_regimes, config):
    """Served artifacts from a synthetic fleet, built with the same code as `make models`."""
    train = fleet(n_units=20, n_regimes=n_regimes, seed=1, min_life=150, max_life=250)
    oof = serve.out_of_fold(train, config, seed=0)
    interval = serve.calibrate(oof.pred.to_numpy(), oof.rul.to_numpy(float), config.cap, levels=LEVELS)
    pipe, model = serve.fit_model(train, config, seed=0)
    monitor = serve.served_monitor(train, pipe, seed=0)
    serve.save(model_dir, "TEST", pipe, model, interval, monitor, default_level=0.9)
    return train


def small_model(seed=0):
    """A much smaller booster than `make_baseline`: the fixture fits 12 of them."""
    return HistGradientBoostingRegressor(max_iter=60, learning_rate=0.2, random_state=seed)


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    one = tmp_path_factory.mktemp("one_regime")
    three = tmp_path_factory.mktemp("three_regimes")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(serve, "make_baseline", small_model)
        return {"one": (one, build(one, 1, FeatureConfig(age=True))),
                "three": (three, build(three, 3, FeatureConfig(baseline_cycles=10, age=True)))}


def _client(monkeypatch, model_dir):
    monkeypatch.setattr(api, "MODEL_DIR", model_dir)
    api._load.cache_clear()
    api._load_monitor.cache_clear()
    return TestClient(api.app)


@pytest.fixture()
def client(artifacts, monkeypatch):
    yield _client(monkeypatch, artifacts["one"][0])
    api._load.cache_clear()
    api._load_monitor.cache_clear()


@pytest.fixture()
def client3(artifacts, monkeypatch):
    yield _client(monkeypatch, artifacts["three"][0])
    api._load.cache_clear()
    api._load_monitor.cache_clear()


def cycles_of(df, settings=False):
    out = []
    for r in df.to_dict("records"):
        c = {"sensors": {k: float(v) for k, v in r.items() if k.startswith("s_")}}
        if settings:
            c["settings"] = {k: float(r[k]) for k in SETTING_COLS}
        out.append(c)
    return out


def engine(artifacts, key, unit=3, first=None):
    train = artifacts[key][1]
    df = train[train.unit == unit]
    return df if first is None else df.head(first)


def test_health(client):
    assert client.get("/health").json() == {
        "status": "ok", "subset": "TEST", "model": "GradientBoosting+features-TEST",
        "levels": [0.5, 0.9], "default_level": 0.9, "settings_required": False}


def test_predict_returns_interval_and_recommendation(client, artifacts):
    r = client.post("/predict", json={"cycles": cycles_of(engine(artifacts, "one", first=120))})
    assert r.status_code == 200
    b = r.json()
    assert 0 <= b["lower"] <= b["rul"] <= b["upper"] <= 125
    assert b["level"] == 0.9 and b["lead_time"] == 10
    assert b["recommendation"] in ("ok", "plan", "replace")
    assert b["decision_bound"] <= b["rul"]
    assert b["cycles_used"] == 120                     # the age feature uses the whole history


def test_recommendation_follows_the_engine_towards_failure(client, artifacts):
    df = engine(artifacts, "one")
    healthy = client.post("/predict", json={"cycles": cycles_of(df.head(40))}).json()
    failing = client.post("/predict", json={"cycles": cycles_of(df)}).json()       # true RUL 0
    assert healthy["recommendation"] == "ok"
    assert failing["recommendation"] == "replace"
    # a long lead time turns a healthy verdict into planning or replacement
    early = client.post("/predict", json={"cycles": cycles_of(df.head(40)), "lead_time": 200}).json()
    assert early["recommendation"] == "replace"


def test_level_changes_the_width(client, artifacts):
    cycles = cycles_of(engine(artifacts, "one", first=120))
    narrow = client.post("/predict", json={"cycles": cycles, "level": 0.5}).json()
    wide = client.post("/predict", json={"cycles": cycles, "level": 0.9}).json()
    assert narrow["rul"] == wide["rul"]
    assert wide["upper"] - wide["lower"] >= narrow["upper"] - narrow["lower"]
    assert wide["decision_bound"] <= narrow["decision_bound"]
    r = client.post("/predict", json={"cycles": cycles, "level": 0.8})
    assert r.status_code == 422 and "0.9" in r.json()["detail"]


def test_multi_regime_subset_needs_settings(client3, artifacts):
    df = engine(artifacts, "three", first=100)
    assert client3.get("/health").json()["settings_required"] is True
    r = client3.post("/predict", json={"cycles": cycles_of(df)})
    assert r.status_code == 422 and "settings" in r.json()["detail"]
    r = client3.post("/predict", json={"cycles": cycles_of(df, settings=True)})
    assert r.status_code == 200 and 0 <= r.json()["rul"] <= 125


def test_drift_monitor_on_multi_regime_subset_reads_standardised_sensors(client3, artifacts):
    train = artifacts["three"][1]
    batch = train[train.unit.isin([1, 2, 3, 4, 5])]
    r = client3.post("/monitor/drift", json={"cycles": cycles_of(batch)})
    assert r.status_code == 422 and "settings" in r.json()["detail"]
    quiet = client3.post("/monitor/drift", json={"cycles": cycles_of(batch, settings=True)}).json()
    assert quiet["drift_detected"] is False
    # the regime mix moves the raw sensors far more than this; within each regime it is a large shift
    pipe = FeaturePipeline.from_dict(json.loads((artifacts["three"][0] / "pipeline.json").read_text()))
    shifted, _ = shift(Scenario("offset", "s_2", 3.0), batch, pipe, seed=0)
    loud = client3.post("/monitor/drift", json={"cycles": cycles_of(shifted, settings=True)}).json()
    assert loud["drift_detected"] is True and loud["drifted_sensors"][0] == "s_2"


def test_predict_rejects_missing_sensor(client):
    r = client.post("/predict", json={"cycles": [{"sensors": {"s_2": 1.0}}]})
    assert r.status_code == 422
    assert "s_3" in r.json()["detail"]


def test_predict_rejects_non_finite_values(client, artifacts):
    cycles = cycles_of(engine(artifacts, "one", first=5))
    cycles[2]["sensors"]["s_3"] = float("nan")
    cycles[3]["sensors"]["s_4"] = float("inf")
    r = client.post("/predict", content=json.dumps({"cycles": cycles}),      # json.dumps writes NaN
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert "s_3" in r.text and "s_4" in r.text


def test_predict_rejects_oversized_request(client):
    cycles = [{"sensors": {"s_2": 0.0}}] * (api.MAX_PREDICT_CYCLES + 1)
    assert client.post("/predict", json={"cycles": cycles}).status_code == 422


def test_standardised_drift_monitor_without_model_answers_503(artifacts, tmp_path, monkeypatch):
    # The monitor is there but the model artifacts are not: a clean 503, not a server error.
    src, train = artifacts["three"]
    for name in ("config.json", "drift_monitor.json"):
        (tmp_path / name).write_bytes((src / name).read_bytes())
    c = _client(monkeypatch, tmp_path)
    batch = train[train.unit.isin([1, 2, 3, 4, 5])]
    r = c.post("/monitor/drift", json={"cycles": cycles_of(batch, settings=True)})
    assert r.status_code == 503
    api._load.cache_clear()
    api._load_monitor.cache_clear()


def test_v1_artifacts_are_not_served(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"subset": "FD001", "served_model": "baseline"}))
    c = _client(monkeypatch, tmp_path)
    assert c.get("/health").json() == {"status": "no_model"}
    assert c.post("/predict", json={"cycles": [{"sensors": {"s_2": 1.0}}]}).status_code == 503
    api._load.cache_clear()


def _batch(train, units, shift=0.0):
    df = train[train.unit.isin(units)]
    rows = cycles_of(df)
    for r in rows:
        r["sensors"] = {k: v + shift * (k != "s_1") for k, v in r["sensors"].items()}
    return rows


def test_monitor_drift_quiet_on_same_fleet(client, artifacts):
    body = client.post("/monitor/drift", json={"cycles": _batch(artifacts["one"][1], [1, 2, 3, 4, 5])}).json()
    assert body["drift_detected"] is False and body["reliable"] is True


def test_monitor_drift_flags_shifted_sensors(client, artifacts):
    body = client.post("/monitor/drift",
                       json={"cycles": _batch(artifacts["one"][1], [1, 2, 3, 4, 5], shift=5.0)}).json()
    assert body["drift_detected"] is True
    assert {"s_2", "s_3", "s_4"} <= set(body["drifted_sensors"])


def test_monitor_drift_marks_small_batch_unreliable(client, artifacts):
    rows = _batch(artifacts["one"][1], [1])[:20]
    assert client.post("/monitor/drift", json={"cycles": rows}).json()["reliable"] is False


def test_calibrate_gives_one_conformal_quantile_per_band():
    pred = np.array([10.0] * 9 + [70.0] * 9 + [120.0] * 9)
    rul = pred + np.tile(np.arange(1, 10), 3) * np.repeat([1, 2, 3], 9)
    iv = serve.calibrate(pred, rul, cap=1000, levels=(0.5,))
    # ceil(0.5 * 10) = 5th smallest score of each band
    assert iv["halfwidth"]["0.5"] == [5.0, 10.0, 15.0] and iv["n_windows"] == [9, 9, 9]
    with pytest.raises(ValueError):
        serve.calibrate(pred, rul, cap=1000, levels=(0.95,))      # 9 scores cannot give 95 %


# ---------------------------------------------------------------- one instance, four subsets; browser demo
@pytest.fixture()
def fleet_dir(artifacts, tmp_path, monkeypatch):
    """models/FD001 (one regime) and models/FD002 (three regimes), test files for the demo."""
    import shutil

    from rul import demo
    from rul.data import ALL_COLS

    for subset, key in (("FD001", "one"), ("FD002", "three")):
        shutil.copytree(artifacts[key][0], tmp_path / "models" / subset)
        train = artifacts[key][1]
        test = train[train.unit <= 3].groupby("unit").head(140)       # engines stopped before failure
        test[ALL_COLS].to_csv(tmp_path / f"test_{subset}.txt", sep=" ", header=False, index=False)
        life = train[train.unit <= 3].groupby("unit").cycle.max()
        (tmp_path / f"RUL_{subset}.txt").write_text("\n".join(str(v - 140) for v in life) + "\n")
    monkeypatch.setattr(demo, "DATA_DIR", tmp_path)
    for f in (demo.test_engines, demo._trajectory):
        f.cache_clear()
    yield _client(monkeypatch, tmp_path / "models" / "FD001")
    for f in (demo.test_engines, demo._trajectory, api._load, api._load_monitor):
        f.cache_clear()


def test_subset_query_selects_the_sibling_model(fleet_dir):
    assert fleet_dir.get("/health").json()["settings_required"] is False
    assert fleet_dir.get("/health?subset=FD002").json()["settings_required"] is True
    assert fleet_dir.get("/health?subset=FD005").status_code == 422
    assert fleet_dir.get("/health?subset=FD003").json() == {"status": "no_model"}


def test_demo_replays_exactly_what_predict_answers(fleet_dir):
    assert "Turbofan" in fleet_dir.get("/").text
    for subset in ("FD001", "FD002"):
        engines = fleet_dir.get(f"/demo/engines?subset={subset}").json()
        assert [e["engine"] for e in engines] == [1, 2, 3] and all(e["cycles"] == 140 for e in engines)
        t = fleet_dir.get(f"/demo/trajectory?subset={subset}&engine=2").json()
        assert len(t["rul"]) == 140 and t["true_rul"][-1] == engines[1]["true_rul"]
        assert t["true_rul"][0] == t["true_rul"][-1] + 139
        body = fleet_dir.get(f"/demo/engine?subset={subset}&engine=2").json()
        for k in (1, 25, 140):
            b = fleet_dir.post(f"/predict?subset={subset}", json={"cycles": body["cycles"][:k]}).json()
            for key in ("rul", "lower", "upper", "decision_bound", "recommendation"):
                assert t[key][k - 1] == b[key], (subset, k, key)
    assert fleet_dir.get("/demo/trajectory?subset=FD001&engine=9").status_code == 404


def test_demo_without_data_answers_503(fleet_dir, monkeypatch, tmp_path):
    from rul import demo

    monkeypatch.setattr(demo, "DATA_DIR", tmp_path / "missing")
    demo.test_engines.cache_clear()
    assert fleet_dir.get("/demo/engines?subset=FD001").status_code == 503


def test_static_demo_holds_the_api_answers(fleet_dir, tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "build_static_demo.py"
    spec = importlib.util.spec_from_file_location("build_static_demo", path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    out = tmp_path / "site"
    builder.build(out, ("FD001",), models=tmp_path / "models", data=tmp_path, log=lambda *_: None)
    assert builder.STATIC_TAG in (out / "index.html").read_text(encoding="utf-8")
    d = json.loads((out / "data" / "FD001.json").read_text(encoding="utf-8"))
    assert sorted(d["engines"]) == ["1", "2", "3"] and d["level"] == 0.9
    t = fleet_dir.get("/demo/trajectory?subset=FD001&engine=2").json()
    e = d["engines"]["2"]
    for key in ("rul", "lower", "upper", "decision_bound"):
        assert e[key] == t[key], key
    assert [builder.REC_CODE[r] for r in t["recommendation"]] == list(e["recommendation"])
    assert e["true_rul"] == t["true_rul"][-1]
