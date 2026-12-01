import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rul.drift import DriftMonitor, engine_batches

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from quality_gate import check  # noqa: E402


def fleet(n_units=30, cycles=150, seed=0, shift=0.0, scale=1.0):
    """Synthetic fleet with a slow degradation trend and autocorrelated noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_units + 1):
        noise = np.zeros(cycles)                                 # AR(1): autocorrelated but stable
        for t in range(1, cycles):
            noise[t] = 0.9 * noise[t - 1] + rng.normal(0, 0.05)
        trend = np.linspace(0, 1, cycles) ** 2
        a = 10 + trend + noise * scale + shift
        b = 5 - trend + rng.normal(0, 0.1, cycles)
        rows.append(pd.DataFrame({"unit": u, "cycle": np.arange(1, cycles + 1), "s_a": a, "s_b": b}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture()
def monitor():
    df = fleet()
    m = DriftMonitor().fit(df[df.unit <= 20], ["s_a", "s_b"])
    return m.calibrate(engine_batches(df, range(21, 31), 5, 200, seed=1))


def test_psi_is_zero_on_reference_itself():
    df = fleet()
    m = DriftMonitor().fit(df, ["s_a", "s_b"])
    assert m.score(df) < 1e-9


def test_no_false_alarm_on_new_engines_of_same_fleet(monitor):
    new = fleet(seed=5)
    alarms = [monitor.check(b)["drift_detected"] for b in engine_batches(new, range(1, 31), 5, 100, seed=2)]
    assert np.mean(alarms) <= 0.05


def test_sensor_offset_is_detected_and_named(monitor):
    drifted = fleet(seed=5)
    drifted["s_b"] += 1.0                                     # calibration error on one sensor
    res = monitor.check(drifted[drifted.unit <= 5])
    assert res["drift_detected"] and res["drifted_sensors"][0] == "s_b"


def test_save_and_load_roundtrip(monitor, tmp_path):
    monitor.save(tmp_path / "m.json")
    again = DriftMonitor.load(tmp_path / "m.json")
    batch = fleet(seed=9)
    assert again.check(batch) == monitor.check(batch)


def test_check_requires_calibration():
    df = fleet()
    with pytest.raises(RuntimeError):
        DriftMonitor().fit(df, ["s_a"]).check(df)


# ---------------------------------------------------------------- quality gate
METRICS = {"baseline": {"test": {"rmse": 14.1, "nasa_score": 300}},
           "cnn": {"test": {"rmse": 19.0, "nasa_score": 650}}}
LIMITS = {"baseline": {"rmse_max": 16.0, "nasa_score_max": 450},
          "cnn": {"rmse_max": 18.0, "nasa_score_max": 700}}


def test_quality_gate_passes_good_model():
    assert check(METRICS, LIMITS, ["baseline"]) == []


def test_quality_gate_names_the_failing_metric():
    failures = check(METRICS, LIMITS, ["baseline", "cnn"])
    assert len(failures) == 1 and "cnn: test rmse 19.00" in failures[0]


def test_quality_gate_script_exits_nonzero(tmp_path):
    (tmp_path / "metrics_FD001.json").write_text(json.dumps(METRICS))
    (tmp_path / "limits.json").write_text(json.dumps({"FD001": LIMITS}))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "quality_gate.py"), "--subset", "FD001",
                        "--reports", str(tmp_path), "--limits", str(tmp_path / "limits.json")],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "QUALITY GATE FAILED" in r.stdout
