"""REST API: remaining useful life, prediction interval, maintenance recommendation, drift check.

Serves the model built by `rul.serve` (Phase 6): gradient boosting on the
features selected per subset, a CP-bins prediction interval and the decision
rule of Phase 5 (docs/PROJECT.md).

Start locally:
    RUL_MODEL_DIR=models/FD001 uvicorn rul.api:app --port 8000

`RUL_MODEL_DIR` is the default subset. Every endpoint also takes `?subset=FD002`
(or FD001, FD003, FD004), served from the sibling directory `models/FD002`, so one
instance can serve all four. The browser demo (`rul.demo`) is mounted at `/`.
"""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from threadpoolctl import threadpool_limits

from rul import __version__
from rul.data import SETTING_COLS
from rul.drift import DriftMonitor
from rul.pipeline import FeaturePipeline
from rul.policy import LEAD, decision_bound, recommend
from rul.uncertainty import rul_bins

MODEL_DIR = Path(os.environ.get("RUL_MODEL_DIR", "models/FD001"))
FORMAT = 2                       # artifact layout written by rul.serve
MAX_PREDICT_CYCLES = 10_000      # far more than any engine life in C-MAPSS (max 543 cycles)
MAX_DRIFT_CYCLES = 200_000       # a fleet batch; bounds memory and response time
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
Subset = Literal["FD001", "FD002", "FD003", "FD004"]
SUBSET_QUERY = Query(None, description="C-MAPSS subset to serve; default: the one in RUL_MODEL_DIR")


class Cycle(BaseModel):
    """Readings of one engine cycle."""

    sensors: dict[str, float] = Field(..., examples=[{"s_2": 642.15, "s_3": 1591.82}])
    settings: dict[str, float] | None = Field(
        None, examples=[{"setting_1": 42.0, "setting_2": 0.84, "setting_3": 100.0}],
        description="Operational settings; required by the subsets with six operating "
                    "conditions (FD002, FD004), ignored otherwise")


class PredictRequest(BaseModel):
    cycles: list[Cycle] = Field(..., min_length=1, max_length=MAX_PREDICT_CYCLES,
                                description="All cycles of the engine since it entered service, "
                                            "in chronological order (the features use the cycle "
                                            "number and, on FD002, the first 10 cycles)")
    level: float | None = Field(None, gt=0, lt=1,
                                description="Interval level, one of those listed by GET /health; "
                                            "default per subset (90 % or 97 %, from the "
                                            "maintenance simulation)")
    lead_time: int = Field(LEAD, ge=0, le=500,
                           description="Cycles needed to organise a replacement")
    planning_horizon: int = Field(2 * LEAD, ge=0, le=500,
                                  description="'plan' when the replacement is expected to be "
                                              "due within this many cycles")


class PredictResponse(BaseModel):
    rul: float = Field(..., description="Predicted remaining useful life (cycles, capped)")
    lower: float = Field(..., description="Lower bound of the prediction interval")
    upper: float = Field(..., description="Upper bound of the prediction interval")
    level: float
    decision_bound: float = Field(..., description="rul minus the interval half-width close to "
                                                   "failure; compared with lead_time")
    recommendation: Literal["ok", "plan", "replace"]
    lead_time: int
    cycles_used: int
    model: str


class DriftRequest(BaseModel):
    cycles: list[Cycle] = Field(..., min_length=1, max_length=MAX_DRIFT_CYCLES,
                                description="Recent cycles, e.g. of several engines in the fleet")


class DriftResponse(BaseModel):
    drift_detected: bool
    score: float = Field(..., description="Largest PSI over all sensors, each divided by its normal level")
    threshold: float
    drifted_sensors: list[str]
    psi: dict[str, float]
    cycles: int
    reliable: bool = Field(..., description="False if the batch is smaller than the batches "
                                            "the threshold was calibrated on")


def _check_rows(rows: list[dict[str, float]], required: list[str], what: str = "sensors") -> None:
    """422 for missing values or NaN / infinity.

    Checked here rather than in the pydantic model: a validation error echoes the
    input, and a NaN in that echo cannot be written as JSON (the response would be a 500).
    """
    missing = sorted({f for f in required if any(f not in r for r in rows)})
    if missing:
        raise HTTPException(422, f"Missing {what}: {', '.join(missing)}")
    bad = sorted({f for r in rows for f in required if not math.isfinite(r[f])})
    if bad:
        raise HTTPException(422, f"Non-finite values (NaN or infinity) for: {', '.join(bad)}")


class Served:
    """Artifacts of one model directory."""

    def __init__(self, model_dir: Path):
        self.cfg = json.loads((model_dir / "config.json").read_text())
        if self.cfg.get("format") != FORMAT:
            raise FileNotFoundError(f"{model_dir} holds v1.0 artifacts; run `make models`")
        self.pipe = FeaturePipeline.from_dict(json.loads((model_dir / "pipeline.json").read_text()))
        self.interval = json.loads((model_dir / "interval.json").read_text())
        # joblib uses pickle: only load artifacts produced by this project's own build.
        self.model = joblib.load(model_dir / "model.joblib")
        self.levels = sorted(float(k) for k in self.interval["halfwidth"])

    @property
    def name(self) -> str:
        return f"{self.cfg['model']}-{self.cfg['subset']}"

    def halfwidths(self, level: float) -> list[float]:
        for key, q in self.interval["halfwidth"].items():
            if abs(float(key) - level) < 1e-9:
                return q
        raise HTTPException(422, f"level must be one of {self.levels}")


def model_dir(subset: str | None = None) -> Path:
    """MODEL_DIR, or its sibling directory of another subset."""
    if subset is None:
        return MODEL_DIR
    if subset not in SUBSETS:
        raise HTTPException(422, f"subset must be one of {', '.join(SUBSETS)}")
    return MODEL_DIR.parent / subset


def load_artifacts(subset: str | None = None) -> Served:
    """Artifacts of MODEL_DIR or of `subset` (cached per directory)."""
    return _load(str(model_dir(subset)))


@lru_cache(maxsize=4)
def _load(model_dir_str: str) -> Served:
    return Served(Path(model_dir_str))


@lru_cache(maxsize=4)
def _load_monitor(model_dir_str: str) -> DriftMonitor:
    return DriftMonitor.load(Path(model_dir_str) / "drift_monitor.json")


app = FastAPI(title="Turbofan RUL", version=__version__,
              description="Predicts the remaining useful life of a turbofan engine, with a "
                          "prediction interval and a maintenance recommendation.")


@app.get("/health")
def health(subset: Subset | None = SUBSET_QUERY) -> dict:
    try:
        s = load_artifacts(subset)
    except FileNotFoundError:
        return {"status": "no_model"}
    return {"status": "ok", "subset": s.cfg["subset"], "model": s.name,
            "levels": s.levels, "default_level": s.cfg["default_level"],
            "settings_required": s.pipe.regimes.k > 1}


def serve_frame(s: Served, df: pd.DataFrame) -> np.ndarray:
    """Predicted RUL at the last cycle of every engine in `df` (unit, cycle, settings, sensors)."""
    if s.pipe.regimes.k == 1:
        df = df.assign(**{c: 0.0 for c in SETTING_COLS})      # one regime: every row belongs to it
    X = s.pipe.last_windows(df).X
    # A request holds one to a few hundred windows: one thread is fastest, and OpenMP threads
    # competing with other processes slowed prediction about 100-fold on a busy machine.
    with threadpool_limits(1):
        return np.clip(s.model.predict(X), 0, s.cfg["rul_cap"])


def answer(s: Served, rul: float, level: float, lead_time: int, horizon: int) -> dict:
    """Interval, decision bound and recommendation for one prediction."""
    q, cap = s.halfwidths(level), s.cfg["rul_cap"]
    half = q[int(rul_bins(np.array([rul]), tuple(s.interval["edges"]))[0])]
    bound = decision_bound(rul, q[0])
    return {"rul": round(rul, 2), "lower": round(max(rul - half, 0.0), 2),
            "upper": round(min(rul + half, cap), 2), "level": level, "decision_bound": round(bound, 2),
            "recommendation": recommend(bound, lead_time, horizon), "lead_time": lead_time}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, subset: Subset | None = SUBSET_QUERY) -> PredictResponse:
    try:
        s = load_artifacts(subset)
    except FileNotFoundError as e:
        raise HTTPException(503, "Model not built yet. Run `make models` first.") from e
    level = s.cfg["default_level"] if req.level is None else req.level
    s.halfwidths(level)                                     # 422 for a level that was not calibrated

    pipe = s.pipe
    rows = [c.sensors for c in req.cycles]
    _check_rows(rows, pipe.sensors)
    df = pd.DataFrame(rows)[pipe.sensors]
    if pipe.regimes.k > 1:
        settings = [c.settings or {} for c in req.cycles]
        _check_rows(settings, SETTING_COLS, "settings")
        df[SETTING_COLS] = pd.DataFrame(settings)[SETTING_COLS].to_numpy(float)
    else:
        df[SETTING_COLS] = 0.0
    df.insert(0, "cycle", np.arange(1, len(df) + 1))
    df.insert(0, "unit", 1)

    rul = float(serve_frame(s, df)[0])
    whole_history = pipe.config.age or pipe.config.baseline_cycles > 0
    return PredictResponse(
        **answer(s, rul, level, req.lead_time, req.planning_horizon),
        cycles_used=len(rows) if whole_history else min(len(rows), pipe.config.window),
        model=s.name)


@app.post("/monitor/drift", response_model=DriftResponse)
def monitor_drift(req: DriftRequest, subset: Subset | None = SUBSET_QUERY) -> DriftResponse:
    """Compare recent sensor readings with the training fleet (Population Stability Index)."""
    try:
        monitor = _load_monitor(str(model_dir(subset)))
    except FileNotFoundError as e:
        raise HTTPException(503, "Drift monitor not available: run `make models`.") from e

    rows = [c.sensors for c in req.cycles]
    _check_rows(rows, monitor.features)
    df = pd.DataFrame(rows)[monitor.features]
    if monitor.standardised:
        # six operating regimes: standardise each sensor within the cycle's regime, as at build time
        settings = [c.settings or {} for c in req.cycles]
        _check_rows(settings, SETTING_COLS, "settings")
        df[SETTING_COLS] = pd.DataFrame(settings)[SETTING_COLS].to_numpy(float)
        df.insert(0, "cycle", np.arange(1, len(df) + 1))
        df.insert(0, "unit", 0)                         # order is irrelevant to the PSI
        df = load_artifacts(subset).pipe.normalise(df)[monitor.features]
    return DriftResponse(**monitor.check(df))


from rul import demo  # noqa: E402  (the demo routes use the helpers above)

app.include_router(demo.router)
