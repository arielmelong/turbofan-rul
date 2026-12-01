"""Browser demo: replay an official C-MAPSS test engine through the served model.

The page at `/` lets a visitor pick a subset and a test engine, then follow the
prediction, its interval and the maintenance recommendation cycle by cycle,
against the true remaining life. The replay calls exactly the code behind
`POST /predict` (`api.serve_frame` and `api.answer`); the page can also send
the selected cycles to `/predict` itself and show the raw answer.

The test files are read from `RUL_DEMO_DATA` (default `data/raw`, filled by
`python scripts/download_data.py`). Without them the API works as before and the
demo routes answer 503.

Paper section 7. The docstrings of the route functions below appear in the
OpenAPI schema; implementation notes are kept in comments.
"""

from __future__ import annotations

import os
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import HTMLResponse

from rul import api
from rul.data import SETTING_COLS, read_rul, read_split

DATA_DIR = Path(os.environ.get("RUL_DEMO_DATA", "data/raw"))
router = APIRouter()
SUBSET = Query("FD001", description="C-MAPSS subset")
ENGINE = Query(1, ge=1, description="Test engine (unit number in test_FD00x.txt)")


@lru_cache(maxsize=4)
def test_engines(subset: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Official test engines of a subset and their true RUL at the last recorded cycle."""
    try:
        return read_split(DATA_DIR / f"test_{subset}.txt"), read_rul(DATA_DIR / f"RUL_{subset}.txt")
    except FileNotFoundError as e:
        raise HTTPException(503, "Demo data not available: run `python scripts/download_data.py`") from e


def _engine(subset: str, engine: int) -> tuple[pd.DataFrame, float]:
    """Raw cycles of one test engine and its true RUL at the last recorded cycle (404 if unknown)."""
    test, true_rul = test_engines(subset)
    df = test[test.unit == engine]
    if df.empty:
        raise HTTPException(404, f"{subset} has no test engine {engine}")
    # RUL_FD00x.txt has one line per engine, in unit order 1..N.
    return df.reset_index(drop=True), float(true_rul[engine - 1])


# The single-page demo, shipped inside the package (src/rul/static/demo.html).
@router.get("/", response_class=HTMLResponse, include_in_schema=False)
def page() -> str:
    return (files("rul") / "static" / "demo.html").read_text(encoding="utf-8")


@router.get("/demo/engines", tags=["demo"])
def engines(subset: api.Subset = SUBSET) -> list[dict]:
    """Test engines of a subset: number of recorded cycles and true RUL at the last one."""
    test, true_rul = test_engines(subset)
    n = test.groupby("unit").size()
    return [{"engine": int(u), "cycles": int(c), "true_rul": float(true_rul[u - 1])} for u, c in n.items()]


@router.get("/demo/engine", tags=["demo"])
def engine_cycles(subset: api.Subset = SUBSET, engine: int = ENGINE) -> dict:
    """The recorded cycles of one test engine, in the body format of `POST /predict`."""
    df, _ = _engine(subset, engine)
    sensors = [c for c in df.columns if c.startswith("s_")]
    return {"cycles": [{"sensors": {k: float(r[k]) for k in sensors},
                        "settings": {k: float(r[k]) for k in SETTING_COLS}}
                       for r in df.to_dict("records")]}


@lru_cache(maxsize=256)
def _trajectory(subset: str, engine: int) -> dict:
    """Prediction, interval, bound and recommendation after every cycle of one test engine (cached).

    Lists are aligned by cycle 1..n. The true RUL after cycle k is the official
    RUL at the last cycle plus the n - k cycles still recorded after k.
    """
    s = api.load_artifacts(subset)
    df, true_end = _engine(subset, engine)
    n = len(df)
    # one pseudo-engine per prefix: unit k holds cycles 1..k, so a single call predicts every cycle
    rows = np.concatenate([np.arange(k) for k in range(1, n + 1)])
    prefixes = df.iloc[rows].reset_index(drop=True)
    prefixes["unit"] = np.repeat(np.arange(1, n + 1), np.arange(1, n + 1))
    pred = api.serve_frame(s, prefixes)
    # Default level and lead time of the subset, and the same 'plan' horizon as POST /predict.
    level, lead = s.cfg["default_level"], s.cfg["default_lead_time"]
    out = [api.answer(s, float(r), level, lead, 2 * lead) for r in pred]
    return {"subset": subset, "engine": engine, "model": s.name, "level": level, "lead_time": lead,
            "rul_cap": s.cfg["rul_cap"], "cycles": list(range(1, n + 1)),
            "true_rul": [true_end + n - k for k in range(1, n + 1)],
            **{key: [o[key] for o in out] for key in ("rul", "lower", "upper", "decision_bound",
                                                       "recommendation")}}


@router.get("/demo/trajectory", tags=["demo"])
def trajectory(subset: api.Subset = SUBSET, engine: int = ENGINE) -> dict:
    """What `POST /predict` answers after each recorded cycle of a test engine, with the true RUL."""
    try:
        return _trajectory(subset, engine)
    except FileNotFoundError as e:
        raise HTTPException(503, "Model not built yet. Run `make models` first.") from e
