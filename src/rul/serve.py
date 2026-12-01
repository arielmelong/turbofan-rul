"""Build the model served by the API (Phase 6).

The served model is the winner of Phases 2 to 5: gradient boosting on the
features selected per subset (`rul.pipeline.SELECTED`), with the CP-bins
interval chosen in Phase 4 and the decision rule of Phase 5.

* The model is fitted on all training engines (every 3rd window, as in
  Phases 3 to 5).
* The interval is calibrated on out-of-fold scores: 5 folds grouped by engine,
  each scored by a model that never saw it, windows with true RUL <= 150,
  against the capped truth. The served model sees more engines than the fold
  models, so the intervals are, if anything, slightly conservative.
* Half-widths are stored for a grid of levels, per band of predicted RUL.
* The default level follows Phase 5: 90 % on FD001/FD003, 97 % on FD002/FD004.
* The drift monitor reads the raw sensors on FD001/FD003 (v1.0). On FD002/FD004
  the mix of operating regimes dominates the raw distributions, so it reads the
  sensors standardised within each regime; RQ5 measured its false-alarm rate
  (docs/PROJECT.md).

The test set is not used.

Usage:
    python -m rul.serve --subsets FD001 FD002 FD003 FD004
"""

# Paper section 7 ("From study to service"). The docstring above doubles as the
# --help text, so extra notes live in comments. Output per subset, in
# models/<subset>/: model.joblib, pipeline.json, interval.json, config.json and
# drift_monitor.json, all read by rul.api. rul.shifts (RQ5) reuses fit_model and
# calibrate to rebuild the served model on its own folds.

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from rul.benchmark import TRAIN_STRIDE, thin
from rul.cv import MAX_EVAL_RUL, engine_folds, validation_metrics
from rul.data import load_subset
from rul.drift import DriftMonitor, build_monitor
from rul.models import make_baseline
from rul.pipeline import SELECTED, FeatureConfig, FeaturePipeline
from rul.policy import LEAD, conformal_quantile
from rul.uncertainty import rul_bins

FORMAT = 2                      # artifact layout; v1.0 (rul.train) had no format field
N_FOLDS = 5
BAND_EDGES = (50, 100)          # CP-bins bands of predicted RUL (Phase 4)
LEVELS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995)
DEFAULT_LEVEL = {"FD001": 0.9, "FD002": 0.97, "FD003": 0.9, "FD004": 0.97}
MODEL_NAME = "GradientBoosting+features"
MONITOR_SEED = 42               # the seed of v1.0 (rul.train): notebook 03 and the README keep their numbers


def level_key(level: float) -> str:
    """JSON key of a coverage level: 0.9 -> "0.9", 0.995 -> "0.995" (no float noise)."""
    return f"{level:g}"


def fit_model(train: pd.DataFrame, config: FeatureConfig, seed: int):
    """Feature pipeline and gradient boosting fitted on the given engines.

    The model is trained on every TRAIN_STRIDE-th window per engine, as in the studies,
    so the served model is the one that was evaluated.
    """
    pipe = FeaturePipeline(config, seed).fit(train)
    tr = thin(pipe.train_windows(train), TRAIN_STRIDE)
    # sample_weight slows histogram boosting down a lot, even with all-ones weights
    model = make_baseline(seed).fit(tr.X, tr.target, sample_weight=tr.weight if config.weighting else None)
    return pipe, model


def served_monitor(train: pd.DataFrame, pipe: FeaturePipeline, seed: int = MONITOR_SEED) -> DriftMonitor:
    """Drift monitor of the served model: raw sensors on one regime, standardised sensors on six."""
    if pipe.regimes.k == 1:
        return build_monitor(train, pipe.sensors, seed)
    monitor = build_monitor(pipe.normalise(train), pipe.sensors, seed)
    monitor.standardised = True
    return monitor


def out_of_fold(train: pd.DataFrame, config: FeatureConfig, seed: int,
                n_folds: int = N_FOLDS) -> pd.DataFrame:
    """Prediction for every window of every training engine by a model that never saw the engine.

    Same as `rul.cv.cross_val_predict`, but with the served training recipe
    (`fit_model`, thinned windows). Held-out engines keep all their windows.
    Predictions are clipped to [0, cap].
    """
    parts = []
    for k, held in enumerate(engine_folds(train.unit.unique(), n_folds, seed)):
        is_held = train.unit.isin(held)
        pipe, model = fit_model(train[~is_held], config, seed)
        # Features of the held-out engines use the pipeline fitted without them (no leakage).
        va = pipe.train_windows(train[is_held])
        parts.append(pd.DataFrame({"fold": k, "unit": va.unit, "cycle": va.cycle, "rul": va.rul,
                                   "pred": np.clip(model.predict(va.X), 0, config.cap)}))
    return pd.concat(parts, ignore_index=True)


def calibrate(pred: np.ndarray, rul: np.ndarray, cap: float, levels=LEVELS,
              edges=BAND_EDGES, max_rul: float = MAX_EVAL_RUL) -> dict:
    """CP-bins half-width per level and band from out-of-fold predictions.

    `pred` and `rul` are per window, in cycles (`rul` uncapped). Returns the dict
    saved as interval.json: ``halfwidth[level_key(level)]`` is a list with one
    half-width per band of predicted RUL (<50, 50-100, >=100). The served
    interval is [pred - h, pred + h] clipped to [0, cap], h of the prediction's band.
    Raises ValueError if a band has too few windows for a finite quantile.
    """
    # Windows with true RUL <= 150 only, the same population as the validation metrics
    # (cv.MAX_EVAL_RUL): test engines hardly contain younger windows.
    keep = rul <= max_rul
    # Scores against the *capped* truth: the interval covers the quantity the model learns.
    pred, scores = pred[keep], np.abs(np.minimum(rul[keep], cap) - pred[keep])
    # Bands are assigned on the prediction, which is all that is known at serving time.
    band = rul_bins(pred, edges)
    n_bands = len(edges) + 1
    halfwidth = {}
    for level in levels:
        q = [conformal_quantile(scores[band == b], 1 - level) for b in range(n_bands)]
        if not np.all(np.isfinite(q)):
            raise ValueError(f"too few calibration windows for level {level}: {np.bincount(band)}")
        halfwidth[level_key(level)] = [round(v, 3) for v in q]
    return {"method": "CP-bins", "edges": list(edges), "max_rul": max_rul,
            "n_windows": np.bincount(band, minlength=n_bands).tolist(), "halfwidth": halfwidth}


def save(model_dir: Path, subset: str, pipe: FeaturePipeline, model, interval: dict,
         monitor: DriftMonitor | None, default_level: float, validation: dict | None = None) -> None:
    """Write the artifacts read by `rul.api`."""
    model_dir.mkdir(parents=True, exist_ok=True)
    for old in ("cnn.pt", "baseline.joblib", "preprocessor.json", "drift_monitor.json"):
        (model_dir / old).unlink(missing_ok=True)       # v1.0 layout, or a stale monitor
    joblib.dump(model, model_dir / "model.joblib")
    if monitor is not None:
        monitor.save(model_dir / "drift_monitor.json")

    def write(name, obj):          # newline="\n": artifacts have the same bytes on every OS
        (model_dir / name).write_text(json.dumps(obj, indent=2), newline="\n")

    write("pipeline.json", pipe.to_dict())
    write("interval.json", interval)
    write("config.json", {
        "format": FORMAT, "subset": subset, "model": MODEL_NAME,
        "window": pipe.config.window, "rul_cap": pipe.config.cap,
        "default_level": default_level, "default_lead_time": LEAD,
        # model.joblib is a pickle: load it with the same scikit-learn version
        "sklearn_version": sklearn.__version__,
        "validation": validation or {}})


def build(subset: str, data_dir: Path, out_dir: Path, seed: int = 0) -> dict:
    """Calibrate on out-of-fold predictions, fit the final model on all training engines, save.

    Only the training file of `subset` is read. Returns a summary for the console.
    """
    # [0]: training frame only; the test set plays no part in building the service.
    train = load_subset(data_dir, subset)[0]
    config = SELECTED[subset]
    t0 = time.time()
    oof = out_of_fold(train, config, seed)
    interval = calibrate(oof.pred.to_numpy(), oof.rul.to_numpy(float), config.cap)
    validation = validation_metrics(oof)
    # The final model sees every training engine; the fold models only served calibration.
    pipe, model = fit_model(train, config, seed)
    monitor = served_monitor(train, pipe)
    save(out_dir / subset, subset, pipe, model, interval, monitor, DEFAULT_LEVEL[subset], validation)
    return {"subset": subset, "seconds": time.time() - t0, "validation": validation,
            "interval": interval, "drift_monitor": "standardised" if monitor.standardised else "raw"}


def main() -> None:
    """Command-line entry point: build the artifacts of the requested subsets."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subsets", nargs="+", default=list(SELECTED))
    p.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--out-dir", type=Path, default=Path("models"))
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    for subset in a.subsets:
        r = build(subset, a.data_dir, a.out_dir, a.seed)
        level = level_key(DEFAULT_LEVEL[subset])
        q = r["interval"]["halfwidth"][level]
        print(f"{subset}: validation RMSE {r['validation']['rmse']:.2f} (true RUL <= {MAX_EVAL_RUL}), "
              f"{level} half-widths per band {q}, drift monitor on {r['drift_monitor']} sensors "
              f"({r['seconds']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
