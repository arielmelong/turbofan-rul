"""Phase 3 (RQ1): the model comparison.

Every model sees the same split, the same per-regime standardised windows and
the same capped target. Per subset and seed:

* the training engines are split 80 / 20 by engine; the 20 % (validation) are
  used for early stopping of the networks and reported, never for choosing models;
* the feature pipeline is fitted on the 80 % only;
* every model is trained on every 3rd window of each training engine, counted
  back from failure (`TRAIN_STRIDE`). Consecutive windows share 29 of their 30
  cycles; the thinning makes MiniRocket, DrCIF and InceptionTime affordable on a
  laptop CPU, and applying it to every model keeps the comparison fair. Its cost
  is measured on gradient boosting (`GB-all-windows`, reported, not ranked);
* each model predicts the last window of every official test engine, once.

Gradient boosting appears twice: with the v1.0 summary features (the same
information as the sequence models get) and with the features selected in
Phase 2 (baseline and age), which the sequence models do not receive.
Hyperparameters are the published defaults, with the exceptions documented
in `MODELS`; nothing is tuned on the test set.

Paper section 4. Driven by ``scripts/benchmark.py`` (C-MAPSS) and reused by
``scripts/ncmapss_study.py`` (RQ6).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, fields, replace

import numpy as np
import pandas as pd
import torch

from rul.cv import validation_metrics
from rul.metrics import late_share, nasa_score, rmse, rmse_capped
from rul.models import InceptionTimeRegressor, fit_network, make_baseline, predict_cnn, train_cnn
from rul.pipeline import SELECTED, FeatureConfig, FeaturePipeline, WindowSet

VAL_SHARE = 0.2
TRAIN_STRIDE = 3
N_JOBS = 4                      # aeon models (numba / joblib threads)


@dataclass
class Split:
    """Windows of one subset and seed, in two feature sets: v1.0 ("default") and Phase 2 ("selected").

    ``train`` also holds "all": the default features without thinning, for the
    GB-all-windows control. ``val`` and ``test`` are never thinned.
    """

    train: dict[str, WindowSet]
    val: dict[str, WindowSet]
    test: dict[str, WindowSet]
    selected: FeatureConfig


def thin(ws: WindowSet, stride: int) -> WindowSet:
    """Keep every `stride`-th window per engine, counted back from failure (all fields filtered together)."""
    keep = _every_nth_window(ws.unit, stride)
    return replace(ws, **{f.name: getattr(ws, f.name)[keep] for f in fields(ws)})


def make_split(train: pd.DataFrame, test: pd.DataFrame, subset: str, seed: int,
               stride: int = TRAIN_STRIDE) -> Split:
    """Split training engines 80 / 20 by engine (seeded) and build all window sets.

    `train` and `test` are raw C-MAPSS frames for `subset`. Both feature sets
    use the same validation engines, so their scores are paired.
    """
    units = np.random.default_rng(seed).permutation(train.unit.unique())
    val_units = units[: int(round(VAL_SHARE * len(units)))]
    is_val = train.unit.isin(val_units)
    out = Split({}, {}, {}, SELECTED[subset])
    for name, cfg in (("default", FeatureConfig()), ("selected", SELECTED[subset])):
        # Fitted on the training engines only; validation and test reuse its regimes and scaling.
        pipe = FeaturePipeline(cfg, seed).fit(train[~is_val])
        full = pipe.train_windows(train[~is_val])
        out.train[name] = thin(full, stride)
        if name == "default":
            out.train["all"] = full
        out.val[name] = pipe.train_windows(train[is_val])
        out.test[name] = pipe.last_windows(test)
    return out


def _sequences(ws: WindowSet) -> np.ndarray:
    """(n, window, sensors) -> (n, channels, length), the layout aeon expects."""
    return np.ascontiguousarray(ws.windows.transpose(0, 2, 1), dtype=np.float64)  # catch22 needs float64


# ---------------------------------------------------------------- models
# Each entry: fit on the split, return a function that predicts a WindowSet.
# The returned function takes the name of a part ("val" or "test") and returns
# raw predictions in cycles; run_model clips them to [0, cap].
def fit_gb_default(split: Split, seed: int) -> Callable:
    """Gradient boosting on the v1.0 summary features (same information as the sequence models)."""
    model = make_baseline(seed).fit(split.train["default"].X, split.train["default"].target)
    return lambda part: model.predict(getattr(split, part)["default"].X)


def fit_gb_all_windows(split: Split, seed: int) -> Callable:
    """Control: GB trained on every window, to measure what the thinning costs."""
    model = make_baseline(seed).fit(split.train["all"].X, split.train["all"].target)
    return lambda part: model.predict(getattr(split, part)["default"].X)


def fit_gb_selected(split: Split, seed: int) -> Callable:
    """Gradient boosting on the Phase 2 features selected for this subset (the served model)."""
    tr = split.train["selected"]
    # Passing None rather than all-ones weights: sample_weight slows histogram boosting down.
    weight = tr.weight if split.selected.weighting else None
    model = make_baseline(seed).fit(tr.X, tr.target, sample_weight=weight)
    return lambda part: model.predict(getattr(split, part)["selected"].X)


def fit_cnn(split: Split, seed: int) -> Callable:
    """1D CNN on the raw windows; the validation engines drive early stopping."""
    tr, va = split.train["default"], split.val["default"]
    model, _ = train_cnn(tr.windows, tr.target.astype(np.float32), va.windows, va.target.astype(np.float32),
                         epochs=100, seed=seed)
    return lambda part: predict_cnn(model, getattr(split, part)["default"].windows)


def fit_inception(split: Split, seed: int) -> Callable:
    """InceptionTime on the raw windows, trained with the same loop as the CNN."""
    tr, va = split.train["default"], split.val["default"]
    # Seed before building the network: fit_network's seed only orders the mini-batches.
    torch.manual_seed(seed)
    model = InceptionTimeRegressor(tr.windows.shape[2], window=tr.windows.shape[1])
    model, _ = fit_network(model, tr.windows, tr.target.astype(np.float32), va.windows,
                           va.target.astype(np.float32), epochs=100, patience=15, seed=seed)
    return lambda part: predict_cnn(model, getattr(split, part)["default"].windows)


def fit_minirocket(split: Split, seed: int) -> Callable:
    """MiniRocket (aeon defaults): random convolution features plus a ridge regression."""
    # Imported lazily: aeon/numba is heavy and only needed for this study.
    from aeon.regression.convolution_based import MiniRocketRegressor

    tr = split.train["default"]
    model = MiniRocketRegressor(random_state=seed, n_jobs=N_JOBS).fit(_sequences(tr), tr.target)
    return lambda part: model.predict(_sequences(getattr(split, part)["default"]))


def fit_drcif(split: Split, seed: int, n_estimators: int = 50) -> Callable:
    """DrCIF with 50 trees instead of aeon's default 200, for the CPU budget."""
    from aeon.regression.interval_based import DrCIFRegressor

    tr = split.train["default"]
    model = DrCIFRegressor(n_estimators=n_estimators, random_state=seed, n_jobs=N_JOBS)
    model.fit(_sequences(tr), tr.target)
    return lambda part: model.predict(_sequences(getattr(split, part)["default"]))


def _every_nth_window(unit: np.ndarray, n: int) -> np.ndarray:
    """Keep every n-th window of each engine, counted back from its last window (failure).

    Counting from the end guarantees every engine keeps its window at failure,
    the most informative one, whatever its length. Returns a boolean mask.
    """
    pos_from_end = pd.Series(unit).groupby(unit).cumcount(ascending=False).to_numpy()
    return pos_from_end % n == 0


MODELS: dict[str, Callable] = {
    "GB": fit_gb_default,
    "GB+features": fit_gb_selected,
    "CNN": fit_cnn,
    "InceptionTime": fit_inception,
    "MiniRocket": fit_minirocket,
    "DrCIF": fit_drcif,
    "GB-all-windows": fit_gb_all_windows,
}
CONTROLS = {"GB-all-windows"}                    # reported, left out of the ranking


# ---------------------------------------------------------------- one run
def run_model(name: str, split: Split, test_rul: np.ndarray, seed: int, cap: int = 125,
              fit: Callable | None = None) -> dict:
    """Fit `MODELS[name]` (or `fit`, same signature) on the split; score validation and test engines.

    `test_rul` is the official (uncapped) RUL of the test engines, in unit order.
    Predictions are clipped to [0, cap] cycles. Returns validation metrics
    (``cv.validation_metrics``), test metrics, wall-clock fit/predict seconds
    and the rounded test predictions per unit.
    """
    t0 = time.time()
    predict = (fit or MODELS[name])(split, seed)
    fit_s = time.time() - t0
    # Unit/RUL bookkeeping is the same for both feature sets; only X differs.
    val_ws = split.val["default"]
    val = pd.DataFrame({"unit": val_ws.unit, "rul": val_ws.rul, "pred": np.clip(predict("val"), 0, cap)})
    t0 = time.time()
    pred = np.clip(predict("test"), 0, cap)
    pred_s = time.time() - t0
    return {
        "val": validation_metrics(val),
        "test": {"rmse": rmse(test_rul, pred), "rmse_capped": rmse_capped(test_rul, pred, cap),
                 "nasa_score": nasa_score(test_rul, pred), "late_share_30": late_share(test_rul, pred, 30)},
        "fit_seconds": fit_s, "predict_seconds": pred_s,
        "unit": split.test["default"].unit.tolist(), "pred": np.round(pred, 3).tolist(),
    }
