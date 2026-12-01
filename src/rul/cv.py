"""Cross-validation grouped by engine, and validation metrics (Phase 2 protocol).

Every fold holds out whole engines. The feature pipeline (regimes, scaling,
sensor selection) is fitted on the training folds only, so nothing about the
held-out engines leaks into preprocessing. The result is an out-of-fold (OOF)
prediction for every window of every training engine; later phases reuse these
trajectories for interval calibration and the maintenance simulation.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from rul.metrics import late_share, rmse
from rul.models import make_baseline
from rul.pipeline import FeatureConfig, FeaturePipeline

# Validation errors are measured on windows with at most this many cycles left:
# the largest cap candidate. Beyond it no candidate model can predict the RUL,
# and the test engines hardly contain such windows (notebook 04, section 8).
MAX_EVAL_RUL = 150


def engine_folds(units, n_splits: int = 5, seed: int = 0) -> list[np.ndarray]:
    """Split the engines into `n_splits` disjoint groups, at random."""
    perm = np.random.default_rng(seed).permutation(np.unique(units))
    return [np.sort(part) for part in np.array_split(perm, n_splits)]


def cross_val_predict(train: pd.DataFrame, config: FeatureConfig, n_splits: int = 5, seed: int = 0,
                      model_factory: Callable = make_baseline) -> pd.DataFrame:
    """Out-of-fold predictions for every window of every training engine."""
    parts = []
    for k, held in enumerate(engine_folds(train.unit.unique(), n_splits, seed)):
        is_held = train.unit.isin(held)
        pipe = FeaturePipeline(config, seed).fit(train[~is_held])
        tr, va = pipe.train_windows(train[~is_held]), pipe.train_windows(train[is_held])
        # sample_weight slows scikit-learn's histogram boosting down a lot, even with all-ones weights
        weight = tr.weight if config.weighting else None
        model = model_factory(seed).fit(tr.X, tr.target, sample_weight=weight)
        parts.append(pd.DataFrame({"fold": k, "unit": va.unit, "cycle": va.cycle, "rul": va.rul,
                                   "pred": np.clip(model.predict(va.X), 0, config.cap)}))
    return pd.concat(parts, ignore_index=True)


def validation_metrics(oof: pd.DataFrame, pred_col: str = "pred", max_rul: float = MAX_EVAL_RUL) -> dict:
    """Errors in cycles against the true RUL.

    * rmse        - windows with true RUL <= max_rul (primary metric)
    * rmse_near   - windows with true RUL <= 50, where maintenance decisions are made
    * late_share_30 - share of windows with true RUL < 30 whose RUL is over-estimated
    * rmse_capped125_all - all windows against the truth capped at 125 (v1.0 convention)
    """
    y, p = oof.rul.to_numpy(float), oof[pred_col].to_numpy(float)
    m, near = y <= max_rul, y <= 50
    return {"rmse": rmse(y[m], p[m]), "rmse_near": rmse(y[near], p[near]),
            "late_share_30": late_share(y, p, horizon=30),
            "rmse_capped125_all": rmse(np.minimum(y, 125), p), "n_windows": int(m.sum())}
