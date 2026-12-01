"""Evaluation metrics for remaining-useful-life prediction.

Point metrics (RMSE, MAE, the asymmetric NASA/PHM08 score, late share) and the
bootstrap intervals used to say how sure a ranking is (paper sections 2 and 4,
RQ1). All errors are in cycles (flights for N-CMAPSS). The key convention is
that uncertainty comes from resampling *engines*, never individual windows,
because windows of one engine are strongly correlated.
"""

from __future__ import annotations

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error, in the unit of the target (cycles)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error, in the unit of the target (cycles)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_pred - y_true)))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Asymmetric scoring function of the PHM08 challenge (lower is better).

    Late predictions (predicting more life than remains) are penalised more
    heavily than early ones, because they are the dangerous mistake.
    """
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    # d < 0 is an early prediction (time constant 13), d > 0 a late one (time
    # constant 10, so it grows faster). The score is a sum, not a mean: it scales
    # with the number of engines and is only comparable on the same test set.
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def rmse_capped(y_true: np.ndarray, y_pred: np.ndarray, cap: float) -> float:
    """RMSE against the true RUL clipped at `cap`.

    Many publications on C-MAPSS clip the test RUL the same way as the
    training target. Reporting both conventions keeps comparisons honest.
    """
    return rmse(np.minimum(np.asarray(y_true, float), cap), y_pred)


def late_share(y_true: np.ndarray, y_pred: np.ndarray, horizon: float = 30) -> float:
    """Share of engines close to failure (true RUL < horizon) whose RUL is over-estimated.

    Over-estimating the remaining life near failure is the dangerous mistake.
    Returns NaN if no engine is within the horizon.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    near = y_true < horizon
    return float(np.mean(y_pred[near] > y_true[near])) if near.any() else float("nan")


def bootstrap_ci(y_true, y_pred, metric=rmse, n_boot: int = 5000, level: float = 0.95,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval of `metric`, resampling engines with replacement.

    Captures the uncertainty that comes from having only a few test engines,
    which the spread over training seeds does not.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    rng = np.random.default_rng(seed)
    # One row of indices per resample; here one sample = one test engine.
    idx = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    values = np.array([metric(y_true[i], y_pred[i]) for i in idx])
    alpha = (1 - level) / 2
    return float(np.quantile(values, alpha)), float(np.quantile(values, 1 - alpha))


def paired_bootstrap(y_true, pred_a, pred_b, metric=rmse, n_boot: int = 5000, level: float = 0.95,
                     seed: int = 0) -> dict:
    """Compare two models on the same engines: metric(b) - metric(a) with a bootstrap interval.

    Both models are evaluated on the same resampled engines, so the shared
    difficulty of each engine cancels out. `share_b_not_worse` is the share of
    resamples in which model b is at least as good as model a (lower metric).
    """
    y_true = np.asarray(y_true, float)
    pred_a, pred_b = np.asarray(pred_a, float), np.asarray(pred_b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    diffs = np.array([metric(y_true[i], pred_b[i]) - metric(y_true[i], pred_a[i]) for i in idx])
    alpha = (1 - level) / 2
    return {"diff": metric(y_true, pred_b) - metric(y_true, pred_a),
            "ci_low": float(np.quantile(diffs, alpha)), "ci_high": float(np.quantile(diffs, 1 - alpha)),
            "share_b_not_worse": float(np.mean(diffs <= 0))}


def _engine_sse(y_true, pred, codes, n_groups):
    """Sum of squared errors per engine (``codes`` maps each window to its engine index)."""
    return np.bincount(codes, weights=(np.asarray(pred, float) - y_true) ** 2, minlength=n_groups)


def cluster_bootstrap_rmse(y_true, pred_a, pred_b=None, groups=None, n_boot: int = 2000,
                           level: float = 0.95, seed: int = 0) -> dict:
    """RMSE over many windows per engine, with intervals from resampling whole engines.

    Windows of one engine are strongly correlated, so resampling windows would
    give far too narrow intervals. With `pred_b`, also returns the paired
    difference RMSE(b) - RMSE(a) on the same resampled engines.

    ``groups`` holds the engine id of every window. Returns a dict with ``rmse``,
    ``ci_low``, ``ci_high`` and, with ``pred_b``, a nested ``diff`` dict shaped
    like the output of ``paired_bootstrap``.
    """
    y_true = np.asarray(y_true, float)
    _, codes = np.unique(groups, return_inverse=True)
    n_groups = codes.max() + 1
    counts = np.bincount(codes, minlength=n_groups)
    idx = np.random.default_rng(seed).integers(0, n_groups, size=(n_boot, n_groups))
    # Engines have different numbers of windows, so each resample's RMSE divides
    # by the number of windows it actually contains, not by n_groups.
    n = counts[idx].sum(axis=1)
    alpha = (1 - level) / 2

    # Per-engine SSE is computed once; each resample then just sums n_groups
    # values instead of recomputing errors over all windows.
    sse_a = _engine_sse(y_true, pred_a, codes, n_groups)
    boot_a = np.sqrt(sse_a[idx].sum(axis=1) / n)
    out = {"rmse": rmse(y_true, pred_a),
           "ci_low": float(np.quantile(boot_a, alpha)), "ci_high": float(np.quantile(boot_a, 1 - alpha))}
    if pred_b is not None:
        boot_b = np.sqrt(_engine_sse(y_true, pred_b, codes, n_groups)[idx].sum(axis=1) / n)
        diffs = boot_b - boot_a
        out["diff"] = {"diff": rmse(y_true, pred_b) - rmse(y_true, pred_a),
                       "ci_low": float(np.quantile(diffs, alpha)),
                       "ci_high": float(np.quantile(diffs, 1 - alpha)),
                       "share_b_not_worse": float(np.mean(diffs <= 0))}
    return out
