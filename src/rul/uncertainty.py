"""Prediction intervals for the RUL (Phase 4, RQ2).

Four ways to turn the gradient-boosting model into a 1 - alpha interval:

* ``QR``       - quantile regression (gradient boosting with the pinball loss at
                 alpha/2 and 1 - alpha/2), not calibrated: the reference;
* ``CP``       - conformal prediction on the absolute residual of the point model;
* ``CP-bins``  - the same, calibrated separately per band of predicted RUL
                 (Mondrian conformal), so that the width can follow the error;
* ``CQR``      - conformalised quantile regression (Romano et al., 2019).

The conformal methods use CV+ (Barber et al., 2021): every calibration window
gets its score from the fold model that did not see its engine, and a new window
is predicted by all fold models. Calibration therefore uses every fitting engine,
not a small held-out subset, and never scores an engine with a model trained on it.

The intervals are for the capped RUL, the quantity the model learns. Bounds are
clipped to [0, cap]: an upper bound at the cap means "at least that much".

Paper section 5. Driven by ``scripts/uncertainty_study.py``; the served interval
(``rul.serve``) is the split-conformal CP-bins variant in ``rul.policy``.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ALPHA = 0.1
CHUNK = 256                        # points per block in cv_plus (memory: CHUNK x n_calibration)


def make_quantile_model(quantile: float, seed: int = 42) -> HistGradientBoostingRegressor:
    """Gradient boosting with the pinball loss, same settings as `rul.models.make_baseline`."""
    return HistGradientBoostingRegressor(loss="quantile", quantile=quantile, max_iter=400,
                                         learning_rate=0.05, max_leaf_nodes=31, random_state=seed)


def _order_stat(values: np.ndarray, k: int, n: int) -> np.ndarray:
    """k-th smallest (1-based) per row; -inf below 1, +inf above n.

    The infinite cases are the conformal convention for too few calibration
    scores: the interval is then unbounded rather than falsely narrow.
    """
    if k < 1:
        return np.full(len(values), -np.inf)
    if k > n:
        return np.full(len(values), np.inf)
    return np.partition(values, k - 1, axis=1)[:, k - 1]


def cv_plus(base_lo: np.ndarray, base_hi: np.ndarray, scores: np.ndarray, fold: np.ndarray,
            alpha: float = ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """CV+ interval for new points.

    base_lo, base_hi : (n_points, K) predictions of each fold model for the lower and the
                       upper base (the point prediction twice for CP, the two quantiles for CQR)
    scores           : (n_cal,) conformity score of each calibration window, from its fold model
    fold             : (n_cal,) index of that fold model

    Returns (lo, hi), each (n_points,), unclipped (the caller clips to [0, cap]).
    """
    base_lo, base_hi = np.atleast_2d(base_lo), np.atleast_2d(base_hi)
    n = len(scores)
    # Order-statistic ranks of Barber et al. (2021): the floor(alpha (n+1))-th
    # smallest of (pred - score) and the ceil((1-alpha)(n+1))-th smallest of
    # (pred + score). The "+1" is the finite-sample correction that gives the
    # coverage guarantee (1 - 2 alpha in theory, close to 1 - alpha in practice).
    k_lo = int(np.floor(alpha * (n + 1)))
    k_hi = int(np.ceil((1 - alpha) * (n + 1)))
    lo, hi = np.empty(len(base_lo)), np.empty(len(base_hi))
    # Chunked over new points: the (points x calibration windows) matrix would
    # not fit in memory for all test windows at once.
    for s in range(0, len(base_lo), CHUNK):
        sl = slice(s, s + CHUNK)
        # base[:, fold] picks, for each calibration window i, the prediction of the
        # fold model that did not see i's engine; this pairing is what makes it CV+.
        lo[sl] = _order_stat(base_lo[sl][:, fold] - scores[None, :], k_lo, n)
        hi[sl] = _order_stat(base_hi[sl][:, fold] + scores[None, :], k_hi, n)
    return lo, hi


def cv_plus_binned(base_lo, base_hi, scores, fold, cal_bin, point_bin, alpha: float = ALPHA):
    """CV+ calibrated separately within each bin (Mondrian conformal).

    `cal_bin` assigns calibration windows to bins, `point_bin` the new points.
    Bins are bands of *predicted* RUL (see `rul_bins`), known at prediction time,
    so a new point can be routed to its band without its true RUL.
    """
    base_lo, base_hi = np.atleast_2d(base_lo), np.atleast_2d(base_hi)
    # A band with no calibration window stays unbounded (-inf, +inf).
    lo, hi = np.full(len(base_lo), -np.inf), np.full(len(base_lo), np.inf)
    for b in np.unique(point_bin):
        p, c = point_bin == b, cal_bin == b
        if c.any():
            lo[p], hi[p] = cv_plus(base_lo[p], base_hi[p], scores[c], fold[c], alpha)
    return lo, hi


def rul_bins(pred: np.ndarray, edges: tuple[float, ...] = (50, 100)) -> np.ndarray:
    """Band of predicted RUL: 0 below 50, 1 from 50 to 100, 2 above.

    Edges are left-closed (np.digitize): exactly 50 falls in band 1, exactly 100 in band 2.
    """
    return np.digitize(pred, edges)


def absolute_scores(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Conformity score of CP and CP-bins: |true RUL - prediction|, in cycles."""
    return np.abs(np.asarray(y, float) - pred)


def cqr_scores(y: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
    """Distance outside the quantile band, negative inside it (Romano et al., 2019)."""
    y = np.asarray(y, float)
    return np.maximum(q_lo - y, y - q_hi)


def winkler_score(y, lo, hi, alpha: float = ALPHA) -> np.ndarray:
    """Interval score per point: width, plus 2 / alpha times the distance by which y misses.

    Lower is better; it rewards narrow intervals but penalises misses, so it
    ranks methods with different coverage on one scale (the selection criterion of RQ2).
    """
    y = np.asarray(y, float)
    return (hi - lo) + 2 / alpha * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def interval_metrics(y, lo, hi, alpha: float = ALPHA) -> dict:
    """Coverage, width and interval score; `below` is the share whose true RUL is under the lower bound."""
    y = np.asarray(y, float)
    return {"coverage": float(np.mean((lo <= y) & (y <= hi))),
            "width": float(np.mean(hi - lo)),
            "winkler": float(np.mean(winkler_score(y, lo, hi, alpha))),
            "below": float(np.mean(y < lo)),
            "above": float(np.mean(y > hi)),
            "n": int(len(y))}
