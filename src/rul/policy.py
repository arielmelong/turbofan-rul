"""Maintenance decisions from RUL predictions (Phase 5, RQ3).

Decision model (docs/PROJECT.md, "Phase 5 protocol"):

* a replacement needs a lead time of ``lead`` cycles to organise;
* at every cycle t the policy sees the current estimate; the first time the
  estimate is at or below its threshold, the replacement happens at t + lead;
* the replacement is preventive if the engine still runs at t + lead (true RUL
  at t >= lead), and costs C_p; otherwise, or if the rule never fires, the
  engine fails and costs C_f.

Costs are compared as a renewal-reward rate: total cost over total cycles of
use, times the mean lifetime, in units of C_p. Wasted life is paid through more
frequent replacements, so it needs no price per cycle: replacing at the last
possible moment costs 1, running to failure costs C_f / C_p.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.stats import weibull_min

from rul.uncertainty import rul_bins

LEAD = 10


# ---------------------------------------------------------------- simulation
def engine_slices(unit: np.ndarray) -> list[slice]:
    """Contiguous blocks of each engine; `unit` must be sorted (by unit, then cycle)."""
    starts = np.r_[0, np.flatnonzero(np.diff(unit)) + 1]
    return [slice(a, b) for a, b in zip(starts, np.r_[starts[1:], len(unit)], strict=True)]


def first_crossing(unit: np.ndarray, cycle: np.ndarray, est: np.ndarray,
                   thresholds: np.ndarray) -> np.ndarray:
    """First cycle at which each estimate drops to or below each threshold.

    unit, cycle : (n,) sorted by unit, then cycle
    est         : (n,) or (P, n) estimates (point predictions or lower bounds)
    thresholds  : (Q,)
    returns     : (P, Q, n_engines) cycles, +inf where the rule never fires
    """
    est = np.atleast_2d(est)
    thresholds = np.atleast_1d(np.asarray(thresholds, float))
    slices = engine_slices(unit)
    out = np.full((len(est), len(thresholds), len(slices)), np.inf)
    for j, sl in enumerate(slices):
        c = np.r_[cycle[sl].astype(float), np.inf]
        neg_min = -np.minimum.accumulate(est[:, sl], axis=1)          # non-decreasing in time
        for p in range(len(est)):
            out[p, :, j] = c[np.searchsorted(neg_min[p], -thresholds, side="left")]
    return out


def outcomes(fire: np.ndarray, life: np.ndarray, lead: int = LEAD) -> tuple[np.ndarray, np.ndarray]:
    """Failed flag and cycles of use, for decisions taken at cycle `fire` (inf: never)."""
    failed = ~(fire + lead <= life)
    return failed, np.where(failed, life, fire + lead)


def age_outcomes(age: float, life: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replacement at a fixed age: preventive if the engine is still running at that age."""
    failed = life < age
    return failed, np.minimum(life, age).astype(float)


def oracle_outcomes(life: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replacement at the last possible moment, no life wasted."""
    return np.zeros(len(life), bool), np.asarray(life, float)


def normalised_cost(failed: np.ndarray, used: np.ndarray, life: np.ndarray, ratio: float) -> np.ndarray:
    """Cost rate times the mean lifetime, in units of C_p (last axis: engines)."""
    cost = np.where(failed, ratio, 1.0).sum(axis=-1)
    return cost / used.sum(axis=-1) * np.mean(life)


# ---------------------------------------------------------------- fixed age
def weibull_optimal_age(lifetimes: np.ndarray, ratio: float) -> float:
    """Age that minimises the long-run cost rate under a Weibull fit of the lifetimes.

    rate(a) = (C_p R(a) + C_f (1 - R(a))) / integral_0^a R(u) du, with R the survival function.
    Returns the grid end (beyond every lifetime: run to failure) when no earlier age is better.
    """
    shape, _, scale = weibull_min.fit(np.asarray(lifetimes, float), floc=0)
    grid = np.arange(0, 3 * np.max(lifetimes) + 1, dtype=float)
    surv = weibull_min.sf(grid, shape, scale=scale)
    used = cumulative_trapezoid(surv, grid, initial=0)
    rate = (surv[1:] + ratio * (1 - surv[1:])) / used[1:]
    return float(grid[1:][np.argmin(rate)])


# ---------------------------------------------------------------- CP-bins lower bound
def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """ceil((1 - alpha)(n + 1))-th smallest score; +inf when there are too few scores."""
    n = len(scores)
    k = int(np.ceil((1 - alpha) * (n + 1)))
    return float(np.inf) if k > n else float(np.partition(scores, k - 1)[k - 1])


def cp_bins_halfwidth(pred: np.ndarray, cal_pred: np.ndarray, cal_scores: np.ndarray,
                      alphas: np.ndarray, edges: tuple[float, ...] = (50, 100)) -> np.ndarray:
    """Split-conformal half-width per band of predicted RUL, (n_alphas, n_points).

    Each point gets the conformal quantile of the calibration scores whose predicted
    RUL falls in its band; a band without calibration scores gets +inf.
    """
    alphas = np.atleast_1d(alphas)
    point_bin, cal_bin = rul_bins(pred, edges), rul_bins(cal_pred, edges)
    out = np.full((len(alphas), len(pred)), np.inf)
    for b in np.unique(point_bin):
        s = cal_scores[cal_bin == b]
        out[:, point_bin == b] = np.array([conformal_quantile(s, a) for a in alphas])[:, None]
    return out


# ---------------------------------------------------------------- serving (Phase 6)
RECOMMENDATIONS = ("ok", "plan", "replace")


def decision_bound(pred: float, near_halfwidth: float) -> float:
    """Prediction minus the interval half-width of the band closest to failure (>= 0).

    Phase 5 found the per-band lower bound non-monotone at the band edge (a larger
    prediction can give a lower bound); subtracting one margin keeps the rule monotone.
    """
    return max(float(pred) - float(near_halfwidth), 0.0)


def recommend(bound: float, lead: int = LEAD, horizon: int = 2 * LEAD) -> str:
    """'replace': order the replacement now, the Phase 5 rule (bound <= lead) has fired.
    'plan': the rule fires within `horizon` cycles if the bound keeps falling one per cycle.
    'ok': otherwise.
    """
    if bound <= lead:
        return "replace"
    return "plan" if bound <= lead + horizon else "ok"
