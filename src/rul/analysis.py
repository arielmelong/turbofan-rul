"""Data-analysis helpers: prognostic quality of sensors, engine heterogeneity,
noise structure and degradation onset.

The three sensor criteria follow Coble & Hines (2009). Each lies in [0, 1],
higher is better:

* monotonicity   - does the signal move in one direction over an engine's life?
* trendability   - do all engines follow the same shape over their (normalised) life?
* prognosability - do engines end at the same value at failure, relative to how far they travel?

Used by the data analysis (notebook 04) that motivates the choices of paper
sections 2 and 3 (RUL cap, baseline feature, regimes); `fault_modes` is reused
by ``scripts/uncertainty_study.py`` to report interval coverage per fault mode.
Nothing here feeds the served model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rul.data import INDEX_COLS


def _per_engine(df: pd.DataFrame, col: str, span: int | None = None) -> list[np.ndarray]:
    """Trajectory of `col` for every engine in cycle order, optionally EWMA-smoothed."""
    out = []
    for _, g in df.sort_values(INDEX_COLS).groupby("unit"):
        x = g[col]
        if span:
            x = x.ewm(span=span, adjust=False).mean()
        out.append(x.to_numpy(float))
    return out


def monotonicity(df: pd.DataFrame, col: str, span: int | None = 10) -> float:
    """Mean over engines of |#increases - #decreases| / (n - 1)."""
    vals = []
    for x in _per_engine(df, col, span):
        d = np.diff(x)
        if len(d):
            vals.append(abs((d > 0).sum() - (d < 0).sum()) / len(d))
    return float(np.mean(vals))


def trendability(df: pd.DataFrame, col: str, span: int | None = 10, n_points: int = 100) -> float:
    """Smallest absolute correlation between two engines' trajectories over normalised life."""
    grid = np.linspace(0, 1, n_points)
    rows = []
    # Engines have different lifetimes: resample each onto a common 0..1 life grid.
    for x in _per_engine(df, col, span):
        rows.append(np.interp(grid, np.linspace(0, 1, len(x)), x))
    m = np.vstack(rows)
    # A flat trajectory has no defined correlation; leave it out.
    m = m[m.std(axis=1) > 0]
    if len(m) < 2:
        return 0.0
    c = np.abs(np.corrcoef(m))
    return float(c[np.triu_indices_from(c, k=1)].min())


def prognosability(df: pd.DataFrame, col: str, n_edge: int = 10) -> float:
    """exp(-std(value at failure) / mean |value at failure - value at start|)."""
    starts, ends = [], []
    for x in _per_engine(df, col):
        starts.append(x[:n_edge].mean())
        ends.append(x[-n_edge:].mean())
    starts, ends = np.asarray(starts), np.asarray(ends)
    travel = np.abs(ends - starts).mean()
    return float(np.exp(-ends.std() / travel)) if travel > 0 else 0.0


def sensor_quality(df: pd.DataFrame, sensors: list[str], span: int | None = 10) -> pd.DataFrame:
    """The three criteria per sensor and their sum (the 'fitness' of Coble & Hines)."""
    rows = {s: {"monotonicity": monotonicity(df, s, span), "trendability": trendability(df, s, span),
                "prognosability": prognosability(df, s)} for s in sensors}
    out = pd.DataFrame(rows).T
    out["sum"] = out.sum(axis=1)
    return out.sort_values("sum", ascending=False)


def between_engine_share(df: pd.DataFrame, sensors: list[str], first_cycles: int = 30) -> pd.Series:
    """Share of healthy-phase variance that lies between engines (intraclass correlation, ICC(1)).

    Uses the first `first_cycles` cycles, where wear is negligible: a high share
    means engines start at different levels, not that they wear differently.
    The variance of the engine means still contains noise (within-engine variance
    divided by the cycles per engine); it is subtracted before taking the share.
    """
    early = df[df.cycle <= first_cycles]
    g = early.groupby("unit")
    n_per_engine = g.size().mean()
    out = {}
    for s in sensors:
        within = g[s].var().mean()
        between = max(g[s].mean().var() - within / n_per_engine, 0.0)
        if between + within > 1e-12:
            out[s] = between / (between + within)
    return pd.Series(out).sort_values(ascending=False)


def residual_autocorr(df: pd.DataFrame, sensors: list[str], first_cycles: int = 60) -> pd.Series:
    """Median lag-1 autocorrelation of the healthy-phase noise after removing each engine's linear trend."""
    early = df[df.cycle <= first_cycles]
    out = {}
    for s in sensors:
        vals = []
        for _, g in early.groupby("unit"):
            t, x = g.cycle.to_numpy(float), g[s].to_numpy(float)
            if len(x) < 5 or x.std() == 0:
                continue
            r = x - np.polyval(np.polyfit(t, x, 1), t)
            if r[:-1].std() > 0 and r[1:].std() > 0:
                vals.append(np.corrcoef(r[:-1], r[1:])[0, 1])
        if vals:
            out[s] = float(np.median(vals))
    return pd.Series(out)


def hinge_fit(t: np.ndarray, y: np.ndarray, min_tail: int = 10) -> dict:
    """Fit y = a + b * max(0, t - t0): flat, then linear from the onset t0 on.

    t0 is searched on the observed cycles, leaving at least `min_tail` points
    after it. Returns the onset, level, slope and the share of variance explained.
    """
    t, y = np.asarray(t, float), np.asarray(y, float)
    best = None
    # Exhaustive search over candidate onsets: for a fixed t0 the model is linear in
    # (a, b), so each candidate is one least-squares solve.
    for t0 in t[: max(len(t) - min_tail, 1)]:
        X = np.column_stack([np.ones_like(t), np.maximum(0.0, t - t0)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(((X @ coef - y) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, t0, coef)
    sse, t0, (a, b) = best
    sst = float(((y - y.mean()) ** 2).sum())
    return {"onset": float(t0), "level": float(a), "slope": float(b),
            "r2": 1 - sse / sst if sst > 0 else 0.0}


def degradation_onset(df: pd.DataFrame, col: str, min_tail: int = 10) -> pd.DataFrame:
    """Hinge fit per engine; onset expressed in cycles before failure (last cycle)."""
    rows = []
    for unit, g in df.sort_values(INDEX_COLS).groupby("unit"):
        f = hinge_fit(g.cycle.to_numpy(), g[col].to_numpy(), min_tail)
        life = int(g.cycle.max())
        rows.append({"unit": unit, "life": life, "onset_cycle": f["onset"],
                     "onset_before_failure": life - f["onset"], "slope": f["slope"], "r2": f["r2"]})
    return pd.DataFrame(rows)


def life_fraction_observed(test: pd.DataFrame, true_rul: np.ndarray) -> pd.Series:
    """Share of its total life that each test engine has recorded before the cut-off.

    Total life = recorded cycles + true RUL. Indexed by unit 1..N, which assumes
    the C-MAPSS numbering (units 1..N, in the order of the RUL file).
    """
    hist =test.groupby("unit").cycle.max().sort_index().to_numpy(float)
    return pd.Series(hist / (hist + np.asarray(true_rul, float)), index=np.arange(1, len(hist) + 1))


def end_of_life_signature(df: pd.DataFrame, sensors: list[str], first: int = 30,
                          last: int = 10) -> pd.DataFrame:
    """Per engine: mean of the last `last` cycles minus mean of the first `first` cycles."""
    rows = {}
    for unit, g in df.sort_values(INDEX_COLS).groupby("unit"):
        rows[unit] = g[sensors].tail(last).mean() - g[sensors].head(first).mean()
    return pd.DataFrame(rows).T


def fault_modes(fd003_norm: pd.DataFrame, fd001_norm: pd.DataFrame, sensors: list[str],
                seed: int = 0) -> pd.Series:
    """Inferred fault mode of each FD003 training engine (notebook 04, section 7).

    Two k-means clusters of the standardised end-of-life signatures; the cluster that the
    FD001 engines (HPC fault only) fall into is labelled "HPC", the other "fan".
    Both inputs are standardised training engines run to failure.
    """
    from sklearn.cluster import KMeans

    sig3 = end_of_life_signature(fd003_norm, sensors)
    sig1 = end_of_life_signature(fd001_norm, sensors)
    # FD001 is projected with FD003's scaling so both live in the same space.
    mu, sd = sig3.mean(), sig3.std()
    km = KMeans(2, n_init=10, random_state=seed).fit((sig3 - mu) / sd)
    # Majority vote of the FD001 engines names the HPC cluster (k-means labels are arbitrary).
    hpc =np.bincount(km.predict((sig1 - mu) / sd), minlength=2).argmax()
    return pd.Series(np.where(km.labels_ == hpc, "HPC", "fan"), index=sig3.index, name="mode")
