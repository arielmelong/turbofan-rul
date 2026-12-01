"""N-CMAPSS (Arias Chao et al., 2021) in the layout of C-MAPSS, for RQ6.

C-MAPSS records one snapshot per flight cycle at one of six operating regimes.
N-CMAPSS records whole flights at 1 Hz (0.1 Hz in `data/ncmapss`, see
`scripts/download_ncmapss.py`), under flight conditions that change all the time.
To reuse the pipeline, models, intervals and policies of Phases 2 to 5, each
flight becomes one row:

1. A *condition model* predicts each of the 14 sensors from the 4 flight
   conditions (altitude, Mach, throttle angle TRA, fan inlet temperature T2): a
   ridge regression on polynomial terms of the conditions, fitted on the healthy
   flights (``hs == 1``) of the fitting engines only.
2. The row of a flight holds the mean residual (sensor minus condition model)
   over the flight. It plays the role of the regime-standardised C-MAPSS sensor.

The model is linear in its polynomial terms, so step 2 only needs the mean
terms and mean sensors of each flight, and step 1 only needs sums of products
per engine. `flight_stats` computes both in one pass over the files; refitting
the condition model inside every cross-validation fold then costs nothing.

In the C-MAPSS layout the 14 residuals are ``s_1`` to ``s_14``, ``s_15`` to
``s_21`` are constant zero (dropped by the pipeline like the constant C-MAPSS
sensors) and the settings are zero (one regime). Engines get a global id,
``100 * data set number + unit``, with DS08a/c/d numbered 8, 9, 10.

Paper appendix C. Driven by ``scripts/ncmapss_study.py``. Time is counted in
flights, not cycles: one N-CMAPSS "cycle" is one flight.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from rul.data import SENSOR_COLS, SETTING_COLS

CONDITIONS = ["alt", "Mach", "TRA", "T2"]
SENSORS = ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]
# Fixed scaling of the conditions before the polynomial terms (rounded mean and std over
# the development samples of the 9 data sets; it carries no information on health or RUL)
CENTER = {"alt": 17_000.0, "Mach": 0.55, "TRA": 62.0, "T2": 487.0}
SCALE = {"alt": 8_000.0, "Mach": 0.12, "TRA": 18.0, "T2": 20.0}
MAX_DEGREE = 4
DATASET_IDS = {"DS01": 1, "DS02": 2, "DS03": 3, "DS04": 4, "DS05": 5, "DS06": 6, "DS07": 7,
               "DS08a": 8, "DS08c": 9, "DS08d": 10}


def dataset_key(path: Path) -> str:
    """'N-CMAPSS_DS08a-009.parquet' -> 'DS08a'."""
    return path.stem.split("_", 1)[1].split("-")[0]


def poly_terms(w: np.ndarray, degree: int = MAX_DEGREE) -> np.ndarray:
    """1, then all monomials of the scaled conditions, ordered by degree.

    `w` is (n, 4) in the order of CONDITIONS. Because terms are ordered by degree,
    the terms of a lower degree are a prefix of these columns (see ConditionModel._cols).
    """
    # Centred and scaled first, so high powers stay well conditioned.
    z =(w - np.array([CENTER[c] for c in CONDITIONS])) / np.array([SCALE[c] for c in CONDITIONS])
    cols = [np.ones(len(z))]
    for d in range(1, degree + 1):
        for combo in combinations_with_replacement(range(z.shape[1]), d):
            cols.append(np.prod(z[:, list(combo)], axis=1))
    return np.column_stack(cols)


def n_terms(degree: int) -> int:
    """Number of polynomial terms up to `degree`, constant included (C(4 + degree, degree))."""
    return len(list(_monomials(degree)))


def _monomials(degree: int):
    """Exponent tuples in the same order as the columns of `poly_terms` (() is the constant)."""
    yield ()
    for d in range(1, degree + 1):
        yield from combinations_with_replacement(range(len(CONDITIONS)), d)


def _column(s: pd.Series) -> np.ndarray:
    """Numeric columns as they are, text as fixed-width unicode (np.load refuses object arrays)."""
    return s.to_numpy() if is_numeric_dtype(s) else s.to_numpy(dtype=str)


@dataclass
class FlightStats:
    """Sufficient statistics: per flight (means) and per engine (sums over healthy flights)."""

    flights: pd.DataFrame        # dataset, split, unit (global id), cycle, Fc, hs, n, rul
    mean_terms: np.ndarray       # (F, P) mean polynomial terms of each flight
    mean_x: np.ndarray           # (F, S) mean sensors of each flight
    engines: np.ndarray          # (E,) global ids, the order of the arrays below
    gram: np.ndarray             # (E, P, P) sum of terms x terms over healthy samples
    cross: np.ndarray            # (E, P, S) sum of terms x sensors over healthy samples
    sq: np.ndarray               # (E, S) sum of squared sensors over healthy samples
    count: np.ndarray            # (E,) healthy samples

    def save(self, path: Path) -> None:
        """Write everything to one compressed .npz; flight columns are stored as arrays prefixed "f_"."""
        np.savez_compressed(path, mean_terms=self.mean_terms, mean_x=self.mean_x, engines=self.engines,
                            gram=self.gram, cross=self.cross, sq=self.sq, count=self.count,
                            **{f"f_{c}": _column(self.flights[c]) for c in self.flights})

    @classmethod
    def load(cls, path: Path) -> FlightStats:
        """Read a file written by `save`."""
        # allow_pickle=False: the cache file can then never execute code when loaded.
        z = np.load(path, allow_pickle=False)
        flights = pd.DataFrame({k[2:]: z[k] for k in z.files if k.startswith("f_")})
        return cls(flights, z["mean_terms"], z["mean_x"], z["engines"], z["gram"], z["cross"],
                   z["sq"], z["count"])


def flight_stats(paths: list[Path], degree: int = MAX_DEGREE, batch_rows: int = 200_000) -> FlightStats:
    """One pass over the reduced files, in batches of rows (little memory).

    `paths` are the per-data-set parquet files written by scripts/download_ncmapss.py
    (one row per sample, with split, unit, cycle, Fc, hs, RUL, conditions and sensors).
    Flights are returned sorted by global unit id, then cycle (flight number).
    """
    # Imported lazily: pyarrow is only needed to rebuild the statistics from the raw files.
    import pyarrow.parquet as pq

    P, S = n_terms(degree), len(SENSORS)
    rows, terms, xs = [], [], []
    eng: dict[int, list] = {}
    for path in sorted(paths):
        ds = dataset_key(path)
        base = 100 * DATASET_IDS[ds]
        cols = ["split", "unit", "cycle", "Fc", "hs", "RUL", *CONDITIONS, *SENSORS]
        acc: dict[tuple, list] = {}       # flight -> [n, sum terms, sum x, all healthy, Fc, rul, split]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=cols):
            b = batch.to_pandas()
            unit = base + b.unit.to_numpy(int)
            cycle = b.cycle.to_numpy(int)
            phi = poly_terms(b[CONDITIONS].to_numpy(float), degree)
            x = b[SENSORS].to_numpy(float)
            hs = b.hs.to_numpy(int)
            # One integer key per flight (assumes fewer than 10,000 flights per engine);
            # `cut` marks where consecutive samples switch flight inside this batch.
            key = unit * 10_000 + cycle
            cut = np.flatnonzero(np.r_[True, key[1:] != key[:-1], True])
            for lo, hi in zip(cut[:-1], cut[1:], strict=True):
                f = (int(unit[lo]), int(cycle[lo]))
                ph, xx = phi[lo:hi], x[lo:hi]
                # A flight split across two row batches accumulates into the same entry.
                a = acc.setdefault(f, [0, np.zeros(P), np.zeros(S), True, int(b.Fc.iat[lo]),
                                       float(b.RUL.iat[lo]), str(b.split.iat[lo])])
                a[0] += hi - lo
                a[1] += ph.sum(0)
                a[2] += xx.sum(0)
                a[3] &= bool((hs[lo:hi] == 1).all())
                # Only healthy samples (hs == 1) feed the condition model's normal equations.
                h = hs[lo:hi] == 1
                if h.any():
                    e = eng.setdefault(f[0], [np.zeros((P, P)), np.zeros((P, S)), np.zeros(S), 0])
                    e[0] += ph[h].T @ ph[h]
                    e[1] += ph[h].T @ xx[h]
                    e[2] += (xx[h] ** 2).sum(0)
                    e[3] += int(h.sum())
        for (u, c), (n, st, sx, healthy, fc, rul, split) in acc.items():
            rows.append({"dataset": ds, "split": split, "unit": u, "cycle": c, "Fc": fc,
                         "hs": int(healthy), "n": n, "rul": rul})
            terms.append(st / n)
            xs.append(sx / n)
    flights = pd.DataFrame(rows)
    order = flights.sort_values(["unit", "cycle"]).index.to_numpy()
    engines = np.array(sorted(eng))
    per_engine = [np.array([eng[u][i] for u in engines]) for i in range(4)]     # gram, cross, sq, count
    return FlightStats(flights.loc[order].reset_index(drop=True), np.array(terms)[order],
                       np.array(xs)[order], engines, *per_engine)


@dataclass
class ConditionModel:
    """Ridge regression of every sensor on the polynomial terms of the flight conditions."""

    degree: int = 3
    ridge: float = 1e-6          # relative to the mean diagonal of the Gram matrix
    coef: np.ndarray | None = None

    def _cols(self) -> np.ndarray:
        """Columns of the MAX_DEGREE statistics that belong to this model's degree (a prefix)."""
        return np.arange(n_terms(self.degree))

    def fit(self, stats: FlightStats, units) -> ConditionModel:
        """Fit on the healthy samples of `units` (global ids) only, from the per-engine sums.

        Pass the fitting engines of a fold, never the held-out ones, so the
        residuals of held-out engines carry no information about themselves.
        """
        sel = np.isin(stats.engines, np.asarray(units))
        c = self._cols()
        # Normal equations: (G + lam I) coef = C, with G = sum phi phi^T and C = sum phi x^T.
        G = stats.gram[sel].sum(0)[np.ix_(c, c)]
        C = stats.cross[sel].sum(0)[c]
        # Ridge scaled to the Gram matrix, so `ridge` is unit-free. The constant term is
        # penalised too; at 1e-6 the effect is negligible.
        lam = self.ridge * np.trace(G) / len(c)
        self.coef = np.linalg.solve(G + lam * np.eye(len(c)), C)
        return self

    def heldout_r2(self, stats: FlightStats, units) -> np.ndarray:
        """R^2 per sensor on the healthy samples of other engines, from the sums alone."""
        sel = np.isin(stats.engines, np.asarray(units))
        c, b = self._cols(), self.coef
        G = stats.gram[sel].sum(0)[np.ix_(c, c)]
        C = stats.cross[sel].sum(0)[c]
        n = stats.count[sel].sum()
        sx = stats.cross[sel].sum(0)[0]                       # the first term is the constant 1
        # Expanded sum of (x - phi b)^2 = sum x^2 - 2 b.C + b^T G b, per sensor.
        sse =stats.sq[sel].sum(0) - 2 * np.einsum("ps,ps->s", b, C) + np.einsum("ps,pq,qs->s", b, G, b)
        sst = stats.sq[sel].sum(0) - sx ** 2 / n
        return 1 - sse / sst

    def residuals(self, stats: FlightStats) -> np.ndarray:
        """Mean residual of every flight, (F, S)."""
        # The model is linear in the terms, so mean(x - phi b) = mean(x) - mean(phi) b.
        return stats.mean_x - stats.mean_terms[:, self._cols()] @ self.coef


def cmapss_frame(stats: FlightStats, residuals: np.ndarray, mask: np.ndarray | None = None) -> pd.DataFrame:
    """Flights in the C-MAPSS column layout (unit, cycle, settings, s_1..s_21).

    The result goes straight into `rul.pipeline.FeaturePipeline`: settings are all
    zero (one regime) and s_15..s_21 are zero, so the pipeline drops them.
    """
    f = stats.flights if mask is None else stats.flights[mask]
    r = residuals if mask is None else residuals[mask]
    out = pd.DataFrame({"unit": f.unit.to_numpy(), "cycle": f.cycle.to_numpy()})
    for c in SETTING_COLS:
        out[c] = 0.0
    for i, c in enumerate(SENSOR_COLS):
        out[c] = r[:, i] if i < len(SENSORS) else 0.0
    return out


def life_check(stats: FlightStats) -> pd.DataFrame:
    """Per engine: last cycle and RUL at the last flight (N-CMAPSS counts RUL in flights)."""
    g = stats.flights.groupby("unit")
    return pd.DataFrame({"dataset": g.dataset.first(), "split": g.split.first(), "first": g.cycle.min(),
                         "last": g.cycle.max(), "rul_first": g.rul.first(), "rul_last": g.rul.last(),
                         "n_flights": g.size(), "Fc": g.Fc.first()})
