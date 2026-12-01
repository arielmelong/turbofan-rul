"""Feature pipeline for all four subsets, with the options tested in Phase 2.

v1.0 (`rul.data.Preprocessor` + `rul.models.window_features`) handles one
operating condition. This pipeline adds per-regime standardisation for FD002
and FD004 and the candidate features found in the data analysis (notebook 04):

* ``cap``              - RUL cap of the training target
* ``baseline_cycles``  - per-engine baseline: window mean minus the mean of the
                         engine's first N cycles (engines start at different levels)
* ``drop``             - sensors to leave out (s_6 carries almost no information)
* ``weighting``        - weight windows close to failure more (weight 2 at failure, 1 at the cap)
* ``age``              - cycle number at the end of the window
* ``regime_history``   - share of the engine's cycles spent in each regime so far

Paper section 3 (features). ``SELECTED`` holds the per-subset choice that every
later study (RQ1-RQ6) and the API use. The fitted pipeline is serialised with
``to_dict`` so serving rebuilds exactly the training-time features.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from rul.conditions import OperatingRegimes
from rul.data import INDEX_COLS, SENSOR_COLS, SETTING_COLS, make_last_windows, make_train_windows
from rul.models import window_features

STD_MIN = 1e-4


@dataclass(frozen=True)
class FeatureConfig:
    """Feature options of one pipeline (see the module docstring for each field).

    ``cap`` and ``window`` are in cycles; ``baseline_cycles=0`` disables the
    baseline feature. Frozen so a config can be used as a dict key and logged.
    """

    cap: int = 125
    window: int = 30
    baseline_cycles: int = 0
    drop: tuple[str, ...] = ()
    weighting: bool = False
    age: bool = False
    regime_history: bool = False

    def to_dict(self) -> dict:
        """JSON-compatible dict (``drop`` as a list)."""
        d = asdict(self)
        d["drop"] = list(self.drop)
        return d


# Features adopted by the Phase 2 ablation (scripts/cv_study.py, reports/cv/cv_study.json):
# a feature is kept for a subset when its 95 % interval for the change in validation RMSE
# lies entirely below zero. The cap stays at 125 everywhere (100 and 150 are both worse).
SELECTED = {
    "FD001": FeatureConfig(),
    "FD002": FeatureConfig(baseline_cycles=10, age=True),
    "FD003": FeatureConfig(age=True),
    "FD004": FeatureConfig(age=True, weighting=True),
}


def count_regimes(train: pd.DataFrame) -> int:
    """Number of distinct operating conditions (settings rounded to whole units): 1 or 6 in C-MAPSS."""
    return int(len(train[SETTING_COLS].round(0).drop_duplicates()))


@dataclass
class WindowSet:
    """Feature matrix and bookkeeping for a set of windows (one row per window)."""

    X: np.ndarray            # model features
    windows: np.ndarray      # raw windows (n, window, n_sensors), for sequence models
    unit: np.ndarray         # engine id of every window (for grouping by engine)
    cycle: np.ndarray        # cycle at the end of the window
    rul: np.ndarray          # true RUL at the end of the window (uncapped; NaN for test windows)
    target: np.ndarray       # capped training target (NaN for test windows)
    weight: np.ndarray       # sample weight (all ones unless config.weighting)


class FeaturePipeline:
    """Fit on training engines, then build features for training or test windows.

    Typical use: ``pipe = FeaturePipeline(SELECTED["FD002"]).fit(train)``, then
    ``pipe.train_windows(train)`` for fitting and ``pipe.last_windows(test)`` for
    prediction. Everything learnt (regimes, per-regime scaling, kept sensors)
    comes from the engines passed to ``fit``.
    """

    def __init__(self, config: FeatureConfig | None = None, seed: int = 0):
        self.config = config or FeatureConfig()
        self.seed = seed
        self.regimes: OperatingRegimes | None = None
        self.sensors: list[str] = []

    # ------------------------------------------------------------ fitting
    def fit(self, train: pd.DataFrame) -> FeaturePipeline:
        """Find the operating regimes, their sensor statistics and the sensors to keep."""
        self.regimes = OperatingRegimes(k=count_regimes(train), seed=self.seed).fit(train)
        # Rows = regimes, columns = sensors. A sensor is kept only if it varies
        # within *every* regime; constant ones would be divided by the std floor.
        within_std = pd.DataFrame(self.regimes.std).T
        self.sensors = [s for s in SENSOR_COLS
                        if (within_std[s] > STD_MIN).all() and s not in self.config.drop]
        return self

    def to_dict(self) -> dict:
        """Everything `last_windows` needs, as JSON-compatible values (served by the API)."""
        r = self.regimes
        return {"config": self.config.to_dict(), "seed": self.seed, "sensors": self.sensors,
                "regimes": {"k": r.k, "seed": r.seed, "centers": r.centers,
                            "mean": {str(k): v for k, v in r.mean.items()},
                            "std": {str(k): v for k, v in r.std.items()}}}

    @classmethod
    def from_dict(cls, d: dict) -> FeaturePipeline:
        """Rebuild a fitted pipeline from ``to_dict`` output, without refitting k-means."""
        cfg = {**d["config"], "drop": tuple(d["config"]["drop"])}
        pipe = cls(FeatureConfig(**cfg), d["seed"])
        r = d["regimes"]
        # JSON turns the integer regime ids into strings; convert them back.
        pipe.regimes = OperatingRegimes(k=r["k"], seed=r["seed"], centers=r["centers"],
                                        mean={int(k): v for k, v in r["mean"].items()},
                                        std={int(k): v for k, v in r["std"].items()})
        pipe.sensors = list(d["sensors"])
        return pipe

    def normalise(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-regime standardised kept sensors, plus a ``regime`` column, sorted by unit and cycle.

        The reset index (0..n-1, in that order) is what the row-index lookups below rely on.
        """
        return self.regimes.normalise(df, self.sensors).sort_values(INDEX_COLS).reset_index(drop=True)

    # ------------------------------------------------------------ features
    def _engine_info(self, norm: pd.DataFrame) -> pd.DataFrame:
        """Per row: baseline of its engine and running share of cycles per regime."""
        cfg = self.config
        out = norm[INDEX_COLS].copy()
        if cfg.baseline_cycles:
            # The engine's own first cycles only, so a test engine's baseline uses
            # nothing but its own early history (no information from other engines).
            first = norm.groupby("unit").head(cfg.baseline_cycles).groupby("unit")[self.sensors].mean()
            out[[f"base_{s}" for s in self.sensors]] = first.loc[norm.unit].to_numpy()
        if cfg.regime_history and self.regimes.k > 1:
            onehot = np.eye(self.regimes.k)[norm.regime.to_numpy()]
            # Running count per engine up to and including each row (causal: no look-ahead).
            counts = pd.DataFrame(onehot, index=norm.index).groupby(norm.unit).cumsum().to_numpy()
            # Divides by the cycle number, assuming cycles start at 1 with no gaps.
            shares = counts / norm.cycle.to_numpy()[:, None]
            out[[f"regime_share_{r}" for r in range(self.regimes.k)]] = shares
        return out

    def _assemble(self, windows: np.ndarray, end_rows: pd.DataFrame) -> np.ndarray:
        """Feature matrix: summary statistics, then the optional blocks in a fixed order.

        ``end_rows`` holds the per-row engine info at the last cycle of each window,
        aligned with ``windows``. The column order must not change between fit and predict.
        """
        cfg = self.config
        parts = [window_features(windows)]
        if cfg.baseline_cycles:
            base = end_rows[[f"base_{s}" for s in self.sensors]].to_numpy()
            parts.append(windows.mean(axis=1) - base)
        if cfg.age:
            parts.append(end_rows[["cycle"]].to_numpy(float))
        if cfg.regime_history and self.regimes.k > 1:
            parts.append(end_rows[[f"regime_share_{r}" for r in range(self.regimes.k)]].to_numpy())
        return np.concatenate(parts, axis=1).astype(np.float32)

    def train_windows(self, train: pd.DataFrame) -> WindowSet:
        """All windows of the given training engines (run to failure).

        Also used for validation folds: pass held-out training engines, fitted on the others.
        """
        cfg = self.config
        norm = self.normalise(train)
        # Uncapped RUL; the cap is applied to the target only, so `rul` stays the truth for evaluation.
        last = norm.groupby("unit").cycle.transform("max")
        norm["rul"] = (last - norm.cycle).astype(float)
        windows, rul, unit = make_train_windows(norm, self.sensors, cfg.window, target="rul")
        info = self._engine_info(norm)
        end_rows = info.loc[_window_end_index(norm, cfg.window)].reset_index(drop=True)
        target = np.minimum(rul, cfg.cap)
        # Linear weight: 2 at failure (target 0), 1 at and beyond the cap.
        weight = 2 - target / cfg.cap if cfg.weighting else np.ones_like(target)
        return WindowSet(self._assemble(windows, end_rows), windows, unit, end_rows.cycle.to_numpy(),
                         rul.astype(float), target.astype(float), weight.astype(float))

    def last_windows(self, test: pd.DataFrame) -> WindowSet:
        """One window per engine, ending at its last recorded cycle (test protocol).

        ``rul`` and ``target`` are NaN: the true test RUL lives in a separate file.
        """
        norm = self.normalise(test)
        windows, unit = make_last_windows(norm, self.sensors, self.config.window)
        info = self._engine_info(norm)
        end_rows = info.loc[norm.groupby("unit").tail(1).index].reset_index(drop=True)
        nan = np.full(len(unit), np.nan)
        return WindowSet(self._assemble(windows, end_rows), windows, unit, end_rows.cycle.to_numpy(),
                         nan, nan, np.ones(len(unit)))


def _window_end_index(norm: pd.DataFrame, window: int) -> np.ndarray:
    """Row index of the last cycle of every window, in the order of `make_train_windows`.

    Short engines are padded at the front, so their single window ends at the last row.
    """
    idx = []
    for _, g in norm.groupby("unit"):
        n = len(g)
        pad = max(window - n, 0)
        # Same loop bounds as make_train_windows on the padded array; subtracting
        # `pad` maps a padded position back to a real row of the engine.
        for end in range(window, n + pad + 1):
            idx.append(g.index[end - 1 - pad])
    return np.asarray(idx)
