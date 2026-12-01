"""Loading, labelling and windowing of the NASA C-MAPSS turbofan data."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

INDEX_COLS = ["unit", "cycle"]
SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"s_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

# Remaining useful life is capped: early in life an engine is "healthy" and the
# exact number of remaining cycles cannot be read from the sensors.
DEFAULT_RUL_CAP = 125


def read_split(path: str | Path) -> pd.DataFrame:
    """Read one whitespace-separated C-MAPSS file (train_* or test_*)."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(ALL_COLS)]
    df.columns = ALL_COLS
    return df


def read_rul(path: str | Path) -> np.ndarray:
    """Read the true RUL of every test engine at its last recorded cycle."""
    return pd.read_csv(path, sep=r"\s+", header=None).iloc[:, 0].to_numpy(dtype=float)


def add_train_rul(df: pd.DataFrame, cap: int | None = DEFAULT_RUL_CAP) -> pd.DataFrame:
    """Label each training row with its remaining useful life (piecewise linear)."""
    out = df.copy()
    last = out.groupby("unit")["cycle"].transform("max")
    out["rul"] = (last - out["cycle"]).astype(float)
    if cap is not None:
        out["rul"] = out["rul"].clip(upper=cap)
    return out


@dataclass
class Preprocessor:
    """Drops uninformative sensors and standardises the rest.

    Fitted on training data only, so nothing about the test engines leaks
    into the scaling.
    """

    std_threshold: float = 1e-4
    features: list[str] = field(default_factory=list)
    mean: dict[str, float] = field(default_factory=dict)
    std: dict[str, float] = field(default_factory=dict)

    def fit(self, train: pd.DataFrame) -> Preprocessor:
        candidates = SENSOR_COLS
        stds = train[candidates].std()
        self.features = [c for c in candidates if stds[c] > self.std_threshold]
        self.mean = train[self.features].mean().to_dict()
        self.std = train[self.features].std().to_dict()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.features:
            raise RuntimeError("Preprocessor must be fitted before transform")
        out = df.copy()
        for c in self.features:
            out[c] = (out[c] - self.mean[c]) / self.std[c]
        return out

    def to_dict(self) -> dict:
        return {"features": self.features, "mean": self.mean, "std": self.std,
                "std_threshold": self.std_threshold}

    @classmethod
    def from_dict(cls, d: dict) -> Preprocessor:
        return cls(std_threshold=d["std_threshold"], features=list(d["features"]),
                   mean=dict(d["mean"]), std=dict(d["std"]))


def _pad_front(arr: np.ndarray, window: int) -> np.ndarray:
    """Repeat the first row so short histories still fill a full window."""
    if len(arr) >= window:
        return arr
    pad = np.repeat(arr[:1], window - len(arr), axis=0)
    return np.vstack([pad, arr])


def make_train_windows(df: pd.DataFrame, features: list[str], window: int,
                       target: str = "rul") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slide a window over every training engine.

    Returns X with shape (n, window, n_features), the RUL at the window's last
    cycle, and the unit id of every window (for grouped validation splits).
    """
    xs, ys, units = [], [], []
    for unit, g in df.sort_values(INDEX_COLS).groupby("unit"):
        values = _pad_front(g[features].to_numpy(dtype=np.float32), window)
        targets = g[target].to_numpy(dtype=np.float32)
        targets = np.concatenate([np.full(len(values) - len(targets), targets[0]), targets])
        for end in range(window, len(values) + 1):
            xs.append(values[end - window:end])
            ys.append(targets[end - 1])
            units.append(unit)
    return np.stack(xs), np.asarray(ys, dtype=np.float32), np.asarray(units)


def make_last_windows(df: pd.DataFrame, features: list[str], window: int) -> tuple[np.ndarray, np.ndarray]:
    """One window per engine, ending at its last recorded cycle (test protocol)."""
    xs, units = [], []
    for unit, g in df.sort_values(INDEX_COLS).groupby("unit"):
        values = _pad_front(g[features].to_numpy(dtype=np.float32), window)
        xs.append(values[-window:])
        units.append(unit)
    return np.stack(xs), np.asarray(units)


def load_subset(data_dir: str | Path, subset: str = "FD001"):
    """Convenience loader: train frame, test frame and true test RUL."""
    data_dir = Path(data_dir)
    train = read_split(data_dir / f"train_{subset}.txt")
    test = read_split(data_dir / f"test_{subset}.txt")
    rul = read_rul(data_dir / f"RUL_{subset}.txt")
    return train, test, rul
