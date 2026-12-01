"""Operating regimes (flight conditions) and per-regime normalisation.

In FD002 and FD004 the three operational settings (altitude, Mach number,
throttle) take six distinct combinations. Each combination shifts every sensor
by far more than wear does, so sensors have to be standardised *within* each
regime before any degradation becomes visible.

Used by ``rul.pipeline.FeaturePipeline`` for all four subsets (paper sections 2
and 3); with k=1 the same code path serves the single-condition subsets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from rul.data import SENSOR_COLS, SETTING_COLS

STD_FLOOR = 1e-6


@dataclass
class OperatingRegimes:
    """K-means on the operational settings, then sensor statistics per regime.

    Fitted on training data only. With k=1 (FD001, FD003) it reduces to the
    global standardisation of `rul.data.Preprocessor`.
    """

    k: int = 6
    seed: int = 0
    centers: list[list[float]] = field(default_factory=list)
    mean: dict[int, dict[str, float]] = field(default_factory=dict)
    std: dict[int, dict[str, float]] = field(default_factory=dict)

    def fit(self, train: pd.DataFrame, sensors: list[str] = SENSOR_COLS) -> OperatingRegimes:
        """Cluster the settings into ``k`` regimes and store per-regime sensor mean and std."""
        km = KMeans(n_clusters=self.k, n_init=10, random_state=self.seed).fit(train[SETTING_COLS])
        # Sort centres so regime ids do not depend on the k-means initialisation.
        # lexsort uses its last key as primary, hence the reversal: sort by setting_1, then 2, then 3.
        order = np.lexsort(km.cluster_centers_.T[::-1])
        self.centers = km.cluster_centers_[order].tolist()
        # Re-label with the sorted centres rather than using km.labels_ (which follow the old order).
        labels = self.predict(train)
        for r in range(self.k):
            part = train.loc[labels == r, sensors]
            self.mean[r] = part.mean().to_dict()
            # Floor the std so constant sensors (or a one-row regime, std NaN) do not divide by zero.
            self.std[r] = part.std().clip(lower=STD_FLOOR).fillna(STD_FLOOR).to_dict()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Regime id of every row (nearest centre, squared Euclidean distance on the raw settings)."""
        c = np.asarray(self.centers)
        # Broadcast to (rows, regimes, settings); no sklearn object is needed, so a
        # pipeline restored from JSON can predict regimes.
        d =((df[SETTING_COLS].to_numpy()[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
        return d.argmin(axis=1)

    def normalise(self, df: pd.DataFrame, sensors: list[str] = SENSOR_COLS) -> pd.DataFrame:
        """Standardise each sensor with the statistics of the row's regime."""
        out = df.copy()
        labels = self.predict(df)
        out["regime"] = labels
        mean = np.array([[self.mean[r][s] for s in sensors] for r in range(self.k)])
        std = np.array([[self.std[r][s] for s in sensors] for r in range(self.k)])
        # float: some sensors (e.g. s_17) are stored as integers
        out[sensors] = (df[sensors].to_numpy(float) - mean[labels]) / std[labels]
        return out


def variance_explained_by_regime(df: pd.DataFrame, labels: np.ndarray, sensors: list[str]) -> pd.Series:
    """Share of each sensor's variance explained by the regime (between-group R²).

    Used in the data analysis (notebook 04) to show that regimes dominate sensor
    variance on FD002/FD004. Constant sensors are skipped. Sorted, largest first.
    """
    out = {}
    for s in sensors:
        x = df[s].to_numpy(float)
        total = x.var()
        if total < 1e-12:
            continue
        # R² = 1 - within-regime variance / total variance.
        group_mean = pd.Series(x).groupby(labels).transform("mean").to_numpy()
        out[s] = 1 - (x - group_mean).var() / total
    return pd.Series(out).sort_values(ascending=False)
