"""Data-drift monitoring for incoming sensor data.

Why not a p-value test (e.g. Kolmogorov-Smirnov)?  Such a test treats every
cycle as an independent draw from the reference distribution. Cycles are not
independent, but not because of the noise: after removing each engine's trend,
the cycle-to-cycle noise is close to white (median lag-1 autocorrelation about
-0.03 on FD001). The dependence comes from the engines themselves. Each engine
has its own baseline level (56 % of the healthy-phase variance on FD001 lies
between engines) and its own degradation path, so a batch of 1,000 cycles from
5 engines carries roughly the information of 5 engines, not of 1,000 samples.
The test then flags "drift" in perfectly normal batches, and with large batches
it also flags differences too small to matter.

This module therefore measures the *size* of a distribution change with the
Population Stability Index (PSI) per sensor, and learns the alarm threshold
from batches that are known to contain no drift (held-out engines of the same
fleet), the same way the anomaly threshold of a detector would be set.

Sensors differ a lot in how much they vary from engine to engine, so each
sensor's PSI is first divided by its own typical value on normal batches
(the 95th percentile). One global threshold on the largest of these
normalised values then keeps the overall false-alarm rate near 1 %, while a
quiet sensor can still raise an alarm on a small change.

Built by ``rul.serve`` (one monitor per subset) and exposed by the API's drift
endpoint (paper section 7). Whether its alarms announce a worse model is RQ5
(appendix B, ``rul.shifts``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

EPS = 1e-4                         # floor for bin shares (and scales), avoids log(0) and division by 0


def _psi(ref_frac: np.ndarray, cur_frac: np.ndarray) -> float:
    """PSI = sum over bins of (cur - ref) * ln(cur / ref); 0 for identical distributions."""
    # An empty bin would give log(0); flooring both shares keeps PSI finite.
    r = np.clip(ref_frac, EPS, None)
    c = np.clip(cur_frac, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


@dataclass
class DriftMonitor:
    """Per-sensor PSI against a reference fleet, with a calibrated threshold."""

    n_bins: int = 10
    features: list[str] = field(default_factory=list)
    edges: dict[str, list[float]] = field(default_factory=dict)
    ref_frac: dict[str, list[float]] = field(default_factory=dict)
    scale: dict[str, float] = field(default_factory=dict)
    threshold: float | None = None
    calibration: dict = field(default_factory=dict)
    # True: built on sensors standardised within each operating regime (FD002/FD004, RQ5);
    # incoming cycles must then go through `FeaturePipeline.normalise` first
    standardised: bool = False

    # ------------------------------------------------------------ fitting
    def fit(self, reference: pd.DataFrame, features: list[str]) -> DriftMonitor:
        """Store quantile bins and bin shares of the reference data."""
        self.features = list(features)
        for f in self.features:
            x = reference[f].to_numpy(dtype=float)
            # Equal-frequency bins: only the n_bins - 1 inner edges are stored, the
            # outer bins are open-ended so out-of-range values still land in a bin.
            # np.unique merges duplicate edges of discrete sensors (fewer bins).
            inner = np.unique(np.quantile(x, np.linspace(0, 1, self.n_bins + 1)[1:-1]))
            self.edges[f] = inner.tolist()
            self.ref_frac[f] = self._fractions(x, inner).tolist()
        return self

    @staticmethod
    def _fractions(x: np.ndarray, inner_edges: np.ndarray) -> np.ndarray:
        """Share of values in each of the len(inner_edges) + 1 bins (all zeros for empty x)."""
        # side="right" puts a value equal to an edge in the upper bin, the same rule as bin_counts.
        idx = np.searchsorted(inner_edges, x, side="right")
        counts = np.bincount(idx, minlength=len(inner_edges) + 1)
        return counts / max(len(x), 1)

    # ------------------------------------------------------------ scoring
    def bin_counts(self, batch: pd.DataFrame) -> dict[str, np.ndarray]:
        """Cycles per reference bin and sensor. Counts of several batches add up to their union."""
        x = batch[self.features].to_numpy(dtype=float)
        return {f: np.bincount(np.searchsorted(np.asarray(self.edges[f]), x[:, i], side="right"),
                               minlength=len(self.ref_frac[f]))
                for i, f in enumerate(self.features)}

    def psi_from_counts(self, counts: dict[str, np.ndarray]) -> dict[str, float]:
        """PSI per sensor from `bin_counts` output (lets callers pool several batches cheaply)."""
        return {f: _psi(np.asarray(self.ref_frac[f]), counts[f] / max(counts[f].sum(), 1))
                for f in self.features}

    def sensor_psi(self, batch: pd.DataFrame) -> dict[str, float]:
        """Raw (unnormalised) PSI of every monitored sensor for one batch of cycles."""
        return self.psi_from_counts(self.bin_counts(batch))

    def normalised(self, psi: dict[str, float]) -> dict[str, float]:
        """PSI divided by each sensor's typical PSI on normal batches (1.0 if uncalibrated)."""
        return {f: v / self.scale.get(f, 1.0) for f, v in psi.items()}

    def score(self, batch: pd.DataFrame) -> float:
        """Batch drift score = largest normalised PSI over all sensors."""
        return max(self.normalised(self.sensor_psi(batch)).values())

    def check(self, batch: pd.DataFrame) -> dict:
        """Drift verdict for one batch of cycles, as returned by the API.

        `drifted_sensors` are those whose normalised PSI exceeds the threshold,
        largest first; `psi` reports the raw values. `reliable` is False when the
        batch is smaller than 95 % of the calibration batches, since PSI on few
        cycles is noisy and the threshold was not calibrated for it.
        """
        if self.threshold is None:
            raise RuntimeError("DriftMonitor must be calibrated before check()")
        psi = self.sensor_psi(batch)
        norm = self.normalised(psi)
        drifted = sorted((f for f, v in norm.items() if v > self.threshold), key=lambda f: -norm[f])
        min_cycles = self.calibration.get("min_cycles", 0)
        return {
            "drift_detected": bool(drifted),
            "score": round(max(norm.values()), 4),
            "threshold": round(self.threshold, 4),
            "drifted_sensors": drifted,
            "psi": {f: round(v, 4) for f, v in psi.items()},
            "cycles": int(len(batch)),
            "reliable": bool(len(batch) >= min_cycles),
        }

    # ------------------------------------------------------------ calibration
    def calibrate(self, batches: list[pd.DataFrame], quantile: float = 0.99,
                  margin: float = 1.1) -> DriftMonitor:
        """Set the threshold from batches known to contain no drift.

        Step 1: per sensor, scale = 95th percentile of its PSI on these batches.
        Step 2: threshold = margin * quantile of the batch scores (largest
        normalised PSI). With quantile 0.99, about 1 % of normal batches would
        raise an alarm before the margin is applied.
        """
        psis = [self.sensor_psi(b) for b in batches]
        # The EPS floor stops a sensor that never moves on normal batches from getting a
        # near-zero scale, which would turn any tiny change into a huge normalised PSI.
        self.scale = {f: max(float(np.percentile([p[f] for p in psis], 95)), EPS) for f in self.features}
        scores = np.array([max(self.normalised(p).values()) for p in psis])
        sizes = np.array([len(b) for b in batches])
        self.threshold = float(np.quantile(scores, quantile) * margin)
        self.calibration = {
            "n_batches": int(len(batches)), "quantile": quantile, "margin": margin,
            "score_median": float(np.median(scores)), "score_max": float(scores.max()),
            # Smaller batches than this were rarely seen in calibration: check() flags them unreliable.
            "min_cycles": int(np.percentile(sizes, 5)),
        }
        return self

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        """JSON-compatible state (bins, reference shares, scales, threshold)."""
        return {"n_bins": self.n_bins, "features": self.features, "edges": self.edges,
                "ref_frac": self.ref_frac, "scale": self.scale, "threshold": self.threshold,
                "calibration": self.calibration, "standardised": self.standardised}

    @classmethod
    def from_dict(cls, d: dict) -> DriftMonitor:
        """Inverse of `to_dict`. The defaults let older files without `scale` / `standardised` load."""
        return cls(n_bins=d["n_bins"], features=list(d["features"]), edges=d["edges"],
                   ref_frac=d["ref_frac"], scale=d.get("scale", {}), threshold=d["threshold"],
                   calibration=d["calibration"], standardised=d.get("standardised", False))

    def save(self, path: str | Path) -> None:
        """Write the monitor as JSON (LF line endings, same bytes on every OS)."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), newline="\n")

    @classmethod
    def load(cls, path: str | Path) -> DriftMonitor:
        """Read a monitor written by `save`."""
        return cls.from_dict(json.loads(Path(path).read_text()))


def engine_batches(df: pd.DataFrame, units, engines_per_batch: int, n_batches: int,
                   seed: int = 0) -> list[pd.DataFrame]:
    """Random batches, each made of all cycles of `engines_per_batch` engines.

    Batches are built from whole engines, not random cycles, because the
    engine-to-engine variety is what a normal batch must be calibrated against.
    Engines are drawn without replacement within a batch but can recur across batches.
    """
    rng = np.random.default_rng(seed)
    units = np.asarray(sorted(set(units)))
    by_unit = {u: g for u, g in df[df.unit.isin(units)].groupby("unit")}
    out = []
    for _ in range(n_batches):
        pick = rng.choice(units, size=min(engines_per_batch, len(units)), replace=False)
        out.append(pd.concat([by_unit[u] for u in pick], ignore_index=True))
    return out


def build_monitor(train: pd.DataFrame, features: list[str], seed: int = 0,
                  reference_share: float = 0.55) -> DriftMonitor:
    """Monitor for one fleet of raw training engines, as served by the API.

    A random 55 % of the engines form the reference fleet; the other 45 % calibrate
    the threshold on batches of 5 engines. scripts/drift_study.py shows that fewer
    calibration engines (15 to 20) under-estimate normal engine-to-engine variety
    and raise false alarms.
    """
    perm = np.random.default_rng(seed).permutation(train.unit.unique())
    n_ref = int(round(reference_share * len(perm)))
    # Reference and calibration engines are disjoint: calibrating on the reference
    # engines themselves would make normal batches look too similar and the threshold too low.
    monitor = DriftMonitor().fit(train[train.unit.isin(perm[:n_ref])], features)
    monitor.calibrate(engine_batches(train, perm[n_ref:], engines_per_batch=5,
                                     n_batches=300, seed=seed))
    return monitor
