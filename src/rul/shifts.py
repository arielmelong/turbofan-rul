"""Simulated shifts of incoming engine data, and what they do to the served model (RQ5).

docs/PROJECT.md fixes the protocol before any batch was scored. In short:

* Per subset and seed, 5 folds by training engine. The model of Phase 6 and the drift monitor
  are built on 4 folds, the interval is calibrated on the out-of-fold scores of the other folds'
  models, and the held-out fold is scored under each scenario.
* Scenarios: the engines as they are, cut early in life, one sensor shifted or made noisier, or
  the engines of the other fault mode on the same operating conditions.
* Each engine is scored once per scenario. A batch of 5 engines is the sum of its engines'
  numbers: squared errors and covered windows for the model, cycles per PSI bin for the monitor.
  `batch_scores` gives exactly `DriftMonitor.score` of the batch's cycles.

The test set is not used.

Paper appendix B. Driven by ``scripts/drift_harm_study.py``. Pipeline:
``run_seed`` (fit per fold, score every scenario per engine) -> ``fold_batches``
(random batches of 5 engines, alarm vs harm per batch). Scoring per engine once and
summing per batch is what makes 200 batches x dozens of scenarios affordable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from rul.cv import MAX_EVAL_RUL, engine_folds
from rul.drift import EPS, DriftMonitor, build_monitor
from rul.pipeline import SELECTED, FeaturePipeline
from rul.serve import BAND_EDGES, DEFAULT_LEVEL, calibrate, fit_model, level_key
from rul.uncertainty import rul_bins

OFFSETS = (0.5, 1.0, 2.0)       # sensor shift, in within-regime standard deviations
SPREAD = 3.0                    # failing sensor: spread 3 times larger
EARLY_LIFE = (0.35, 1.0)        # share of life kept, uniform; median 0.675 as in the test fleets
OTHER_FLEET = {"FD001": "FD003", "FD003": "FD001", "FD002": "FD004", "FD004": "FD002"}
N_FOLDS = 5
BATCH_ENGINES = 5
N_BATCHES = 200
HARM_TAIL = 0.025               # harmed: RMSE above the 97.5th or coverage below the 2.5th percentile
                                # of the normal batches
NEAR_FAILURE = 30               # cycles; rmse_near is computed on windows with true RUL <= this
# Per-engine sums that add up over a batch (see engine_scores).
SCORE_COLS = ("n", "sse", "covered", "width", "bias", "n_near", "sse_near")


@dataclass(frozen=True)
class Scenario:
    """One simulated change of the incoming data.

    `size` is in within-regime standard deviations for "offset", a factor on the std for "spread".
    """

    kind: str                   # none, early life, offset, spread, other fleet
    sensor: str | None = None
    size: float | None = None

    @property
    def name(self) -> str:
        """Readable label used in the reports, e.g. "offset s_11 +1 std"."""
        if self.kind == "offset":
            return f"offset {self.sensor} +{self.size:g} std"
        if self.kind == "spread":
            return f"spread {self.sensor} x{self.size:g}"
        return self.kind

    @property
    def paired(self) -> bool:
        """Built from the held-out engines, so each batch can be compared with itself under `none`."""
        return self.kind != "other fleet"


def scenarios(sensors: list[str], other_fleet: bool = True) -> list[Scenario]:
    """All scenarios of the protocol: none, early life, each offset size and a spread per sensor, other fleet.

    "none" comes first: it is the reference the other scenarios are paired with.
    """
    out =[Scenario("none"), Scenario("early life")]
    out += [Scenario("offset", s, d) for d in OFFSETS for s in sensors]
    out += [Scenario("spread", s, SPREAD) for s in sensors]
    if other_fleet:
        out.append(Scenario("other fleet"))
    return out


def monitor_frame(pipe: FeaturePipeline, df: pd.DataFrame) -> pd.DataFrame:
    """What the monitor sees: raw sensors on one condition, regime-standardised sensors on six."""
    return df if pipe.regimes.k == 1 else pipe.normalise(df)


def row_std(pipe: FeaturePipeline, df: pd.DataFrame, sensor: str) -> np.ndarray:
    """Standard deviation of the sensor on the training engines, within each row's regime."""
    per_regime = np.array([pipe.regimes.std[r][sensor] for r in range(pipe.regimes.k)])
    return per_regime[pipe.regimes.predict(df)]


def shift(scenario: Scenario, df: pd.DataFrame, pipe: FeaturePipeline,
          seed) -> tuple[pd.DataFrame, pd.Series | None]:
    """Shifted copy of the engines and, for `early life`, the last cycle kept per engine.

    `df` holds raw cycles (the API's input), so shifts are applied in sensor units,
    scaled by the within-regime std of the training engines. `seed` may be a
    sequence such as [seed, fold, scenario] (any numpy seed).
    """
    rng = np.random.default_rng(seed)
    if scenario.kind in ("none", "other fleet"):
        return df, None
    if scenario.kind == "early life":
        # The frame is not truncated here: engine_scores needs the whole engine to
        # know the true RUL, and applies the cut itself.
        life = df.groupby("unit").cycle.max()
        share = rng.uniform(*EARLY_LIFE, len(life))
        cut = np.maximum(np.round(share * life.to_numpy()), pipe.config.window)
        return df, pd.Series(cut, index=life.index)
    s = scenario.sensor
    sd = row_std(pipe, df, s)
    x = df[s].to_numpy(float)
    if scenario.kind == "offset":
        x = x + scenario.size * sd
    elif scenario.kind == "spread":
        # Adding independent noise of variance sd² (size² - 1) multiplies the
        # within-regime std by `size` (variances add), assuming the sensor's std is sd.
        x = x + rng.normal(0, 1, len(x)) * sd * np.sqrt(scenario.size ** 2 - 1)
    else:
        raise ValueError(f"unknown scenario {scenario.kind!r}")
    return df.assign(**{s: x}), None


def engine_scores(pipe: FeaturePipeline, model, monitor: DriftMonitor, interval: dict, level: float,
                  df: pd.DataFrame, cut: pd.Series | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Per engine: error and coverage sums over its windows (true RUL <= 150), and PSI bin counts.

    Windows are built on the whole engine, then cut, so features and true RUL are those of an
    engine observed up to the cut.

    Returns (table, counts): one row per engine (sorted unit order) with the
    SCORE_COLS sums, and the monitor's bin counts per engine (`engine_bin_counts`).
    Sums rather than means, so that any batch of engines is scored by adding rows.
    """
    cap = pipe.config.cap
    units = np.sort(df.unit.unique())
    ws = pipe.train_windows(df)
    keep = ws.rul <= MAX_EVAL_RUL
    if cut is not None:
        keep &= ws.cycle <= cut.loc[ws.unit].to_numpy()
        # The monitor only sees the cycles up to the cut.
        df = df[df.cycle.to_numpy() <= cut.loc[df.unit].to_numpy()]
    # Engine index 0..m-1 of every kept window, for the bincount sums below.
    idx = np.searchsorted(units, ws.unit[keep])
    pred = np.clip(model.predict(ws.X[keep]), 0, cap) if keep.any() else np.zeros(0)
    rul = ws.rul[keep]
    # Errors against the capped truth, as in calibration: the interval covers the capped RUL.
    err = pred - np.minimum(rul, cap)                   # positive: predicts more life than is left
    hw = np.asarray(interval["halfwidth"][level_key(level)])[rul_bins(pred, tuple(interval["edges"]))]
    near = (rul <= NEAR_FAILURE).astype(float)
    inside = (np.abs(err) <= hw).astype(float)
    m = len(units)
    table = pd.DataFrame({
        "unit": units,
        "n": np.bincount(idx, minlength=m),
        "sse": np.bincount(idx, err ** 2, minlength=m),
        "covered": np.bincount(idx, inside, minlength=m),
        "width": np.bincount(idx, 2 * hw, minlength=m),
        "bias": np.bincount(idx, err, minlength=m),
        "n_near": np.bincount(idx, near, minlength=m),
        "sse_near": np.bincount(idx, near * err ** 2, minlength=m),
    })
    return table, engine_bin_counts(monitor, monitor_frame(pipe, df), units)


def engine_bin_counts(monitor: DriftMonitor, df: pd.DataFrame, units: np.ndarray) -> np.ndarray:
    """Cycles per PSI bin, one row per engine; the sensors' bins side by side in feature order."""
    u = np.searchsorted(units, df.unit.to_numpy())
    parts = []
    for f in monitor.features:
        nb = len(monitor.ref_frac[f])
        # Same binning rule as DriftMonitor.bin_counts (side="right").
        b = np.searchsorted(np.asarray(monitor.edges[f]), df[f].to_numpy(float), side="right")
        # 2-D histogram (engine, bin) in one bincount via the flat index engine * nb + bin.
        parts.append(np.bincount(u * nb + b, minlength=len(units) * nb).reshape(len(units), nb))
    return np.concatenate(parts, axis=1)


def batch_scores(monitor: DriftMonitor, counts: np.ndarray, batches: np.ndarray) -> np.ndarray:
    """Drift score of each batch (rows of engine indices), from the engines' bin counts.

    A vectorised copy of `DriftMonitor.score` (same EPS floor, same normalisation):
    the bin counts of a batch are the sums of its engines' counts.
    """
    total = counts[batches].sum(axis=1).astype(float)
    best = np.full(len(batches), -np.inf)
    start = 0
    for f in monitor.features:
        ref = np.clip(np.asarray(monitor.ref_frac[f]), EPS, None)
        c = total[:, start:start + len(ref)]
        start += len(ref)
        frac = np.clip(c / np.maximum(c.sum(axis=1, keepdims=True), 1), EPS, None)
        psi = ((frac - ref) * np.log(frac / ref)).sum(axis=1)
        best = np.maximum(best, psi / monitor.scale.get(f, 1.0))
    return best


def draw_batches(n_units: int, seed, n_batches: int = N_BATCHES, k: int = BATCH_ENGINES) -> np.ndarray:
    """(n_batches, k) engine indices; engines are distinct within a batch, batches may overlap."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.choice(n_units, size=min(k, n_units), replace=False) for _ in range(n_batches)])


def batch_metrics(table: pd.DataFrame, counts: np.ndarray, batches: np.ndarray,
                  monitor: DriftMonitor) -> pd.DataFrame:
    """Per batch: drift score and alarm, and the model's RMSE, coverage, width, bias and near-failure RMSE.

    Ratios of summed numbers, so every window of the batch weighs the same
    (not every engine). A batch without windows near failure gets NaN for rmse_near.
    """
    s = {c: table[c].to_numpy(float)[batches].sum(axis=1) for c in SCORE_COLS}
    score = batch_scores(monitor, counts, batches)
    # Empty denominators (e.g. no window near failure) give NaN rather than a warning.
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.DataFrame({
            "score": score, "alarm": score > monitor.threshold,
            "rmse": np.sqrt(s["sse"] / s["n"]), "coverage": s["covered"] / s["n"],
            "width": s["width"] / s["n"], "bias": s["bias"] / s["n"],
            "rmse_near": np.sqrt(s["sse_near"] / s["n_near"]), "windows": s["n"]})


def run_seed(subset: str, train: pd.DataFrame, other: pd.DataFrame | None, seed: int,
             sensors: list[str] | None = None, log=print) -> tuple[pd.DataFrame, list[np.ndarray], dict]:
    """Score every scenario on every fold of one seed: per-engine table, bin counts, fold details.

    The bin counts come one array per fold, in the rows of that fold: each fold has its own
    monitor, whose sensors may have fewer than 10 distinct bins.
    """
    config = SELECTED[subset]
    level = DEFAULT_LEVEL[subset]
    folds = engine_folds(train.unit.unique(), N_FOLDS, seed)
    fits, oof = [], []
    # Pass 1: fit the served recipe on each set of 4 folds and collect out-of-fold predictions.
    for k, held in enumerate(folds):
        t0 = time.time()
        is_held = train.unit.isin(held)
        pipe, model = fit_model(train[~is_held], config, seed)
        va = pipe.train_windows(train[is_held])
        oof.append(pd.DataFrame({"fold": k, "rul": va.rul,
                                 "pred": np.clip(model.predict(va.X), 0, config.cap)}))
        fits.append((pipe, model))
        log(f"{subset} seed {seed} fold {k}: fit {time.time() - t0:.0f} s")
    oof = pd.concat(oof, ignore_index=True)

    tables, counts, fold_meta, names = [], [], [], None
    # Pass 2: per held-out fold, calibrate the interval on the *other* folds' out-of-fold
    # scores (never on the held-out engines), build the monitor on the fitting engines,
    # then score every scenario on the held-out engines.
    for k, held in enumerate(folds):
        t0 = time.time()
        pipe, model = fits[k]
        rest = oof[oof.fold != k]
        interval = calibrate(rest.pred.to_numpy(), rest.rul.to_numpy(float), config.cap,
                             levels=(level,), edges=BAND_EDGES)
        monitor = build_monitor(monitor_frame(pipe, train[~train.unit.isin(held)]), pipe.sensors, seed)
        evaluation = train[train.unit.isin(held)]
        chosen = scenarios([s for s in pipe.sensors if sensors is None or s in sensors],
                           other_fleet=other is not None)
        names = [sc.name for sc in chosen]
        fold_counts = []
        for i, sc in enumerate(chosen):
            # Seed per (seed, fold, scenario): each scenario's randomness is reproducible on its own.
            df, cut = shift(sc, other if sc.kind == "other fleet" else evaluation, pipe, [seed, k, i])
            table, c = engine_scores(pipe, model, monitor, interval, level, df, cut)
            tables.append(table.assign(fold=k, scenario=i))
            fold_counts.append(c)
        counts.append(np.concatenate(fold_counts).astype(np.int32))
        fold_meta.append({"fold": k, "units": [int(u) for u in held], "monitor": monitor.to_dict(),
                          "interval": interval, "scenarios": [vars(sc) for sc in chosen]})
        log(f"{subset} seed {seed} fold {k}: {len(chosen)} scenarios {time.time() - t0:.0f} s")
    meta = {"subset": subset, "seed": seed, "level": level, "scenario_names": names, "folds": fold_meta}
    return pd.concat(tables, ignore_index=True), counts, meta


def fold_batches(table: pd.DataFrame, counts: np.ndarray, fold: dict, seed: int) -> pd.DataFrame:
    """All batches of one fold, every scenario, with harm and the paired comparison with `none`.

    `table` holds the rows of this fold only, in the order of `counts`.
    """
    monitor = DriftMonitor.from_dict(fold["monitor"])
    k = fold["fold"]
    if (table.fold.to_numpy() != k).any() or len(table) != len(counts):
        raise ValueError("table and counts must be the rows of this fold")
    out = []
    for i, sc in enumerate(Scenario(**d) for d in fold["scenarios"]):
        rows = np.flatnonzero(table.scenario.to_numpy() == i)
        t, c = table.iloc[rows].reset_index(drop=True), counts[rows]
        # Paired scenarios reuse the seed of "none": batch b holds the same engines in
        # every paired scenario, so a change in RMSE is due to the shift, not the draw.
        batches = draw_batches(len(t), [seed, k] if sc.paired else [seed, k, 1])
        out.append(batch_metrics(t, c, batches, monitor).assign(
            fold=k, scenario=sc.name, kind=sc.kind, sensor=sc.sensor, size=sc.size,
            batch=np.arange(len(batches))))
    df = pd.concat(out, ignore_index=True)
    none = df[df.scenario == "none"].set_index("batch")
    # Harm thresholds come from the unshifted batches of the same fold, so up to about
    # 5 % of normal batches count as "harmed" by construction (2.5 % per criterion).
    rmse_q = np.quantile(none.rmse, 1 - HARM_TAIL)
    cov_q = np.quantile(none.coverage, HARM_TAIL)
    df["harm_rmse"] = df.rmse > rmse_q
    df["harm_coverage"] = df.coverage < cov_q
    df["harm"] = df.harm_rmse | df.harm_coverage
    paired = df.kind != "other fleet"
    df["rmse_ratio"] = np.where(paired, df.rmse / none.rmse.reindex(df.batch).to_numpy(), np.nan)
    df["coverage_change"] = np.where(paired, df.coverage - none.coverage.reindex(df.batch).to_numpy(), np.nan)
    return df
