"""RQ6: do the conclusions of RQ1 to RQ3 hold on N-CMAPSS?

Protocol (docs/PROJECT.md, "RQ6 protocol"). Every flight becomes one row in the
C-MAPSS layout (`rul.ncmapss`), so the Phase 2 pipeline, the Phase 3 models,
the CP-bins interval and the Phase 5 policies run unchanged. Time constants
(window, baseline, interval bands, lead time, near-failure horizon) are the
C-MAPSS ones scaled by the ratio of median lifetimes. All data sets are pooled
into one fleet. Per seed (0 to 4):

* **benchmark (RQ1)**: the development engines are split 80 / 20 (early stopping
  on the 20 %), the condition model and the pipeline are fitted on the 80 %, and
  each of the six Phase 3 models predicts every window of every test engine;
* **interval and policies (RQ2, RQ3)**: gradient boosting with features is fitted
  in 5 folds over the development engines (out-of-fold predictions: calibration
  and tuning), then on all of them, and predicts every test window. The test
  engines run to failure, so the policies are costed on them, with thresholds
  tuned on the development engines only.

Usage:
    python scripts/ncmapss_study.py                 # runs (resumable), then the report
    python scripts/ncmapss_study.py --report        # report from saved runs
    python scripts/ncmapss_study.py --seeds 0 --models GB GB+features   # smoke run
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rul.benchmark import MODELS, Split
from rul.cv import engine_folds
from rul.metrics import cluster_bootstrap_rmse, late_share, nasa_score, rmse
from rul.models import make_baseline
from rul.ncmapss import ConditionModel, FlightStats, cmapss_frame, flight_stats, life_check
from rul.pipeline import FeatureConfig, FeaturePipeline
from rul.policy import (
    age_outcomes,
    cp_bins_halfwidth,
    first_crossing,
    normalised_cost,
    oracle_outcomes,
    outcomes,
    weibull_optimal_age,
)
from rul.stats import average_ranks, cliques, friedman, pairwise_wilcoxon, plot_critical_difference

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- protocol constants (fixed before running)
DEGREE = 3                     # condition model: degree 4 adds nothing on held-out healthy engines
CMAPSS_MEDIAN_LIFE = 207       # median training lifetime over FD001-FD004
NCMAPSS_MEDIAN_LIFE = 74.5     # median development lifetime in flights, 60 engines of 9 data sets
SCALE = NCMAPSS_MEDIAN_LIFE / CMAPSS_MEDIAN_LIFE


def scaled(cycles: float) -> int:
    """A C-MAPSS time constant, in N-CMAPSS flights (rounded, at least 1).

    N-CMAPSS lives are about 2.8 times shorter in flights than C-MAPSS lives in cycles,
    so e.g. the 30-cycle window becomes 11 flights and the 10-cycle lead time 4 flights.
    """
    return max(1, int(round(cycles * SCALE)))


WINDOW = scaled(30)
BASELINE = scaled(10)
EDGES = (scaled(50), scaled(100))
LEAD = scaled(10)
NEAR = scaled(30)              # near-failure horizon (late share, coverage near failure)
CAP = 1000                     # no cap: N-CMAPSS RUL is linear (Arias Chao et al., 2021)
MARGINS = np.arange(0, scaled(80) + 1)
DEFAULT = FeatureConfig(cap=CAP, window=WINDOW)
FEATURES = FeatureConfig(cap=CAP, window=WINDOW, baseline_cycles=BASELINE, age=True)  # FD002's selection
RANKED = ["GB+features", "GB", "CNN", "InceptionTime", "MiniRocket", "DrCIF"]
REFERENCE = "GB+features"
N_FOLDS = 5
VAL_SHARE = 0.2
ALPHAS = np.array([0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01, 0.005])  # as Phase 5
UNTUNED_ALPHA = 0.1
RATIOS = [5, 10, 20, 50, 100]
POLICIES = ["oracle", "age", "point", "point-tuned", "interval", "interval-tuned"]
COMPARISONS = [("interval-tuned", "point-tuned"), ("interval", "point"),
               ("interval-tuned", "age"), ("point-tuned", "age")]
# hypotheses (docs/PROJECT.md, "RQ6 protocol"); see `hypotheses` for how each is decided
MIN_COVERAGE = 0.87
MAX_WIDTH_SHARE = 0.5
MIN_UNTUNED_FAILURES = 0.25
TUNED_TIE = 0.25


# ---------------------------------------------------------------- data
def load_stats(data_dir: Path) -> FlightStats:
    """Per-flight statistics of all data sets, computed once from the Parquet files and cached."""
    # The cache is not invalidated automatically: delete flights.npz after re-downloading.
    cache = data_dir / "flights.npz"
    if cache.exists():
        return FlightStats.load(cache)
    paths = sorted(data_dir.glob("N-CMAPSS_*.parquet"))
    if not paths:
        raise SystemExit(f"no N-CMAPSS files in {data_dir}: run `python scripts/download_ncmapss.py`")
    stats = flight_stats(paths)
    stats.save(cache)
    return stats


def units_of(stats: FlightStats, split: str) -> np.ndarray:
    """Sorted global engine ids of the "dev" or "test" split."""
    return np.sort(stats.flights.loc[stats.flights.split == split, "unit"].unique())


def frame(stats: FlightStats, fit_units) -> pd.DataFrame:
    """All flights in the C-MAPSS layout, the condition model fitted on `fit_units` only."""
    model = ConditionModel(DEGREE).fit(stats, fit_units)
    return cmapss_frame(stats, model.residuals(stats))


def windows_table(ws, pred, **cols) -> pd.DataFrame:
    """One row per window (unit, cycle, true RUL, prediction clipped to [0, CAP]) plus constant `cols`."""
    return pd.DataFrame({**cols, "unit": ws.unit, "cycle": ws.cycle, "rul": ws.rul,
                         "pred": np.round(np.clip(pred, 0, CAP), 3)})


# ---------------------------------------------------------------- runs
def benchmark_seed(stats: FlightStats, seed: int, models: list[str], log=print) -> tuple[pd.DataFrame, dict]:
    """RQ1 on N-CMAPSS for one seed: every model's prediction for every test window, and fit times.

    Builds a `rul.benchmark.Split` by hand so the Phase 3 model functions run unchanged.
    """
    dev, test = units_of(stats, "dev"), units_of(stats, "test")
    perm = np.random.default_rng(seed).permutation(dev)
    val = perm[: int(round(VAL_SHARE * len(dev)))]
    fit = np.setdiff1d(dev, val)
    # Condition model fitted on the fitting engines only (validation and test residuals are out of sample).
    df = frame(stats, fit)
    parts = {name: df[df.unit.isin(u)] for name, u in (("fit", fit), ("val", val), ("test", test))}
    split = Split({}, {}, {}, FEATURES)
    for name, cfg in (("default", DEFAULT), ("selected", FEATURES)):
        pipe = FeaturePipeline(cfg, seed).fit(parts["fit"])
        split.train[name] = pipe.train_windows(parts["fit"])          # every window: the data are small
        split.val[name] = pipe.train_windows(parts["val"])
        split.test[name] = pipe.train_windows(parts["test"])         # test engines run to failure
    out, seconds = [], {}
    for name in models:
        t0 = time.time()
        predict = MODELS[name](split, seed)
        seconds[name] = time.time() - t0
        # Both feature sets hold the same windows in the same order, so the "default"
        # bookkeeping (unit, cycle, rul) matches every model's predictions.
        out.append(windows_table(split.test["default"], predict("test"), model=name, seed=seed))
        log(f"  seed {seed} {name}: test RMSE {rmse(out[-1].rul, out[-1].pred):.2f} ({seconds[name]:.0f} s)")
    return pd.concat(out, ignore_index=True), seconds


def gb_features(train: pd.DataFrame, seed: int):
    """Pipeline and gradient boosting with the FEATURES config, on every window of `train`."""
    pipe = FeaturePipeline(FEATURES, seed).fit(train)
    tr = pipe.train_windows(train)
    return pipe, make_baseline(seed).fit(tr.X, tr.target)


def decision_seed(stats: FlightStats, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-fold predictions on the development engines, and test predictions of the full model."""
    dev, test = units_of(stats, "dev"), units_of(stats, "test")
    oof = []
    for k, held in enumerate(engine_folds(dev, N_FOLDS, seed)):
        fit = np.setdiff1d(dev, held)
        # Refit the condition model per fold: held-out engines must not shape their own residuals.
        df = frame(stats, fit)
        pipe, model = gb_features(df[df.unit.isin(fit)], seed)
        va = pipe.train_windows(df[df.unit.isin(held)])
        oof.append(windows_table(va, model.predict(va.X), seed=seed, fold=k))
    df = frame(stats, dev)
    pipe, model = gb_features(df[df.unit.isin(dev)], seed)
    te = pipe.train_windows(df[df.unit.isin(test)])
    return pd.concat(oof, ignore_index=True), windows_table(te, model.predict(te.X), seed=seed)


def run_all(a) -> None:
    """Compute and save the benchmark and the decision predictions of every seed not saved yet."""
    stats = load_stats(a.data_dir)
    runs = a.out_dir / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        path = runs / f"benchmark_seed{seed}.csv.gz"
        if not path.exists():
            t0 = time.time()
            table, seconds = benchmark_seed(stats, seed, a.models)
            table.to_csv(path, index=False, lineterminator="\n")
            (runs / f"benchmark_seed{seed}.json").write_text(json.dumps({"fit_seconds": seconds}),
                                                             newline="\n")
            print(f"seed {seed}: benchmark done ({time.time() - t0:.0f} s)", flush=True)
        path = runs / f"oof_seed{seed}.csv.gz"
        if not path.exists():
            oof, test = decision_seed(stats, seed)
            test.to_csv(runs / f"test_seed{seed}.csv.gz", index=False, lineterminator="\n")
            oof.to_csv(path, index=False, lineterminator="\n")
            print(f"seed {seed}: out-of-fold and test predictions done", flush=True)


# ---------------------------------------------------------------- intervals and policies
def halfwidth(pred: np.ndarray, cal: pd.DataFrame) -> np.ndarray:
    """CP-bins half-width for every level in ALPHAS, (A, n).

    Bands use the scaled EDGES (flights); scores are |rul - pred| without a cap (CAP is not binding).
    """
    return cp_bins_halfwidth(pred, cal.pred.to_numpy(), np.abs(cal.rul.to_numpy() - cal.pred.to_numpy()),
                             ALPHAS, EDGES)


def lives(df: pd.DataFrame) -> np.ndarray:
    """Failure flight of each engine (cycle + true RUL of any of its windows), in unit order."""
    return (df.cycle + df.rul).groupby(df.unit).first().to_numpy(float)


def firing(df: pd.DataFrame, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decision cycles of the interval rule per level (A, E) and of the point rule per margin (M, E)."""
    u, c, p = df.unit.to_numpy(), df.cycle.to_numpy(), df.pred.to_numpy()
    lower = np.clip(p - q, 0, CAP)
    return first_crossing(u, c, lower, [LEAD])[:, 0, :], first_crossing(u, c, p, LEAD + MARGINS)[0]


def tuning(oof: pd.DataFrame) -> dict:
    """Level, margin and age per cost ratio, chosen on the development engines (cross-conformal)."""
    fi, fp, life = [], [], []
    for k in sorted(oof.fold.unique()):
        own = oof[oof.fold == k].sort_values(["unit", "cycle"])
        # Each fold's intervals are calibrated on the other folds only (cross-conformal).
        a, b = firing(own, halfwidth(own.pred.to_numpy(), oof[oof.fold != k]))
        fi.append(a), fp.append(b), life.append(lives(own))
    fi, fp, life = np.concatenate(fi, axis=1), np.concatenate(fp, axis=1), np.concatenate(life)
    io, po = outcomes(fi, life, LEAD), outcomes(fp, life, LEAD)
    out = {}
    # "alpha" and "margin" are stored as indices into ALPHAS and MARGINS.
    for r in RATIOS:
        out[r] = {"alpha": int(np.argmin(normalised_cost(*io, life, r))),
                  "margin": int(np.argmin(normalised_cost(*po, life, r))),
                  "age": weibull_optimal_age(life, r)}
    return out


def simulate_test(oof: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Outcomes of every policy on the test engines: failed, used (R, E), and the interval check."""
    # Sorted by unit and cycle, the order first_crossing requires.
    test = test.sort_values(["unit", "cycle"]).reset_index(drop=True)
    # Test intervals calibrated on all development out-of-fold scores; no test engine is used.
    q = halfwidth(test.pred.to_numpy(), oof)
    fi, fp = firing(test, q)
    life = lives(test)
    tuned = tuning(oof)
    a0 = int(np.flatnonzero(np.isclose(ALPHAS, UNTUNED_ALPHA))[0])
    shape = (len(RATIOS), len(life))
    res = {p: (np.zeros(shape, bool), np.zeros(shape)) for p in POLICIES}
    for i, r in enumerate(RATIOS):
        t = tuned[r]
        for p, (f, u) in {"oracle": oracle_outcomes(life), "age": age_outcomes(t["age"], life),
                          "point": outcomes(fp[0], life, LEAD),
                          "point-tuned": outcomes(fp[t["margin"]], life, LEAD),
                          "interval": outcomes(fi[a0], life, LEAD),
                          "interval-tuned": outcomes(fi[t["alpha"]], life, LEAD)}.items():
            res[p][0][i], res[p][1][i] = f, u
    lo, hi = np.clip(test.pred - q[a0], 0, CAP), np.clip(test.pred + q[a0], 0, CAP)
    windows = test.assign(lo=lo, hi=hi)
    params = {r: {"alpha": float(ALPHAS[t["alpha"]]), "margin": int(MARGINS[t["margin"]]), "age": t["age"]}
              for r, t in tuned.items()}
    return {"outcomes": res, "life": life, "units": np.unique(test.unit), "windows": windows,
            "params": params}


def bootstrap_costs(sims: list[dict], n_boot: int = 2000, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Costs pooled over seeds; engines resampled with their seeds stacked (paired between policies)."""
    life = sims[0]["life"]
    E = len(life)
    # Bootstrap as engine weights (draw counts), as in scripts/decision_study.py.
    w = np.stack([np.bincount(np.random.default_rng(seed + b).integers(0, E, E), minlength=E)
                  for b in range(n_boot)]).astype(float)
    # Row 0 (all ones) is the original sample: c[0] is the point estimate, c[1:] the resamples.
    w = np.vstack([np.ones(E), w])
    costs, rows = {}, []
    ratios = np.asarray(RATIOS, float)[:, None]
    for p in POLICIES:
        failed = np.stack([s["outcomes"][p][0] for s in sims])               # (S, R, E)
        used = np.stack([s["outcomes"][p][1] for s in sims])
        cost_e = np.where(failed, ratios, 1.0).sum(0)                          # (R, E)
        c = (w @ cost_e.T) / (w @ used.sum(0).T) * ((w @ life) / w.sum(1))[:, None]   # (B+1, R)
        costs[p] = c
        for i, r in enumerate(RATIOS):
            rows.append({"ratio": r, "policy": p, "cost": c[0, i], "cost_lo": np.quantile(c[1:, i], 0.025),
                         "cost_hi": np.quantile(c[1:, i], 0.975), "failure_rate": float(failed[:, i].mean()),
                         "wasted_cycles": float((life - used[:, i]).mean())})
    comps = {f"{p1} - {p2}": {str(r): {"diff": float(costs[p1][0, i] - costs[p2][0, i]),
                                       "ci": [float(np.quantile(costs[p1][1:, i] - costs[p2][1:, i], 0.025)),
                                              float(np.quantile(costs[p1][1:, i] - costs[p2][1:, i], 0.975))]}
                              for i, r in enumerate(RATIOS)} for p1, p2 in COMPARISONS}
    return pd.DataFrame(rows), comps


def engine_bootstrap_mean(values: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """Mean of per-window `values` and its 95 % interval from resampling whole engines (`groups`)."""
    _, codes = np.unique(groups, return_inverse=True)
    n = codes.max() + 1
    s, c = np.bincount(codes, values, n), np.bincount(codes, minlength=n)
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    boot = s[idx].sum(1) / c[idx].sum(1)
    return float(values.mean()), [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


# ---------------------------------------------------------------- report
def report(a) -> None:
    """RQ1 ranking, RQ2 coverage and RQ3 costs from the saved runs; writes summary.json and figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = a.out_dir / "runs"
    stats = load_stats(a.data_dir)
    info = life_check(stats)
    bench = pd.concat([pd.read_csv(p) for p in sorted(runs.glob("benchmark_seed*.csv.gz"))],
                      ignore_index=True)
    seconds = {int(p.stem.split("seed")[1]): json.loads(p.read_text())["fit_seconds"]
               for p in sorted(runs.glob("benchmark_seed*.json"))}
    ds_of = info.dataset.to_dict()
    bench["dataset"] = bench.unit.map(ds_of)
    summary = {"constants": {"degree": DEGREE, "scale": SCALE, "median_life": NCMAPSS_MEDIAN_LIFE,
                             "window": WINDOW, "baseline": BASELINE, "edges": list(EDGES), "lead": LEAD,
                             "near": NEAR, "margins": [int(MARGINS[0]), int(MARGINS[-1])]},
               "data": info.groupby(["dataset", "split"]).agg(engines=("last", "size"),
                                                              median_life=("last", "median")).reset_index()
               .to_dict("records")}

    # RQ1: every test window, seeds stacked; clusters = test engines
    per = []
    for (model, seed), g in bench.groupby(["model", "seed"]):
        y, p = g.rul.to_numpy(), g.pred.to_numpy()
        per.append({"model": model, "seed": seed, "rmse": rmse(y, p), "nasa_score": nasa_score(y, p),
                    "late_share_near": late_share(y, p, NEAR),
                    "fit_seconds": seconds.get(seed, {}).get(model)})
    per = pd.DataFrame(per)
    per.to_csv(a.out_dir / "benchmark_runs.csv", index=False, float_format="%.4f", lineterminator="\n")
    models = [m for m in RANKED if m in set(per.model)]
    rq1 = {m: {k: float(per.loc[per.model == m, k].mean()) for k in ("rmse", "nasa_score", "late_share_near")}
           | {"rmse_sd": float(per.loc[per.model == m, "rmse"].std(ddof=0)),
              "median_fit_seconds": float(per.loc[per.model == m, "fit_seconds"].median())} for m in models}
    ref = bench[bench.model == REFERENCE].sort_values(["seed", "unit", "cycle"])
    for m in models:
        if m == REFERENCE:
            continue
        other = bench[bench.model == m].sort_values(["seed", "unit", "cycle"])
        if len(other) != len(ref):
            continue
        res = cluster_bootstrap_rmse(ref.rul.to_numpy(), ref.pred.to_numpy(), other.pred.to_numpy(),
                                     groups=ref.unit.to_numpy(), n_boot=2000, seed=0)
        rq1[m]["vs_reference"] = res["diff"]
    # blocks = data set x seed (test engines of one data set), as the subsets x seeds of Phase 3
    blocks = bench.groupby(["dataset", "seed", "model"]).apply(lambda g: rmse(g.rul, g.pred),
                                                               include_groups=False)
    table = blocks.unstack("model")[models].dropna()
    tests = {}
    if table.shape[1] >= 3:
        ranks, pw = average_ranks(table), pairwise_wilcoxon(table)
        tests = {"n_blocks": len(table), "average_ranks": ranks.round(3).to_dict(),
                 "friedman": friedman(table),
                 "pairwise": pw.to_dict("records"), "cliques": cliques(ranks, pw)}
        ax = plot_critical_difference(ranks, cliques(ranks, pw),
                                      title=f"N-CMAPSS test RMSE, mean rank, {len(table)} blocks")
        ax.figure.savefig(a.out_dir / "critical_difference.png", dpi=150, bbox_inches="tight")
        plt.close(ax.figure)
    per_ds = bench.groupby(["dataset", "model"]).apply(lambda g: rmse(g.rul, g.pred), include_groups=False)
    summary["rq1"] = {"models": rq1, "tests": tests,
                      "per_dataset_rmse": per_ds.unstack("model")[models].round(2).to_dict("index")}

    # RQ2 and RQ3: test engines, thresholds and calibration from the development engines
    sims, wins = [], []
    seeds = sorted(int(p.name.split("seed")[1].split(".")[0]) for p in runs.glob("oof_seed*.csv.gz"))
    for seed in seeds:
        oof = pd.read_csv(runs / f"oof_seed{seed}.csv.gz")
        test = pd.read_csv(runs / f"test_seed{seed}.csv.gz")
        s = simulate_test(oof, test)
        s["oof"] = oof
        sims.append(s)
        wins.append(s["windows"])
    if sims:
        w = pd.concat(wins, ignore_index=True)
        inside = ((w.lo <= w.rul) & (w.rul <= w.hi)).to_numpy(float)
        cov, cov_ci = engine_bootstrap_mean(inside, w.unit.to_numpy())
        below = (w.rul < w.lo).to_numpy(float)
        near = (w.rul < NEAR).to_numpy()
        cal = pd.concat([s["oof"] for s in sims])
        # Reference: the 90 % interval that ignores the sensors (quantiles of the RUL itself).
        ref_width = float(np.quantile(cal.rul, 0.95) - np.quantile(cal.rul, 0.05))
        oof_cov = []
        for s in sims:
            o = s["oof"]
            for k in sorted(o.fold.unique()):
                own = o[o.fold == k]
                q = halfwidth(own.pred.to_numpy(), o[o.fold != k])[np.isclose(ALPHAS, UNTUNED_ALPHA)][0]
                oof_cov.append(((own.pred - q <= own.rul) & (own.rul <= own.pred + q)).to_numpy())
        per_engine = pd.Series(inside).groupby(w.unit.to_numpy()).mean()
        summary["rq2"] = {"test_coverage": cov, "test_coverage_ci": cov_ci,
                          "test_coverage_near": float(inside[near].mean()),
                          "test_below": float(below.mean()), "test_width": float((w.hi - w.lo).mean()),
                          "test_width_near": float((w.hi - w.lo)[near].mean()),
                          "reference_width": ref_width,
                          "dev_oof_coverage": float(np.concatenate(oof_cov).mean()),
                          "engines_covered_below_80": float((per_engine < 0.8).mean()),
                          "per_dataset_coverage": pd.Series(inside).groupby(w.unit.map(ds_of).to_numpy())
                          .mean().round(4).to_dict()}
        table3, comps = bootstrap_costs(sims)
        table3.to_csv(a.out_dir / "costs.csv", index=False, float_format="%.4f", lineterminator="\n")
        params = pd.DataFrame([{"ratio": r, **v} for s in sims for r, v in s["params"].items()])
        summary["rq3"] = {"comparisons": comps,
                          "tuned_median": params.groupby("ratio").median().to_dict("index"),
                          "costs": table3.round(4).to_dict("records"), "n_test_engines": len(sims[0]["life"])}
        fig, ax = plt.subplots(figsize=(6, 4))
        for p in POLICIES[1:]:
            t = table3[table3.policy == p]
            ax.plot(t.ratio, t.cost, marker="o", label=p)
            ax.fill_between(t.ratio, t.cost_lo, t.cost_hi, alpha=0.15)
        ax.set(xscale="log", yscale="log", xlabel="C_f / C_p", ylabel="cost per engine life (C_p)",
               title=f"N-CMAPSS test engines, lead time {LEAD} flights")
        ax.legend(fontsize=8)
        fig.savefig(a.out_dir / "cost_curves.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    summary["hypotheses"] = hypotheses(summary)
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), newline="\n")
    print(json.dumps(summary["hypotheses"], indent=2))


def hypotheses(s: dict) -> dict:
    """Verdicts of H6a (RQ1 ranking), H6b (RQ2 coverage and width) and H6c (RQ3 costs) from `summary`.

    H6a: gradient boosting with features is best and every other model's 95 % interval
    of the RMSE difference lies above zero. H6b: test coverage >= MIN_COVERAGE with a mean
    width of at most MAX_WIDTH_SHARE of the reference width. H6c: the RQ3 pattern of C-MAPSS
    repeats (tuned policies beat age, the untuned point fails often, the untuned interval
    beats it, and the tuned interval and point tie within TUNED_TIE).
    """
    out = {}
    m = s["rq1"]["models"]
    if REFERENCE in m and len(m) > 1:
        best = min(m, key=lambda k: m[k]["rmse"])
        worse = {k: v["vs_reference"]["ci_low"] > 0 for k, v in m.items() if "vs_reference" in v}
        out["H6a"] = {"best_model": best, "every_other_model_worse": worse,
                      "holds": best == REFERENCE and all(worse.values())}
    if "rq2" in s:
        r = s["rq2"]
        out["H6b"] = {"coverage": r["test_coverage"], "width_share": r["test_width"] / r["reference_width"],
                      "holds": r["test_coverage"] >= MIN_COVERAGE
                      and r["test_width"] / r["reference_width"] <= MAX_WIDTH_SHARE}
    if "rq3" in s:
        c, costs = s["rq3"]["comparisons"], pd.DataFrame(s["rq3"]["costs"])
        beats_age = all(c[f"{p} - age"][str(r)]["ci"][1] < 0 for p in ("interval-tuned", "point-tuned")
                        for r in RATIOS)
        fail = float(costs[costs.policy == "point"].failure_rate.mean())
        interval_beats_point = all(c["interval - point"][str(r)]["ci"][1] < 0 for r in RATIOS)
        tie = all(abs(c["interval-tuned - point-tuned"][str(r)]["diff"]) <= TUNED_TIE for r in RATIOS)
        out["H6c"] = {"tuned_beat_age": beats_age, "untuned_point_failure_rate": fail,
                      "interval_beats_untuned_point": interval_beats_point,
                      "tuned_interval_ties_tuned_point": tie,
                      "holds": beats_age and fail >= MIN_UNTUNED_FAILURES and interval_beats_point and tie}
    return out


def main() -> None:
    """Run the missing seeds, then build the report (paper appendix C)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--models", nargs="+", default=RANKED, choices=RANKED)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "ncmapss")
    p.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "ncmapss")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if a.threads:
        import torch
        from threadpoolctl import threadpool_limits
        # Called without `with`: the limit stays in force for the whole process.
        threadpool_limits(a.threads)
        torch.set_num_threads(a.threads)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if not a.report:
        run_all(a)
    report(a)


if __name__ == "__main__":
    main()
