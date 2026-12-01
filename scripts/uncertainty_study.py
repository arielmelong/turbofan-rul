"""Phase 4 (RQ2): can prediction intervals reach 90 % coverage and stay narrow?

Protocol (docs/PROJECT.md, "Phase 4 protocol"), per subset and seed:

* the training engines are split 80 / 20 by engine, exactly as in the Phase 3 benchmark;
* on the 80 % (fitting engines), 5-fold cross-validation grouped by engine: each fold fits
  the Phase 2 feature pipeline and three gradient-boosting models (point, 5 % and 95 %
  quantiles) on every 3rd window of the other folds, and scores the held-out engines.
  Those out-of-fold windows with true RUL <= 150 are the calibration set (CV+);
* the 20 % (validation engines, all windows with true RUL <= 150) measure coverage and
  choose the method; the official test engines (last window) are scored once.

Usage:
    python scripts/uncertainty_study.py                 # all subsets, seeds 0-4 (resumable)
    python scripts/uncertainty_study.py --report        # tables, tests, figures from runs.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rul.analysis import fault_modes
from rul.benchmark import TRAIN_STRIDE, VAL_SHARE, thin
from rul.cv import MAX_EVAL_RUL, engine_folds
from rul.data import SENSOR_COLS, load_subset
from rul.models import make_baseline
from rul.pipeline import SELECTED, FeaturePipeline
from rul.uncertainty import (
    ALPHA,
    absolute_scores,
    cqr_scores,
    cv_plus,
    cv_plus_binned,
    interval_metrics,
    make_quantile_model,
    rul_bins,
    winkler_score,
)

ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
METHODS = ["QR", "CP", "CP-bins", "CQR"]
N_FOLDS = 5
RUL_BANDS = [(0, 30), (30, 75), (75, MAX_EVAL_RUL + 1)]     # true RUL bands, [low, high)
MIN_VAL_COVERAGE = 0.87                                    # selection rule, fixed before running


def band_name(lo: float, hi: float) -> str:
    """Label of a true-RUL band, e.g. "0-30"; the open top band is shown as ending at 150."""
    return f"{lo}-{min(hi, MAX_EVAL_RUL)}"


# ---------------------------------------------------------------- one subset and seed
def fit_folds(fit_df, val_df, test_df, subset, seed):
    """Out-of-fold calibration predictions, and every fold model's predictions on val and test.

    Returns (cal, val_ws, val, test_ws, test): `cal` has one row per calibration window
    (fold, unit, rul, pred, lo, hi); `val` and `test` map "pred" / "lo" / "hi" to arrays
    of shape (n_points, N_FOLDS), one column per fold model, as CV+ needs.
    """
    cfg = SELECTED[subset]
    cal, val_preds, test_preds = [], [], []
    val_ws = test_ws = None
    for k, held in enumerate(engine_folds(fit_df.unit.unique(), N_FOLDS, seed)):
        is_held = fit_df.unit.isin(held)
        pipe = FeaturePipeline(cfg, seed).fit(fit_df[~is_held])
        tr = thin(pipe.train_windows(fit_df[~is_held]), TRAIN_STRIDE)
        ca = pipe.train_windows(fit_df[is_held])
        va, te = pipe.train_windows(val_df), pipe.last_windows(test_df)
        keep = ca.rul <= MAX_EVAL_RUL
        weight = tr.weight if cfg.weighting else None
        models = {"pred": make_baseline(seed), "lo": make_quantile_model(ALPHA / 2, seed),
                  "hi": make_quantile_model(1 - ALPHA / 2, seed)}
        for m in models.values():
            m.fit(tr.X, tr.target, sample_weight=weight)

        def predict(X, models=models):
            """Clipped predictions of the three models of this fold (models bound at definition)."""
            return {name: np.clip(m.predict(X), 0, cfg.cap) for name, m in models.items()}

        cal.append(pd.DataFrame({"fold": k, "unit": ca.unit[keep], "rul": ca.rul[keep],
                                 **{n: v for n, v in predict(ca.X[keep]).items()}}))
        val_preds.append(predict(va.X))
        test_preds.append(predict(te.X))
        # Rebuilt by every fold's pipeline; the windows (unit, rul) are the same, only X differs.
        val_ws, test_ws = va, te
    stack = lambda preds, n: np.column_stack([p[n] for p in preds])          # noqa: E731
    val = {n: stack(val_preds, n) for n in ("pred", "lo", "hi")}
    test = {n: stack(test_preds, n) for n in ("pred", "lo", "hi")}
    return pd.concat(cal, ignore_index=True), val_ws, val, test_ws, test


def intervals(cal: pd.DataFrame, base: dict, cap: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Lower and upper bound of every method for the points whose fold predictions are `base`."""
    # Scores against the capped truth: the interval is for the quantity the model learns.
    y = np.minimum(cal.rul.to_numpy(float), cap)
    fold = cal.fold.to_numpy()
    # Mean of the fold models: used to pick the band of a new point in CP-bins.
    point = base["pred"].mean(axis=1)
    abs_s = absolute_scores(y, cal.pred.to_numpy())
    out = {
        # Uncalibrated reference: the fold models' quantiles, averaged.
        "QR": (base["lo"].mean(axis=1), base["hi"].mean(axis=1)),
        "CP": cv_plus(base["pred"], base["pred"], abs_s, fold),
        "CP-bins": cv_plus_binned(base["pred"], base["pred"], abs_s, fold,
                                  rul_bins(cal.pred.to_numpy()), rul_bins(point)),
        "CQR": cv_plus(base["lo"], base["hi"],
                       cqr_scores(y, cal.lo.to_numpy(), cal.hi.to_numpy()), fold),
    }
    return {m: (np.clip(lo, 0, cap), np.clip(hi, 0, cap)) for m, (lo, hi) in out.items()}


def run_one(train, test, test_rul, subset, seed, modes: pd.Series | None) -> dict:
    """Fit, calibrate and score all four methods for one subset and seed.

    `modes` (FD003 only) labels each training engine HPC or fan, to report coverage per
    fault mode. Validation metrics use windows with true RUL <= 150; test metrics use the
    last window of every official test engine. Returns one JSON-ready record.
    """
    t0 = time.time()
    cap = SELECTED[subset].cap
    units = np.random.default_rng(seed).permutation(train.unit.unique())   # same split as Phase 3
    val_units = units[: int(round(VAL_SHARE * len(units)))]
    is_val = train.unit.isin(val_units)
    cal, va, val_base, te, test_base = fit_folds(train[~is_val], train[is_val], test, subset, seed)
    fit_s = time.time() - t0

    keep = va.rul <= MAX_EVAL_RUL
    val_base = {n: v[keep] for n, v in val_base.items()}
    val_rul, val_unit = va.rul[keep], va.unit[keep]
    val_y = np.minimum(val_rul, cap)
    val_iv, test_iv = intervals(cal, val_base, cap), intervals(cal, test_base, cap)
    test_y = np.minimum(test_rul, cap)
    y_cal = np.minimum(cal.rul.to_numpy(float), cap)
    reference = np.quantile(y_cal, [ALPHA / 2, 1 - ALPHA / 2])      # interval that ignores the sensors

    res = {"subset": subset, "seed": seed, "n_calibration": int(len(cal)),
           "n_calibration_engines": int(cal.unit.nunique()), "n_val_engines": int(len(val_units)),
           "reference_width": float(reference[1] - reference[0]), "fit_seconds": fit_s,
           "val": {}, "test": {}}
    for m in METHODS:
        lo, hi = val_iv[m]
        inside = (lo <= val_y) & (val_y <= hi)
        # Coverage per engine: a 90 % average can hide engines that are almost never covered.
        per_engine = pd.Series(inside).groupby(val_unit).mean()
        # "coverage" is against the capped truth; "coverage_raw" against the uncapped one.
        v = {**interval_metrics(val_y, lo, hi),
             "coverage_raw": float(np.mean((lo <= val_rul) & (val_rul <= hi))),
             "engine_coverage_mean": float(per_engine.mean()),
             "engines_below_80": float((per_engine < 0.8).mean()),
             "bands": {band_name(a, b): interval_metrics(val_y[(val_rul >= a) & (val_rul < b)],
                                                         lo[(val_rul >= a) & (val_rul < b)],
                                                         hi[(val_rul >= a) & (val_rul < b)])
                       for a, b in RUL_BANDS}}
        if modes is not None:
            mode = modes.reindex(val_unit).to_numpy()
            v["modes"] = {md: interval_metrics(val_y[mode == md], lo[mode == md], hi[mode == md])
                          for md in ("HPC", "fan")}
        res["val"][m] = v

        lo, hi = test_iv[m]
        near = test_rul < 30
        res["test"][m] = {**interval_metrics(test_y, lo, hi),
                          "coverage_raw": float(np.mean((lo <= test_rul) & (test_rul <= hi))),
                          "near": interval_metrics(test_y[near], lo[near], hi[near]),
                          "lower": np.round(lo, 3).tolist(), "upper": np.round(hi, 3).tolist()}
    res["test_unit"] = te.unit.tolist()
    res["test_pred"] = np.round(test_base["pred"].mean(axis=1), 3).tolist()
    return res


def infer_modes(data_dir: Path) -> pd.Series:
    """FD003 fault modes of the training engines, as in notebook 04 (section 7)."""
    from rul.conditions import OperatingRegimes

    norm, feats = {}, {}
    for s in ("FD001", "FD003"):
        tr = load_subset(data_dir, s)[0]
        # k=1: plain global standardisation (both subsets have a single operating condition).
        reg = OperatingRegimes(k=1).fit(tr)
        std = pd.DataFrame(reg.std).T
        feats[s] = [c for c in SENSOR_COLS if (std[c] > 1e-4).all()]
        norm[s] = reg.normalise(tr)
    common = [c for c in feats["FD003"] if c in feats["FD001"]]
    return fault_modes(norm["FD003"], norm["FD001"], common)


def run_all(a) -> None:
    """Run every (subset, seed) not yet in runs.jsonl; each result is appended when it finishes."""
    out = a.out_dir / "runs.jsonl"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["subset"], r["seed"]) for r in map(json.loads, out.read_text().splitlines())}
    modes = infer_modes(a.data_dir) if "FD003" in a.subsets else None
    for seed in a.seeds:
        for subset in a.subsets:
            if (subset, seed) in done:
                continue
            train, test, test_rul = load_subset(a.data_dir, subset)
            res = run_one(train, test, np.asarray(test_rul, float), subset, seed,
                          modes if subset == "FD003" else None)
            with open(out, "a", newline="\n") as fh:
                fh.write(json.dumps(res) + "\n")
            line = "  ".join(f"{m} {res['val'][m]['coverage']:.1%}/{res['val'][m]['width']:.0f}"
                             for m in METHODS)
            print(f"{subset} seed {seed} ({res['fit_seconds']:.0f} s) val coverage/width: {line}",
                  flush=True)


# ---------------------------------------------------------------- report
def _engine_bootstrap(cover: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % interval of the mean of a (seeds x engines) array, resampling engines."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, cover.shape[1], size=(n_boot, cover.shape[1]))
    # cover[:, idx] is (seeds, n_boot, engines): a resampled engine keeps all its seeds.
    means = cover[:, idx].mean(axis=(0, 2))
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def report(a) -> None:
    """Tables, the method selection, paired test comparisons and figures from runs.jsonl (paper section 5)."""
    import matplotlib.pyplot as plt

    runs = [json.loads(line) for line in (a.out_dir / "runs.jsonl").read_text().splitlines()]
    subsets = [s for s in SUBSETS if any(r["subset"] == s for r in runs)]
    rows, tests, csv_rows, winks = [], {}, [], {}
    for s in subsets:
        rs = sorted((r for r in runs if r["subset"] == s), key=lambda r: r["seed"])
        test_rul = np.asarray(load_subset(a.data_dir, s)[2], float)
        y = np.minimum(test_rul, SELECTED[s].cap)
        tests[s], winks[s] = {}, {}
        for m in METHODS:
            lo = np.array([r["test"][m]["lower"] for r in rs])
            hi = np.array([r["test"][m]["upper"] for r in rs])
            cover = (lo <= y) & (y <= hi)
            wink = winks[s][m] = winkler_score(y, lo, hi)               # seeds x engines
            tests[s][m] = {"coverage_ci": _engine_bootstrap(cover.astype(float)),
                           "winkler_ci": _engine_bootstrap(wink)}
            for r in rs:
                rows.append({"subset": s, "seed": r["seed"], "method": m,
                             "reference_width": r["reference_width"],
                             **{f"val_{k}": v for k, v in r["val"][m].items()
                                if not isinstance(v, (dict, list))},
                             **{f"val_coverage_{b}": v["coverage"] for b, v in r["val"][m]["bands"].items()},
                             **{f"val_width_{b}": v["width"] for b, v in r["val"][m]["bands"].items()},
                             **{f"val_coverage_{md}": v["coverage"]
                                for md, v in r["val"][m].get("modes", {}).items()},
                             **{f"test_{k}": v for k, v in r["test"][m].items()
                                if not isinstance(v, (dict, list))},
                             "test_near_coverage": r["test"][m]["near"]["coverage"],
                             "test_near_below": r["test"][m]["near"]["below"],
                             "test_near_width": r["test"][m]["near"]["width"]})
                for u, p, lw, up, t in zip(r["test_unit"], r["test_pred"], r["test"][m]["lower"],
                                           r["test"][m]["upper"], test_rul, strict=True):
                    csv_rows.append({"subset": s, "seed": r["seed"], "method": m, "unit": u,
                                     "true_rul": t, "pred": p, "lower": lw, "upper": up})
    df = pd.DataFrame(rows)
    df.to_csv(a.out_dir / "runs.csv", index=False, float_format="%.4f", lineterminator="\n")
    pd.DataFrame(csv_rows).to_csv(a.out_dir / "test_intervals.csv", index=False, float_format="%.3f",
                                  lineterminator="\n")

    num = df.select_dtypes("number").columns.drop("seed")
    mean = df.groupby(["subset", "method"])[num].mean()
    std = df.groupby(["subset", "method"])[num].std()

    # Selection rule (fixed before running): lowest validation Winkler score averaged over all
    # blocks, among methods whose mean validation coverage is >= 87 % on every subset.
    by_method = mean.reset_index()
    eligible = [m for m in METHODS
                if (by_method[by_method.method == m].val_coverage >= MIN_VAL_COVERAGE).all()]
    winkler = df.groupby("method").val_winkler.mean()
    chosen = min(eligible, key=winkler.get) if eligible else None

    # Test Winkler score of the chosen method minus each other method, paired on engines.
    paired = {s: {m: {"diff": float((winks[s][chosen] - winks[s][m]).mean()),
                      "ci": _engine_bootstrap(winks[s][chosen] - winks[s][m])}
                  for m in METHODS if m != chosen} for s in subsets} if chosen else {}

    summary = {"alpha": ALPHA, "methods": METHODS, "selection": {
                   "rule": f"lowest mean validation Winkler score among methods with validation "
                           f"coverage >= {MIN_VAL_COVERAGE:.0%} on every subset",
                   "eligible": eligible, "val_winkler": winkler.to_dict(), "chosen": chosen},
               "test_winkler_chosen_minus_other": paired,
               "per_subset": {s: {m: {"mean": mean.loc[(s, m)].to_dict(), "std": std.loc[(s, m)].to_dict(),
                                      "test_ci": tests[s][m]} for m in METHODS} for s in subsets}}
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), newline="\n")

    # Figure 1: validation coverage by true-RUL band.
    bands = [band_name(lo, hi) for lo, hi in RUL_BANDS]
    fig, axes = plt.subplots(1, len(subsets), figsize=(3.2 * len(subsets), 3), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), subsets, strict=True):
        for i, m in enumerate(METHODS):
            vals = [mean.loc[(s, m), f"val_coverage_{b}"] for b in bands]
            ax.bar(np.arange(len(bands)) + (i - 1.5) * 0.2, vals, width=0.2, label=m)
        ax.axhline(1 - ALPHA, color="k", lw=0.8, ls="--")
        ax.set_xticks(range(len(bands)), bands)
        ax.set_xlabel("true RUL (cycles)")
        ax.set_title(s)
        ax.set_ylim(0.4, 1.0)
    np.atleast_1d(axes)[0].set_ylabel("coverage, validation engines")
    fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc="lower center",
               ncol=len(METHODS), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(a.out_dir / "coverage_by_rul.png", dpi=120)
    plt.close(fig)

    # Figure 2: test intervals of the chosen method, FD001 seed 0, engines sorted by true RUL.
    if chosen and "FD001" in subsets:
        t = pd.DataFrame(csv_rows)
        t = t[(t.subset == "FD001") & (t.seed == 0) & (t.method == chosen)].sort_values("true_rul")
        x = np.arange(len(t))
        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.fill_between(x, t.lower, t.upper, color="C0", alpha=0.25, step="mid",
                        label=f"{chosen} interval, {1 - ALPHA:.0%}")
        ax.plot(x, t.pred, "C0.", ms=3, label="prediction")
        ax.plot(x, t.true_rul, "k-", lw=1, label="true RUL")
        ax.axhline(SELECTED["FD001"].cap, color="grey", lw=0.6, ls=":")
        ax.set_xlabel("FD001 test engines, sorted by true RUL")
        ax.set_ylabel("RUL (cycles)")
        ax.legend(fontsize=8, loc="upper left")
        fig.tight_layout()
        fig.savefig(a.out_dir / "test_intervals_FD001.png", dpi=120)
        plt.close(fig)

    print(f"chosen method: {chosen} (eligible: {eligible})")
    cols = ["val_coverage", "val_width", "val_winkler", "val_engines_below_80", "test_coverage",
            "test_width", "test_below", "test_near_coverage", "test_near_below"]
    for s in subsets:
        print(f"\n{s}  reference width {mean.loc[(s, METHODS[0]), 'reference_width']:.0f}")
        print(mean.loc[s][cols].round(3).to_string())
        for m in METHODS:
            lo_ci, hi_ci = tests[s][m]["coverage_ci"]
            print(f"  {m:8s} test coverage 95 % CI [{lo_ci:.1%}, {hi_ci:.1%}]")
        for m, v in paired.get(s, {}).items():
            print(f"  test Winkler {chosen} - {m}: {v['diff']:+.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}]")


def main() -> None:
    """Run the missing (subset, seed) pairs, then build the report."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subsets", nargs="+", default=SUBSETS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "uncertainty")
    p.add_argument("--report", action="store_true", help="only build the report from runs.jsonl")
    a = p.parse_args()
    if not a.report:
        run_all(a)
    report(a)


if __name__ == "__main__":
    main()
