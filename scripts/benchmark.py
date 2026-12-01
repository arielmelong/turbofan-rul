"""Phase 3 (RQ1): compare six regressors on FD001 to FD004 over five seeds.

The protocol is in `rul.benchmark`. Every (subset, seed, model) run is appended
to `reports/benchmark/runs.jsonl` as soon as it finishes, so an interrupted run
resumes where it stopped. `--report` only reads that file and writes:

* `reports/benchmark/summary.json` - mean and std per subset and model, Friedman
  test and Holm-corrected Wilcoxon tests over the 20 blocks (subset x seed),
  and per subset a paired bootstrap over test engines against gradient boosting;
* `reports/benchmark/critical_difference.png` (raw truth) and `critical_difference_capped.png`;
* `reports/benchmark/runs.csv` - one row per run with every metric and the fit time;
* `reports/benchmark/test_predictions.csv` - one row per run and test engine (true and predicted RUL).

Usage:
    python scripts/benchmark.py --threads 4            # all runs (several hours on a laptop CPU)
    python scripts/benchmark.py --models GB CNN --subsets FD001 --seeds 0
    python scripts/benchmark.py --report
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from rul.benchmark import CONTROLS, MODELS, make_split, run_model
from rul.data import read_rul, read_split
from rul.metrics import cluster_bootstrap_rmse
from rul.pipeline import SELECTED, FeatureConfig
from rul.stats import average_ranks, cliques, friedman, pairwise_wilcoxon, plot_critical_difference

ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
REFERENCE = "GB+features"         # every other model is compared with the served model's recipe
CD_PLOTS = {"test_rmse": ("Test RMSE", "critical_difference.png"),
            "test_rmse_capped": ("Test RMSE, truth capped at 125", "critical_difference_capped.png")}


def main() -> None:
    """Run the missing (subset, seed, model) combinations, then write the report (paper section 4)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subsets", nargs="+", default=SUBSETS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "benchmark")
    p.add_argument("--threads", type=int, default=None, help="BLAS/OpenMP/torch threads")
    p.add_argument("--report", action="store_true", help="only summarise runs.jsonl")
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = a.out_dir / "runs.jsonl"
    if not a.report:
        # torch has its own thread pool; threadpool_limits caps the BLAS / OpenMP pools
        # used by scikit-learn and numpy (None leaves them unchanged).
        if a.threads:
            torch.set_num_threads(a.threads)
        with threadpool_limits(a.threads):
            run_all(a, runs_path)
    report(runs_path, a.out_dir, a.data_dir)


def run_all(a, runs_path: Path) -> None:
    """Fit and score every requested run not yet in runs.jsonl; each run is appended when it finishes."""
    done ={(r["subset"], r["seed"], r["model"]) for r in read_runs(runs_path)}
    for seed in a.seeds:                    # seed outermost: every finished seed adds complete blocks
        for subset in a.subsets:
            train = read_split(a.data_dir / f"train_{subset}.txt")
            test = read_split(a.data_dir / f"test_{subset}.txt")
            test_rul = read_rul(a.data_dir / f"RUL_{subset}.txt")
            todo = [m for m in a.models if (subset, seed, m) not in done]
            if not todo:
                continue
            # One split per (subset, seed), shared by all models: their scores are paired.
            split = make_split(train, test, subset, seed)
            # Predictions are matched to RUL_*.txt by position: engines must be 1..N in order.
            assert np.array_equal(split.test["default"].unit, np.arange(1, len(test_rul) + 1))
            results: dict[str, dict] = {}
            for model in todo:
                if model == "GB+features" and SELECTED[subset] == FeatureConfig() and "GB" in results:
                    res = results["GB"]                     # nothing selected: identical to GB
                else:
                    res = run_model(model, split, test_rul, seed)
                results[model] = res
                with open(runs_path, "a", newline="\n") as f:
                    f.write(json.dumps({"subset": subset, "seed": seed, "model": model, **res,
                                        "finished": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
                print(f"{subset} seed {seed} {model:13s} fit {res['fit_seconds']:6.0f}s  "
                      f"val {res['val']['rmse']:6.2f}  test {res['test']['rmse']:6.2f}", flush=True)


def read_runs(path: Path) -> list[dict]:
    """All runs recorded so far (one JSON object per line); empty if the file does not exist."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def report(runs_path: Path, out_dir: Path, data_dir: Path) -> None:
    """Write runs.csv, test_predictions.csv, summary.json and the critical-difference plots."""
    runs = read_runs(runs_path)
    if not runs:
        print("no runs yet")
        return
    flat = pd.DataFrame([{"subset": r["subset"], "seed": r["seed"], "model": r["model"],
                          **{f"test_{k}": v for k, v in r["test"].items()},
                          **{f"val_{k}": v for k, v in r["val"].items()},
                          "fit_seconds": r["fit_seconds"], "predict_seconds": r["predict_seconds"]}
                         for r in runs])
    flat.sort_values(["subset", "seed", "model"]).to_csv(out_dir / "runs.csv", index=False,
                                                         float_format="%.4f", lineterminator="\n")
    export_predictions(runs, data_dir, out_dir / "test_predictions.csv")
    metrics = ["test_rmse", "test_rmse_capped", "test_nasa_score", "test_late_share_30", "val_rmse",
               "fit_seconds", "predict_seconds"]
    summary: dict = {"per_subset": {}, "tests": {}, "vs_reference": {}}
    for (subset, model), g in flat.groupby(["subset", "model"]):
        summary["per_subset"].setdefault(subset, {})[model] = {
            **{m: {"mean": float(g[m].mean()), "std": float(g[m].std(ddof=0))} for m in metrics},
            "n_seeds": len(g)}

    # Friedman and Wilcoxon-Holm over complete blocks only (every model run on that subset x seed)
    # On FD002/FD004 a cap of 125 alone costs 18-20 cycles of raw-truth RMSE (22-27 % of the test engines
    # have more life left), so the ranking is reported for both conventions.
    for metric in ("test_rmse", "test_rmse_capped", "test_nasa_score", "val_rmse"):
        ranked = flat[~flat.model.isin(CONTROLS)]
        # One row per block (subset x seed), one column per model; dropna keeps complete blocks.
        table = ranked.pivot_table(index=["subset", "seed"], columns="model", values=metric).dropna()
        # Friedman needs at least 3 models; a ranking over a single block means nothing.
        if len(table) < 2 or table.shape[1] < 3:
            continue
        ranks = average_ranks(table)
        pw = pairwise_wilcoxon(table)
        summary["tests"][metric] = {"n_blocks": len(table), "average_ranks": ranks.round(3).to_dict(),
                                    "friedman": friedman(table), "pairwise": pw.to_dict("records"),
                                    "cliques": cliques(ranks, pw)}
        if metric in CD_PLOTS:
            import matplotlib
            matplotlib.use("Agg")
            ax = plot_critical_difference(ranks, cliques(ranks, pw),
                                          title=f"{CD_PLOTS[metric][0]}, mean rank, {len(table)} blocks")
            ax.figure.savefig(out_dir / CD_PLOTS[metric][1], dpi=150, bbox_inches="tight")

    # Per subset: test engines resampled, every seed kept (rows = engine x seed, clusters = engines)
    for subset, g in pd.DataFrame(runs).groupby("subset"):
        y = read_rul(data_dir / f"RUL_{subset}.txt")
        by = {(r.model, r.seed): np.asarray(r.pred) for r in g.itertuples()}
        seeds = sorted({s for (m, s) in by if m == REFERENCE})
        for model in sorted({m for m, _ in by} - {REFERENCE}):
            common = [s for s in seeds if (model, s) in by]
            if not common:
                continue
            # Seeds are stacked; the cluster id is the engine index, so resampling an engine
            # takes its predictions from every seed together.
            res = cluster_bootstrap_rmse(np.tile(y, len(common)),
                                         np.concatenate([by[(REFERENCE, s)] for s in common]),
                                         np.concatenate([by[(model, s)] for s in common]),
                                         groups=np.tile(np.arange(len(y)), len(common)), n_boot=2000, seed=0)
            summary["vs_reference"].setdefault(subset, {})[model] = {**res["diff"], "n_seeds": len(common)}
    summary["reference"] = REFERENCE
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), newline="\n")
    print_summary(summary)


def export_predictions(runs: list[dict], data_dir: Path, path: Path) -> None:
    """One CSV row per run and test engine, with the true RUL from RUL_*.txt (unit u is line u)."""
    truth ={s: read_rul(data_dir / f"RUL_{s}.txt") for s in {r["subset"] for r in runs}}
    rows = [pd.DataFrame({"subset": r["subset"], "seed": r["seed"], "model": r["model"], "unit": r["unit"],
                          "true_rul": truth[r["subset"]][np.asarray(r["unit"]) - 1], "pred": r["pred"]})
            for r in runs]
    (pd.concat(rows, ignore_index=True).sort_values(["subset", "seed", "model", "unit"])
       .to_csv(path, index=False, float_format="%.3f", lineterminator="\n"))


def print_summary(summary: dict) -> None:
    """Console table per subset (models sorted by mean test RMSE) and the rank-test verdict."""
    for subset, models in summary["per_subset"].items():
        print(f"\n{subset}   test RMSE (mean ± std over seeds) | val RMSE | fit s | "
              f"change vs {REFERENCE} [95 % CI]")
        for model, r in sorted(models.items(), key=lambda kv: kv[1]["test_rmse"]["mean"]):
            d = summary["vs_reference"].get(subset, {}).get(model)
            diff = f"{d['diff']:+.2f} [{d['ci_low']:+.2f}, {d['ci_high']:+.2f}]" if d else ""
            print(f"  {model:13s} {r['test_rmse']['mean']:6.2f} ± {r['test_rmse']['std']:4.2f}  "
                  f"{r['val_rmse']['mean']:6.2f}  {r['fit_seconds']['mean']:7.0f}  {diff}")
    t = summary["tests"].get("test_rmse")
    if t:
        print(f"\nFriedman over {t['n_blocks']} blocks: p = {t['friedman']['p_value']:.2g}; average ranks "
              + ", ".join(f"{k} {v:.2f}" for k, v in t["average_ranks"].items()))
        print("not significantly different (Holm): " + "; ".join(" ~ ".join(c) for c in t["cliques"]))


if __name__ == "__main__":
    main()
