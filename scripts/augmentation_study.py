"""RQ4: data augmentation for gradient boosting and the 1D CNN, FD001 to FD004, five seeds.

The augmentations and the protocol are in `rul.augment`. Every (subset, seed, model,
augmentation) run is appended to `reports/augmentation/runs_<model>.jsonl` as soon as it
finishes, so an interrupted run resumes where it stopped and two models can run in
parallel processes. `--report` only reads those files and writes:

* `summary.json` - mean and std per subset, model and augmentation; per model and
  augmentation, the change against no augmentation over the 20 blocks (subset x seed) with a
  Wilcoxon signed-rank test, Holm-corrected over the six comparisons; per subset a paired
  bootstrap over test engines (every seed kept); whether the runs without augmentation
  reproduce Phase 3;
* `runs.csv` - one row per run; `test_predictions.csv` - one row per run and test engine;
* `effect.png` - change in test RMSE per subset with its 95 % interval.

Usage:
    python scripts/augmentation_study.py --models GB --threads 4
    python scripts/augmentation_study.py --models CNN --threads 4
    python scripts/augmentation_study.py --report
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from threadpoolctl import threadpool_limits

from rul.augment import AUGMENTATIONS, MODELS, fitter, measure_variation
from rul.benchmark import make_split, run_model
from rul.data import read_rul, read_split
from rul.metrics import cluster_bootstrap_rmse
from rul.stats import holm

ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
EFFECT_METRICS = ("test_rmse", "test_rmse_capped", "test_late_share_30", "val_rmse", "val_rmse_near")


def main() -> None:
    """Run the missing (subset, seed, model, augmentation) runs, then write the report (paper appendix A)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subsets", nargs="+", default=SUBSETS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--augmentations", nargs="+", default=list(AUGMENTATIONS), choices=AUGMENTATIONS)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "augmentation")
    p.add_argument("--benchmark-dir", type=Path, default=ROOT / "reports" / "benchmark")
    p.add_argument("--threads", type=int, default=None, help="BLAS/OpenMP/torch threads")
    p.add_argument("--report", action="store_true", help="only summarise the runs_*.jsonl files")
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if not a.report:
        if a.threads:
            torch.set_num_threads(a.threads)
        with threadpool_limits(a.threads):
            run_all(a)
    report(a.out_dir, a.data_dir, a.benchmark_dir)


def run_all(a) -> None:
    """Fit and score every requested run not yet recorded; one JSONL file per model."""
    for seed in a.seeds:                    # seed outermost: every finished seed adds complete blocks
        for subset in a.subsets:
            # Re-read from disk: another process may be running the other model in parallel.
            todo = [(m, k) for m in a.models for k in a.augmentations
                    if (subset, seed, m, k) not in done_runs(a.out_dir, m)]
            if not todo:
                continue
            train = read_split(a.data_dir / f"train_{subset}.txt")
            test = read_split(a.data_dir / f"test_{subset}.txt")
            test_rul = read_rul(a.data_dir / f"RUL_{subset}.txt")
            # Same split as Phase 3 for this (subset, seed), so "none" reproduces the benchmark runs.
            split = make_split(train, test, subset, seed)
            # Noise levels from the unthinned training windows of this split only (no validation/test).
            variation = measure_variation(split.train["all"])
            for model, kind in todo:
                res = run_model(model, split, test_rul, seed, fit=fitter(model, kind, variation))
                row = {"subset": subset, "seed": seed, "model": model, "augmentation": kind, **res,
                       "noise_std": np.round(variation.noise_std, 4).tolist(),
                       "level_std": np.round(variation.level_std, 4).tolist(),
                       "finished": time.strftime("%Y-%m-%d %H:%M")}
                with open(a.out_dir / f"runs_{model}.jsonl", "a", newline="\n") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"{subset} seed {seed} {model:4s} {kind:7s} fit {res['fit_seconds']:6.0f}s  "
                      f"val {res['val']['rmse']:6.2f}  test {res['test']['rmse']:6.2f}", flush=True)


def read_runs(out_dir: Path) -> list[dict]:
    """All recorded runs of every model."""
    return [json.loads(line) for path in sorted(out_dir.glob("runs_*.jsonl"))
            for line in path.read_text().splitlines() if line.strip()]


def done_runs(out_dir: Path, model: str) -> set[tuple]:
    """Keys (subset, seed, model, augmentation) already recorded for one model."""
    path = out_dir / f"runs_{model}.jsonl"
    if not path.exists():
        return set()
    return {(r["subset"], r["seed"], r["model"], r["augmentation"])
            for r in map(json.loads, filter(str.strip, path.read_text().splitlines()))}


def report(out_dir: Path, data_dir: Path, benchmark_dir: Path) -> None:
    """Write runs.csv, test_predictions.csv, summary.json and effect.png from the recorded runs."""
    runs = read_runs(out_dir)
    if not runs:
        print("no runs yet")
        return
    flat = pd.DataFrame([{"subset": r["subset"], "seed": r["seed"], "model": r["model"],
                          "augmentation": r["augmentation"],
                          **{f"test_{k}": v for k, v in r["test"].items()},
                          **{f"val_{k}": v for k, v in r["val"].items()},
                          "fit_seconds": r["fit_seconds"]} for r in runs])
    keys = ["subset", "seed", "model", "augmentation"]
    flat.sort_values(keys).to_csv(out_dir / "runs.csv", index=False, float_format="%.4f", lineterminator="\n")
    truth = {s: read_rul(data_dir / f"RUL_{s}.txt") for s in flat.subset.unique()}
    preds = pd.concat([pd.DataFrame({**{k: r[k] for k in keys}, "unit": r["unit"],
                                     "true_rul": truth[r["subset"]][np.asarray(r["unit"]) - 1],
                                     "pred": r["pred"]}) for r in runs], ignore_index=True)
    preds.sort_values([*keys, "unit"]).to_csv(out_dir / "test_predictions.csv", index=False,
                                              float_format="%.3f", lineterminator="\n")

    metrics = [*EFFECT_METRICS, "fit_seconds"]
    summary: dict = {"settings": settings(), "variation": variation_summary(runs), "per_subset": {},
                     "effect": {}, "vs_none": {}}
    for (subset, model, kind), g in flat.groupby(["subset", "model", "augmentation"]):
        summary["per_subset"].setdefault(subset, {}).setdefault(model, {})[kind] = {
            **{m: {"mean": float(g[m].mean()), "std": float(g[m].std(ddof=0))} for m in metrics},
            "n_seeds": len(g)}

    # Over blocks (subset x seed): augmented minus none, Wilcoxon, Holm over the comparisons of one metric
    for metric in EFFECT_METRICS:
        rows = []
        for model, g in flat.groupby("model"):
            table = g.pivot_table(index=["subset", "seed"], columns="augmentation", values=metric)
            # AUGMENTATIONS[1:] skips "none", the reference of every comparison.
            for kind in [k for k in AUGMENTATIONS[1:] if k in table]:
                # Paired per block: same subset, seed and split, only the augmentation differs.
                d = (table[kind] - table["none"]).dropna()
                if len(d) < 2:
                    continue
                p = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d, zero_method="pratt").pvalue)
                rows.append({"model": model, "augmentation": kind, "n_blocks": len(d),
                             "mean_diff": float(d.mean()), "median_diff": float(d.median()),
                             "better": int((d < 0).sum()), "worse": int((d > 0).sum()), "p_value": p})
        if rows:
            for row, adj in zip(rows, holm([r["p_value"] for r in rows]), strict=True):
                row["p_holm"] = float(adj)
                row["significant"] = bool(adj < 0.05)
            summary["effect"][metric] = rows

    # Per subset: test engines resampled, every seed kept (rows = engine x seed, clusters = engines)
    by = {(r["subset"], r["model"], r["augmentation"], r["seed"]): np.asarray(r["pred"]) for r in runs}
    for subset, model, kind in sorted({(s, m, k) for s, m, k, _ in by if k != "none"}):
        seeds = sorted(s for (su, m, k, s) in by if (su, m, k) == (subset, model, kind)
                       and (subset, model, "none", s) in by)
        if not seeds:
            continue
        y = truth[subset]
        res = cluster_bootstrap_rmse(np.tile(y, len(seeds)),
                                     np.concatenate([by[(subset, model, "none", s)] for s in seeds]),
                                     np.concatenate([by[(subset, model, kind, s)] for s in seeds]),
                                     groups=np.tile(np.arange(len(y)), len(seeds)), n_boot=2000, seed=0)
        summary["vs_none"].setdefault(subset, {}).setdefault(model, {})[kind] = {**res["diff"],
                                                                                 "n_seeds": len(seeds)}
    summary["phase3"] = phase3_check(flat, benchmark_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), newline="\n")
    plot_effect(summary, out_dir / "effect.png")
    print_summary(summary)


def settings() -> dict:
    """The fixed augmentation constants, recorded in the summary next to the results."""
    from rul import augment
    return {"jitter_scale": augment.JITTER_SCALE, "offset_scale": augment.OFFSET_SCALE,
            "mixup_alpha": augment.MIXUP_ALPHA, "gb_copies": augment.GB_COPIES}


def variation_summary(runs: list[dict]) -> dict:
    """Median over sensors of the measured noise levels, averaged over seeds (standardised units)."""
    out = {}
    for subset in sorted({r["subset"] for r in runs}):
        rs = [r for r in runs if r["subset"] == subset]
        out[subset] = {"noise_std": float(np.mean([np.median(r["noise_std"]) for r in rs])),
                       "level_std": float(np.mean([np.median(r["level_std"]) for r in rs]))}
    return out


def phase3_check(flat: pd.DataFrame, benchmark_dir: Path) -> dict:
    """Runs without augmentation should reproduce Phase 3 (same split, seed and model)."""
    path = benchmark_dir / "runs.csv"
    if not path.exists():
        return {}
    ref = pd.read_csv(path)
    out = {}
    for model, g in flat[flat.augmentation == "none"].groupby("model"):
        m = g.merge(ref[ref.model == model], on=["subset", "seed"], suffixes=("", "_phase3"))
        if len(m):
            out[model] = {"n_runs": len(m),
                          "max_abs_diff_test_rmse": float((m.test_rmse - m.test_rmse_phase3).abs().max())}
    # What as many real windows give (see rul.augment): the yardstick for the GB augmentations.
    all_windows = ref[ref.model == "GB-all-windows"].groupby("subset").test_rmse.mean()
    out["GB-all-windows_test_rmse"] = {s: float(v) for s, v in all_windows.items()}
    return out


def plot_effect(summary: dict, path: Path) -> None:
    """One panel per model: change in test RMSE vs none per subset and augmentation, with 95 % intervals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vs = summary["vs_none"]
    models = sorted({m for s in vs.values() for m in s})
    subsets = sorted(vs)
    kinds = [k for k in AUGMENTATIONS[1:] if any(k in vs[s].get(m, {}) for s in vs for m in models)]
    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 3.6), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models, strict=True):
        for j, kind in enumerate(kinds):
            for i, subset in enumerate(subsets):
                d = vs[subset].get(model, {}).get(kind)
                if d is None:
                    continue
                # Dodge: the augmentations of one subset sit side by side around its tick.
                x = i + (j - (len(kinds) - 1) / 2) * 0.22
                ax.errorbar(x, d["diff"], yerr=[[d["diff"] - d["ci_low"]], [d["ci_high"] - d["diff"]]],
                            fmt="o", color=f"C{j}", capsize=3, label=kind if i == 0 else None)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xticks(range(len(subsets)), subsets)
        ax.set_title(model)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("change in test RMSE vs none (cycles)")
    axes[0][-1].legend(frameon=False)
    fig.suptitle("Augmented minus not augmented, 5 seeds, 95 % bootstrap interval over test engines")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def print_summary(summary: dict) -> None:
    """Console tables: per subset and run type, then the Holm-corrected block tests on test RMSE."""
    for subset, models in summary["per_subset"].items():
        print(f"\n{subset}   test RMSE (mean ± std) | val RMSE | fit s | change vs none [95 % CI]")
        for model, kinds in models.items():
            for kind, r in kinds.items():
                d = summary["vs_none"].get(subset, {}).get(model, {}).get(kind)
                diff = f"{d['diff']:+.2f} [{d['ci_low']:+.2f}, {d['ci_high']:+.2f}]" if d else ""
                print(f"  {model:4s} {kind:7s} {r['test_rmse']['mean']:6.2f} ± {r['test_rmse']['std']:4.2f}  "
                      f"{r['val_rmse']['mean']:6.2f}  {r['fit_seconds']['mean']:6.0f}  {diff}")
    for row in summary["effect"].get("test_rmse", []):
        print(f"{row['model']:4s} {row['augmentation']:7s} median {row['median_diff']:+.2f}  "
              f"better {row['better']:2d} / worse {row['worse']:2d}  p_holm {row['p_holm']:.3g}")
    print("phase 3 check:", summary["phase3"])


if __name__ == "__main__":
    main()
