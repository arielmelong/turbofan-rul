"""Phase 2: grouped 5-fold cross-validation on all four subsets, and an ablation of
the candidate features from the data analysis (notebook 04).

Each candidate is switched on alone against the default (v1.0 features plus
per-regime standardisation), with the gradient-boosting model. Configurations
are compared on out-of-fold predictions with a paired bootstrap over engines.
The test set is not used.

Adoption rule, fixed before running: a feature is adopted when its 95 %
interval for the change in validation RMSE lies entirely below zero. For the cap,
the candidate with the lowest validation RMSE is kept if it beats 125 by that rule.
The adopted features are stored per subset in `rul.pipeline.SELECTED` and run as
the configuration "selected"; `--seed` with `--no-oof` checks that the gain holds
for other fold assignments.

Usage:
    python scripts/cv_study.py --threads 4
    python scripts/cv_study.py --configs selected
    python scripts/cv_study.py --configs default selected --seed 1 --no-oof --out-dir reports/cv/seed1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from rul.cv import MAX_EVAL_RUL, cross_val_predict, validation_metrics
from rul.data import read_split
from rul.metrics import cluster_bootstrap_rmse
from rul.pipeline import SELECTED, FeatureConfig, count_regimes

ROOT = Path(__file__).resolve().parents[1]  # project root: defaults work from any directory

CONFIGS = {
    "default": FeatureConfig(),
    "cap100": FeatureConfig(cap=100),
    "cap150": FeatureConfig(cap=150),
    "baseline": FeatureConfig(baseline_cycles=10),
    "no_s6": FeatureConfig(drop=("s_6",)),
    "weighting": FeatureConfig(weighting=True),
    "age": FeatureConfig(age=True),
    "regime_history": FeatureConfig(regime_history=True),       # only for subsets with several regimes
}


def main() -> None:
    """Run every requested configuration per subset; write OOF predictions and reports/cv/cv_study.json.

    Paper section 3 (feature selection). Results are appended per subset, so the study can be
    resumed or extended with new configurations without recomputing the old ones.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subsets", nargs="+", default=["FD001", "FD002", "FD003", "FD004"])
    p.add_argument("--configs", nargs="+", default=[*CONFIGS, "selected"])
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "cv")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--no-oof", action="store_true", help="do not write the out-of-fold predictions")
    p.add_argument("--threads", type=int, default=None,
                   help="limit BLAS/OpenMP threads (4 is fastest on a 4-core laptop)")
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = a.out_dir / "cv_study.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary["_protocol"] = {"folds": 5, "grouped_by": "engine", "seed": a.seed,
                            "model": "HistGradientBoosting", "max_eval_rul": MAX_EVAL_RUL, "n_boot": a.n_boot,
                            "configs": {k: v.to_dict() for k, v in CONFIGS.items()},
                            "selected": {k: v.to_dict() for k, v in SELECTED.items()}}

    # threadpool_limits(None) leaves the thread count unchanged.
    with threadpool_limits(a.threads):
        for subset in a.subsets:
            train = read_split(a.data_dir / f"train_{subset}.txt")
            # One OOF file per subset, one pred_<config> column per configuration, all on the same rows.
            oof_path = a.out_dir / f"oof_{subset}.csv.gz"
            oof = pd.read_csv(oof_path) if oof_path.exists() and not a.no_oof else None
            for name in a.configs:
                if name == "regime_history" and count_regimes(train) == 1:
                    continue
                cfg = SELECTED[subset] if name == "selected" else CONFIGS[name]
                # E.g. "selected" on FD001 equals "default": reuse its predictions instead of refitting.
                same =[k for k, v in CONFIGS.items() if v == cfg and oof is not None and f"pred_{k}" in oof]
                t0 = time.time()
                if same:                                     # identical configuration already run: reuse it
                    res = oof[["unit", "cycle"]].assign(pred=oof[f"pred_{same[0]}"])
                else:
                    res = cross_val_predict(train, cfg, seed=a.seed)
                if oof is None:
                    oof = res[["fold", "unit", "cycle", "rul"]].copy()
                # Paired comparison needs the same windows in the same order in every column.
                assert np.array_equal(oof[["unit", "cycle"]].to_numpy(), res[["unit", "cycle"]].to_numpy())
                oof[f"pred_{name}"] = res["pred"].round(3)
                if not a.no_oof:
                    oof.to_csv(oof_path, index=False)
                print(f"{subset} {name:15s} {time.time() - t0:6.0f}s  "
                      f"val RMSE {validation_metrics(oof, f'pred_{name}')['rmse']:.2f}", flush=True)
            summary[subset] = summarise(oof, a.n_boot, a.seed)
            summary_path.write_text(json.dumps(summary, indent=2), newline="\n")
    print_table(summary)


def summarise(oof: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """Metrics per configuration, and the paired difference to the default with a bootstrap over engines."""
    names = [c.removeprefix("pred_") for c in oof.columns if c.startswith("pred_")]
    m = oof.rul <= MAX_EVAL_RUL
    sub = oof[m]
    out = {}
    for name in names:
        # Engines are resampled (groups=unit), not windows; same seed for every configuration,
        # so all differences are computed on the same resampled engines.
        res = cluster_bootstrap_rmse(sub.rul, sub["pred_default"], sub[f"pred_{name}"], groups=sub.unit,
                                     n_boot=n_boot, seed=seed)
        out[name] = {**validation_metrics(oof, f"pred_{name}"), "vs_default": res["diff"]}
        if name == "default":
            out[name]["rmse_ci95"] = [res["ci_low"], res["ci_high"]]
    return out


def print_table(summary: dict) -> None:
    """Console table: RMSE per configuration and its change against the default, flagged by the rule."""
    for subset, res in summary.items():
        # Keys starting with "_" hold metadata (the protocol), not a subset.
        if subset.startswith("_"):
            continue
        print(f"\n{subset}  (validation RMSE on windows with true RUL <= {MAX_EVAL_RUL}; "
              "change vs default, 95 % CI)")
        for name, r in res.items():
            d = r["vs_default"]
            flag = "  better" if d["ci_high"] < 0 else ("  worse" if d["ci_low"] > 0 else "")
            print(f"  {name:15s} RMSE {r['rmse']:6.2f}  near failure {r['rmse_near']:5.2f}  "
                  f"late {r['late_share_30']:4.0%}   change {d['diff']:+.2f} "
                  f"[{d['ci_low']:+.2f}, {d['ci_high']:+.2f}]{flag}")


if __name__ == "__main__":
    main()
