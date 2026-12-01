"""Test metrics with bootstrap confidence intervals, from reports/predictions_<subset>.csv.

The spread over training seeds (scripts/seed_study.py) shows how much a model
depends on its initialisation and validation split. It does not show how much
the result depends on *which* 100 test engines happen to be in the test set.
This script adds that second source of uncertainty: it resamples test engines
with replacement and reports 95 % intervals, plus a paired comparison of the
two models on the same resampled engines.

Usage:
    python scripts/evaluate_predictions.py --subset FD001
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import pandas as pd

from rul.data import DEFAULT_RUL_CAP
from rul.metrics import bootstrap_ci, late_share, mae, nasa_score, paired_bootstrap, rmse, rmse_capped

ROOT = Path(__file__).resolve().parents[1]  # project root: defaults work from any directory
MODELS = ("baseline", "cnn")


def evaluate(df: pd.DataFrame, cap: float = DEFAULT_RUL_CAP, n_boot: int = 5000, seed: int = 0) -> dict:
    """Point metrics, engine-bootstrap 95 % intervals and the paired CNN - baseline difference.

    `df` has one row per test engine with columns true_rul, baseline and cnn (cycles).
    Every interval uses the same `seed`, hence the same resampled engines.
    """
    y = df["true_rul"].to_numpy(float)
    capped = partial(rmse_capped, cap=cap)
    out: dict = {"n_engines": int(len(y)), "n_engines_above_cap": int((y > cap).sum()),
                 "n_engines_within_30": int((y < 30).sum()), "cap": cap, "n_boot": n_boot, "models": {}}
    for m in MODELS:
        p = df[m].to_numpy(float)
        out["models"][m] = {
            "rmse": rmse(y, p), "rmse_ci95": bootstrap_ci(y, p, rmse, n_boot, seed=seed),
            "rmse_capped": capped(y, p), "rmse_capped_ci95": bootstrap_ci(y, p, capped, n_boot, seed=seed),
            "mae": mae(y, p), "mae_ci95": bootstrap_ci(y, p, mae, n_boot, seed=seed),
            "nasa_score": nasa_score(y, p), "nasa_score_mean": nasa_score(y, p) / len(y),
            "late_share_30": late_share(y, p, horizon=30),
        }
    a, b = (df[m].to_numpy(float) for m in MODELS)
    out["cnn_minus_baseline"] = {
        "rmse": paired_bootstrap(y, a, b, rmse, n_boot, seed=seed),
        "rmse_capped": paired_bootstrap(y, a, b, capped, n_boot, seed=seed),
    }
    return out


def main() -> None:
    """Evaluate one subset, write reports/evaluation_<subset>.json and print a summary."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subset", default="FD001")
    p.add_argument("--reports", type=Path, default=ROOT / "reports")
    p.add_argument("--n-boot", type=int, default=5000)
    a = p.parse_args()

    res = evaluate(pd.read_csv(a.reports / f"predictions_{a.subset}.csv"), n_boot=a.n_boot)
    (a.reports / f"evaluation_{a.subset}.json").write_text(json.dumps(res, indent=2), newline="\n")

    print(f"{a.subset}: {res['n_engines']} test engines, {res['n_engines_above_cap']} above the cap, "
          f"{res['n_engines_within_30']} within 30 cycles of failure")
    for m, r in res["models"].items():
        lo, hi = r["rmse_ci95"]
        clo, chi = r["rmse_capped_ci95"]
        print(f"  {m:8s} RMSE {r['rmse']:5.2f} [{lo:.2f}, {hi:.2f}]   capped truth {r['rmse_capped']:5.2f} "
              f"[{clo:.2f}, {chi:.2f}]   late near failure {r['late_share_30']:.0%}")
    for metric, d in res["cnn_minus_baseline"].items():
        # Significant when the 95 % interval of the difference excludes zero.
        verdict ="significant" if d["ci_low"] > 0 or d["ci_high"] < 0 else "not significant"
        print(f"  CNN - baseline, {metric:11s} {d['diff']:+.2f} [{d['ci_low']:+.2f}, {d['ci_high']:+.2f}]  "
              f"({verdict} at 95 %)")


if __name__ == "__main__":
    main()
