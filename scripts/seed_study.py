"""Repeat training with several seeds and report mean and standard deviation.

A single seed can make a neural network look better or worse than it is, so the
README reports the spread over five seeds.

Usage:
    python scripts/seed_study.py --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from rul.train import run

ROOT = Path(__file__).resolve().parents[1]  # project root: defaults work from any directory


def main() -> None:
    """Run `rul.train.run` per subset and seed; write the mean and std of each test metric."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subsets", nargs="+", default=["FD001", "FD003"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--out", type=Path, default=ROOT / "reports" / "seed_study.json")
    a = p.parse_args()

    summary = {}
    for subset in a.subsets:
        per_model: dict[str, list[dict]] = {"baseline": [], "cnn": []}
        for seed in a.seeds:
            # Each run writes its own report files; a temporary directory keeps the
            # official reports/metrics_*.json (seed 42) untouched.
            with tempfile.TemporaryDirectory() as tmp:
                res = run(subset, a.data_dir, Path(tmp), window=30, cap=125, epochs=100, seed=seed)
            for m in per_model:
                per_model[m].append(res[m]["test"])
            print(f"{subset} seed {seed}: baseline {res['baseline']['test']['rmse']:.2f}  "
                  f"cnn {res['cnn']['test']['rmse']:.2f}", flush=True)
        # np.std with its default ddof=0: the population std over the seeds run.
        summary[subset] = {
            m: {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))}
                for k in runs[0]}
            for m, runs in per_model.items()
        }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"seeds": a.seeds, "results": summary}, indent=2), newline="\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
