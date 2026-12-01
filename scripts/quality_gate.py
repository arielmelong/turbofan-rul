"""Quality gate: fail (exit code 1) if a trained model is worse than allowed.

The limits live in quality_gate.json so that changing them is a visible,
reviewed commit. CI runs this after training, so a change that makes the
model worse cannot be merged unnoticed.

Usage:
    python scripts/quality_gate.py --subset FD001 --models baseline cnn
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # project root: defaults work from any directory


def check(metrics: dict, limits: dict, models: list[str]) -> list[str]:
    """Return a list of human-readable failures (empty list = gate passed)."""
    failures = []
    for model in models:
        test = metrics[model]["test"]
        # Limits are named "<metric>_max" (e.g. rmse_max) and are upper bounds on test metrics.
        for key, limit in limits.get(model, {}).items():
            metric = key.removesuffix("_max")
            value = test[metric]
            if value > limit:
                failures.append(f"{model}: test {metric} {value:.2f} > allowed {limit}")
    return failures


def main() -> None:
    """Read reports/metrics_<subset>.json (written by `rul.train`), compare, exit 1 on failure."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subset", default="FD001")
    p.add_argument("--models", nargs="+", default=["baseline", "cnn"])
    p.add_argument("--reports", type=Path, default=ROOT / "reports")
    p.add_argument("--limits", type=Path, default=ROOT / "quality_gate.json")
    a = p.parse_args()

    metrics = json.loads((a.reports / f"metrics_{a.subset}.json").read_text())
    limits = json.loads(a.limits.read_text())[a.subset]
    failures = check(metrics, limits, a.models)
    for model in a.models:
        t = metrics[model]["test"]
        print(f"{a.subset} {model:8s} RMSE {t['rmse']:.2f}  NASA score {t['nasa_score']:.0f}")
    if failures:
        print("QUALITY GATE FAILED")
        for f in failures:
            print("  " + f)
        sys.exit(1)
    print("quality gate passed")


if __name__ == "__main__":
    main()
