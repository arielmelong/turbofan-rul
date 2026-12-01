"""How well does the drift monitor work on real C-MAPSS data?

Reference fleet: 55 FD001 training engines. Threshold calibrated on batches of
30 other FD001 training engines; the last 15 are kept unseen for evaluation.
The split is repeated with five seeds, because which engines land in which
group changes the results noticeably. Every scenario is scored on batches of
5 engines (all their cycles), 200 batches per scenario and seed:

* no drift       : 15 further FD001 training engines the monitor has never seen
* early life     : FD001 test engines (cut off before failure, so healthier on average)
* other fault    : FD003 training engines (fan degradation added, same operating condition)
* other operation: FD002 training engines (six operating conditions)
* sensor offset  : no-drift engines with one sensor shifted (calibration error)
* sensor spread  : no-drift engines with Gaussian noise added to one sensor until its spread is
                   2 or 3 times the reference fleet's (failing sensor). The added noise is scaled
                   by the sensor's total spread over the fleet (wear and engine differences
                   included), not by its cycle-to-cycle noise, which is much smaller.

Usage:
    python scripts/drift_study.py --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rul.data import Preprocessor, read_split
from rul.drift import DriftMonitor, engine_batches

ROOT = Path(__file__).resolve().parents[1]  # project root: defaults work from any directory

N_BATCHES, K = 200, 5


def alarm_stats(monitor: DriftMonitor, batches: list[pd.DataFrame]) -> dict:
    """Share of batches with an alarm, median score, and the sensor most often ranked first."""
    res =[monitor.check(b) for b in batches]
    top = pd.Series([r["drifted_sensors"][0] for r in res if r["drifted_sensors"]]).value_counts()
    return {"alarm_rate": float(np.mean([r["drift_detected"] for r in res])),
            "score_median": float(np.median([r["score"] for r in res])),
            "most_flagged": top.index[0] if len(top) else None}


def run_seed(a, seed: int) -> dict:
    """Build a monitor on one random engine split and measure its alarm rate in every scenario.

    `a` is the parsed command line (data dir, sensor, n_ref, n_cal). The monitor reads
    raw sensors, as the v1.0 monitor served for FD001.
    """
    fd1 = read_split(a.data_dir / "train_FD001.txt")
    # Only the list of non-constant sensors is used; the monitor reads raw (unscaled) values.
    feats = Preprocessor().fit(fd1).features
    # Three disjoint groups of engines: reference, calibration, unseen evaluation.
    units = np.random.default_rng(seed).permutation(fd1.unit.unique())
    ref_u, cal_u = units[:a.n_ref], units[a.n_ref:a.n_ref + a.n_cal]
    eval_u = units[a.n_ref + a.n_cal:]

    monitor = DriftMonitor().fit(fd1[fd1.unit.isin(ref_u)], feats)
    monitor.calibrate(engine_batches(fd1, cal_u, K, 300, seed=seed))
    # Total spread of the sensor over the reference fleet: the unit of the offset and spread scenarios.
    sigma = fd1[fd1.unit.isin(ref_u)][a.sensor].std()
    clean = engine_batches(fd1, eval_u, K, N_BATCHES, seed=seed + 1)

    def load(name):
        """Read one raw C-MAPSS file by name, e.g. "test_FD001"."""
        return read_split(a.data_dir / f"{name}.txt")

    test1, fd3, fd2 = load("test_FD001"), load("train_FD003"), load("train_FD002")
    scenarios = {
        "no drift (unseen FD001 engines)": clean,
        "early life (FD001 test engines)":
            engine_batches(test1, test1.unit.unique(), K, N_BATCHES, seed + 2),
        "other fault mode (FD003)": engine_batches(fd3, fd3.unit.unique(), K, N_BATCHES, seed + 3),
        "six operating conditions (FD002)": engine_batches(fd2, fd2.unit.unique(), K, N_BATCHES, seed + 4),
    }
    for d in (0.25, 0.5, 1.0, 2.0):
        scenarios[f"offset {a.sensor} +{d} std"] = [
            b.assign(**{a.sensor: b[a.sensor] + d * sigma}) for b in clean]
    # Sensor scenarios reuse the clean batches, so they differ from "no drift" only by the change.
    for f in (2.0, 3.0):
        # Noise of std sigma * sqrt(f² - 1) brings the total std from sigma to f * sigma.
        rng = np.random.default_rng(seed + 10)
        scenarios[f"spread {a.sensor} x{f:g}"] = [
            b.assign(**{a.sensor: b[a.sensor] + rng.normal(0, sigma * np.sqrt(f**2 - 1), len(b))})
            for b in clean]

    results = {name: alarm_stats(monitor, batches) for name, batches in scenarios.items()}
    out = {"setup": {"reference_engines": len(ref_u), "calibration_engines": len(cal_u),
                     "evaluation_engines": len(eval_u),
                     "engines_per_batch": K, "batches_per_scenario": N_BATCHES, "sensor": a.sensor,
                     "sensor_std": float(sigma), "threshold": monitor.threshold, **monitor.calibration},
           "scenarios": results}
    return out


def main() -> None:
    """Run all seeds, write reports/drift_study.json and print the alarm rate range per scenario."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--out", type=Path, default=ROOT / "reports" / "drift_study.json")
    p.add_argument("--sensor", default="s_11", help="sensor used for the offset and noise scenarios")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--n-ref", type=int, default=55)
    p.add_argument("--n-cal", type=int, default=30)
    a = p.parse_args()

    per_seed = {seed: run_seed(a, seed) for seed in a.seeds}
    names = list(next(iter(per_seed.values()))["scenarios"])
    summary = {}
    for n in names:
        rates = [per_seed[sd]["scenarios"][n]["alarm_rate"] for sd in a.seeds]
        summary[n] = {"alarm_rate_mean": float(np.mean(rates)), "alarm_rate_min": float(min(rates)),
                      "alarm_rate_max": float(max(rates))}
    out = {"seeds": a.seeds, "summary": summary,
           "per_seed": {str(k): v for k, v in per_seed.items()}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2), newline="\n")
    for n, r in summary.items():
        print(f"{n:36s} alarm rate {r['alarm_rate_mean']:6.1%}  "
              f"(range {r['alarm_rate_min']:.1%} to {r['alarm_rate_max']:.1%} over {len(a.seeds)} seeds)")


if __name__ == "__main__":
    main()
