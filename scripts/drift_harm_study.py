"""RQ5: does a drift alarm announce a real loss of accuracy or of interval coverage?

The protocol is fixed in docs/PROJECT.md and the scenarios are in `rul.shifts`. Each
(subset, seed) is written to `reports/drift_harm/runs/<subset>_seed<k>.npz` and `.json` as soon
as it finishes, so an interrupted run resumes where it stopped and subsets can run in parallel
processes. `--report` only reads those files and writes:

* summary.json       - settings, rates per scenario, hypotheses H5a to H5c, the API decision
* scenarios.csv      - one row per subset and scenario
* alarm_vs_harm.png  - alarm rate against harm rate, one point per scenario

The test set is not used.

Usage:
    python scripts/drift_harm_study.py --subsets FD001 FD003 --threads 1
    python scripts/drift_harm_study.py --report
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

# Non-interactive backend before pyplot is imported (runs headless, in parallel processes).
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from rul.data import load_subset  # noqa: E402
from rul.shifts import (  # noqa: E402
    BATCH_ENGINES,
    EARLY_LIFE,
    HARM_TAIL,
    N_BATCHES,
    N_FOLDS,
    OFFSETS,
    OTHER_FLEET,
    SPREAD,
    fold_batches,
    run_seed,
)

ROOT = Path(__file__).resolve().parents[1]  # project root: defaults work from any directory
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
FAULTS = ("offset", "spread")
MAX_FALSE_ALARM = 0.03          # API decision for FD002/FD004
# Thresholds of the pre-registered hypotheses (docs/PROJECT.md):
# H5a: early-life engines raise alarms (>= 20 % of batches) without harm (<= 10 %);
# H5b: some sensor fault harms >= 50 % of batches while alarming in < 50 % (a miss);
# H5c: across sensors, the drift score ranks harm poorly (Spearman rho < 0.5).
EARLY_MIN_ALARM, EARLY_MAX_HARM = 0.2, 0.1       # H5a
MISS_MIN_HARM, MISS_MAX_ALARM = 0.5, 0.5         # H5b
MAX_RANK_RHO = 0.5                               # H5c


def main() -> None:
    """Run the missing (subset, seed) pairs, then build the report (paper appendix B)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subsets", nargs="+", default=SUBSETS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--sensors", nargs="+", default=None,
                   help="only shift these sensors (smoke runs); default: every sensor the model uses")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "drift_harm")
    p.add_argument("--threads", type=int, default=None, help="BLAS/OpenMP threads")
    p.add_argument("--report", action="store_true", help="only summarise the saved runs")
    a = p.parse_args()
    (a.out_dir / "runs").mkdir(parents=True, exist_ok=True)
    if not a.report:
        with threadpool_limits(a.threads):
            run_all(a)
    report(a.out_dir)


def run_path(out_dir: Path, subset: str, seed: int) -> Path:
    """Path stem of one run; the .npz holds per-engine scores and bin counts, the .json the metadata."""
    return out_dir / "runs" / f"{subset}_seed{seed}"


def run_all(a) -> None:
    """Score every scenario for each requested subset and seed not saved yet."""
    for subset in a.subsets:
        train = load_subset(a.data_dir, subset)[0]
        other = load_subset(a.data_dir, OTHER_FLEET[subset])[0]
        for seed in a.seeds:
            path = run_path(a.out_dir, subset, seed)
            if path.with_suffix(".json").exists():
                print(f"{subset} seed {seed}: done, skipped", flush=True)
                continue
            t0 = time.time()
            table, counts, meta = run_seed(subset, train, other, seed, a.sensors,
                                           log=lambda m: print(m, flush=True))
            np.savez_compressed(path.with_suffix(".npz"), **{f"counts_{k}": c for k, c in enumerate(counts)},
                                **{c: table[c].to_numpy() for c in table.columns})
            meta["seconds"] = round(time.time() - t0, 1)
            # the json is written last: it marks the run as complete
            path.with_suffix(".json").write_text(json.dumps(meta, indent=1), newline="\n")
            print(f"{subset} seed {seed}: saved ({meta['seconds']:.0f} s)", flush=True)


def load_batches(out_dir: Path) -> pd.DataFrame:
    """Rebuild the batches of every saved run (one row per batch and scenario) from per-engine scores."""
    parts = []
    for meta_path in sorted((out_dir / "runs").glob("*.json")):
        meta = json.loads(meta_path.read_text())
        npz = np.load(meta_path.with_suffix(".npz"))
        table = pd.DataFrame({c: npz[c] for c in npz.files if not c.startswith("counts_")})
        for fold in meta["folds"]:
            k = fold["fold"]
            rows = table[table.fold == k].reset_index(drop=True)
            parts.append(fold_batches(rows, npz[f"counts_{k}"], fold, meta["seed"]).assign(
                subset=meta["subset"], seed=meta["seed"]))
    if not parts:
        raise SystemExit(f"no runs in {out_dir / 'runs'}")
    return pd.concat(parts, ignore_index=True)


def rates(g: pd.DataFrame) -> dict:
    """Alarm and harm rates (pooled and range over seeds) and median batch metrics of one scenario."""
    per_seed = g.groupby("seed")[["alarm", "harm"]].mean()
    return {
        "alarm_rate": g.alarm.mean(), "harm_rate": g.harm.mean(),
        "harm_rmse_rate": g.harm_rmse.mean(), "harm_coverage_rate": g.harm_coverage.mean(),
        "alarm_rate_seed_min": per_seed.alarm.min(), "alarm_rate_seed_max": per_seed.alarm.max(),
        "harm_rate_seed_min": per_seed.harm.min(), "harm_rate_seed_max": per_seed.harm.max(),
        "score_median": g.score.median(), "rmse_median": g.rmse.median(),
        "rmse_ratio_median": g.rmse_ratio.median(), "coverage_median": g.coverage.median(),
        "coverage_change_median": g.coverage_change.median(), "bias_median": g.bias.median(),
        "batches": len(g)}


def scenario_table(b: pd.DataFrame) -> pd.DataFrame:
    """One row per subset and scenario with its `rates`."""
    rows = []
    for (subset, scenario), g in b.groupby(["subset", "scenario"], sort=False):
        first = g.iloc[0]
        rows.append({"subset": subset, "scenario": scenario, "kind": first.kind,
                     "sensor": first.sensor, "size": first["size"], **rates(g)})
    return pd.DataFrame(rows)


def seeds_meeting(g: pd.DataFrame, condition) -> int:
    """Number of seeds whose alarm and harm rates satisfy `condition(alarm, harm)`."""
    per_seed = g.groupby("seed")[["alarm", "harm"]].mean()
    return int(sum(condition(r.alarm, r.harm) for r in per_seed.itertuples()))


def hypotheses(b: pd.DataFrame, table: pd.DataFrame) -> dict:
    """Verdict on H5a-H5c per subset.

    H5a and H5b hold only if they hold on the pooled rates *and* in at least 80 % of the
    seeds, so one lucky seed cannot carry them. H5c is decided on the pooled medians.
    """
    out = {}
    for subset, bs in b.groupby("subset"):
        n_seeds = bs.seed.nunique()
        need = math.ceil(0.8 * n_seeds)                  # 4 of 5 seeds
        t = table[table.subset == subset].set_index("scenario")

        def early_ok(alarm, harm):
            """H5a condition: frequent alarms, rare harm."""
            return alarm >= EARLY_MIN_ALARM and harm <= EARLY_MAX_HARM

        early = bs[bs.kind == "early life"]
        n_early = seeds_meeting(early, early_ok)
        h5a = {"alarm_rate": t.loc["early life", "alarm_rate"], "harm_rate": t.loc["early life", "harm_rate"],
               "seeds_meeting": n_early, "seeds": n_seeds}
        h5a["holds"] = bool(early_ok(h5a["alarm_rate"], h5a["harm_rate"]) and n_early >= need)

        def miss_ok(alarm, harm):
            """H5b condition: frequent harm, infrequent alarms (the monitor misses it)."""
            return harm >= MISS_MIN_HARM and alarm < MISS_MAX_ALARM

        misses = []
        for scenario, g in bs[bs.kind.isin(FAULTS)].groupby("scenario"):
            r = t.loc[scenario]
            n_ok = seeds_meeting(g, miss_ok)
            if miss_ok(r.alarm_rate, r.harm_rate) and n_ok >= need:
                misses.append({"scenario": scenario, "alarm_rate": r.alarm_rate, "harm_rate": r.harm_rate,
                               "rmse_ratio_median": r.rmse_ratio_median, "seeds_meeting": n_ok})
        h5b = {"holds": bool(misses), "scenarios": sorted(misses, key=lambda m: -m["harm_rate"])}

        # H5c: across sensors shifted by the same amount, does a higher drift score go
        # with a larger loss of accuracy? Decided on the 1-std offset.
        h5c = {}
        for size in OFFSETS:
            per_sensor = t[(t.kind == "offset") & (t["size"] == size)]
            if len(per_sensor) >= 3:
                rho, p = stats.spearmanr(per_sensor.score_median, per_sensor.rmse_ratio_median)
                h5c[f"{size:g}"] = {"rho": float(rho), "p": float(p), "sensors": len(per_sensor)}
        if "1" in h5c:
            h5c["holds"] = bool(h5c["1"]["rho"] < MAX_RANK_RHO)
        out[subset] = {"H5a": h5a, "H5b": h5b, "H5c": h5c}
    return out


def confusion(b: pd.DataFrame) -> dict:
    """Alarm against harm over the batches of the given scenarios (each scenario has the same weight)."""
    harm, alarm = b.harm.to_numpy(), b.alarm.to_numpy()
    return {"batches": len(b), "harm_rate": harm.mean(), "alarm_rate": alarm.mean(),
            "alarm_given_harm": alarm[harm].mean() if harm.any() else None,
            "alarm_given_no_harm": alarm[~harm].mean() if (~harm).any() else None,
            "harm_given_alarm": harm[alarm].mean() if alarm.any() else None,
            "harm_given_no_alarm": harm[~alarm].mean() if (~alarm).any() else None}


def plot(table: pd.DataFrame, path: Path) -> None:
    """Alarm rate against harm rate, one point per scenario, one panel per subset.

    Points on the diagonal would mean an alarm tracks harm; above it, alarms without harm.
    """
    subsets = list(dict.fromkeys(table.subset))
    fig, axes = plt.subplots(1, len(subsets), figsize=(3.6 * len(subsets), 3.8), squeeze=False)
    style = {"none": ("k", "o"), "early life": ("tab:green", "D"), "other fleet": ("tab:purple", "s"),
             "spread": ("tab:orange", "^")}
    offset_colours = dict(zip(OFFSETS, ("#9ecae1", "#4292c6", "#08519c"), strict=True))
    for ax, subset in zip(axes[0], subsets, strict=True):
        t = table[table.subset == subset]
        ax.plot([0, 1], [0, 1], color="0.8", lw=1, zorder=0)
        for size, colour in offset_colours.items():
            g = t[(t.kind == "offset") & (t["size"] == size)]
            ax.scatter(g.harm_rate, g.alarm_rate, s=22, color=colour, label=f"offset +{size:g} std")
        for kind, (colour, marker) in style.items():
            g = t[t.kind == kind]
            label = f"spread x{SPREAD:g}" if kind == "spread" else kind
            ax.scatter(g.harm_rate, g.alarm_rate, s=34, color=colour, marker=marker, label=label)
        ax.set(title=subset, xlabel="batches harmed", xlim=(-0.03, 1.03), ylim=(-0.03, 1.03))
        ax.set_aspect("equal")
    axes[0][0].set_ylabel("batches with a drift alarm")
    axes[0][-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def report(out_dir: Path) -> None:
    """Write summary.json, scenarios.csv and alarm_vs_harm.png, and print the verdicts."""
    b = load_batches(out_dir)
    table = scenario_table(b)
    hyp = hypotheses(b, table)
    pooled = {}
    for subset, bs in b.groupby("subset"):
        pooled[subset] = {"all shifts": confusion(bs[bs.kind != "none"]),
                          "sensor faults": confusion(bs[bs.kind.isin(FAULTS)])}
    # The monitor is served on FD002/FD004 only if its false-alarm rate on unshifted batches is low.
    false_alarm = table[table.kind == "none"].set_index("subset").alarm_rate
    api ={s: {"false_alarm_rate": float(false_alarm[s]), "serve": bool(false_alarm[s] <= MAX_FALSE_ALARM)}
           for s in ("FD002", "FD004") if s in false_alarm}
    summary = {
        "settings": {"folds": N_FOLDS, "batches_per_fold": N_BATCHES, "engines_per_batch": BATCH_ENGINES,
                     "harm_tail": HARM_TAIL, "offsets": OFFSETS, "spread": SPREAD, "early_life": EARLY_LIFE,
                     "other_fleet": OTHER_FLEET, "seeds": sorted(b.seed.unique().tolist()),
                     "max_false_alarm": MAX_FALSE_ALARM},
        "hypotheses": hyp, "pooled": pooled, "api_decision": api,
        "scenarios": json.loads(table.to_json(orient="records")),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), newline="\n")
    table.round(4).to_csv(out_dir / "scenarios.csv", index=False, lineterminator="\n")
    plot(table, out_dir / "alarm_vs_harm.png")

    for subset in table.subset.unique():
        t = table[table.subset == subset]
        print(f"\n{subset}  scenario                        alarm   harm  RMSE ratio  coverage change")
        for r in t[~t.kind.isin(FAULTS)].itertuples():
            print(f"  {r.scenario:32s} {r.alarm_rate:6.1%} {r.harm_rate:6.1%}  {r.rmse_ratio_median:9.3f}"
                  f"  {100 * r.coverage_change_median:+8.1f}")
        for kind in FAULTS:
            for size, g in t[t.kind == kind].groupby("size"):
                print(f"  {kind} {size:g}: alarm {g.alarm_rate.min():.0%}-{g.alarm_rate.max():.0%}, "
                      f"harm {g.harm_rate.min():.0%}-{g.harm_rate.max():.0%} over {len(g)} sensors")
        h = hyp[subset]
        print(f"  H5a {h['H5a']['holds']}  H5b {h['H5b']['holds']} ({len(h['H5b']['scenarios'])} scenarios)"
              f"  H5c {h['H5c'].get('holds')} (rho {h['H5c'].get('1', {}).get('rho', float('nan')):.2f})")
    print("API decision:", api)


if __name__ == "__main__":
    main()
