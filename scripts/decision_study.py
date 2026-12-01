"""Phase 5 (RQ3): does a maintenance policy that uses the interval cost less?

Protocol (docs/PROJECT.md, "Phase 5 protocol"), per subset and seed:

* the training engines (run to failure) are split into 5 folds by engine; each fold fits the
  Phase 2 pipeline and the point model on every 3rd window of the other folds and predicts
  every window of its engines, from cycle 30 to failure;
* the CP-bins lower bound of a fold is calibrated on the windows (true RUL <= 150) of the
  other folds; tuned thresholds are chosen on the other folds, with their own intervals
  calibrated without the evaluated fold;
* each policy is simulated with a lead time and costed as a renewal-reward rate.

Usage:
    python scripts/decision_study.py               # predictions (resumable), simulation, report
    python scripts/decision_study.py --report      # simulation and report from saved predictions
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rul.benchmark import TRAIN_STRIDE, thin
from rul.cv import MAX_EVAL_RUL, engine_folds
from rul.data import load_subset
from rul.models import make_baseline
from rul.pipeline import SELECTED, FeaturePipeline
from rul.policy import (
    age_outcomes,
    cp_bins_halfwidth,
    first_crossing,
    normalised_cost,
    oracle_outcomes,
    outcomes,
    weibull_optimal_age,
)

ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
N_FOLDS = 5
LEADS = [10, 20]                                   # the first is the primary setting
RATIOS = [5, 7, 10, 14, 20, 30, 50, 70, 100]       # C_f / C_p
REPORT_RATIOS = [5, 10, 20, 50, 100]
MARGINS = np.arange(0, 81)                          # point policy: fire when prediction <= lead + m
# Interval policy: fire when the 1 - alpha CP-bins lower bound <= lead; tuned over this grid.
ALPHAS = np.array([0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01, 0.005])
UNTUNED_ALPHA = 0.1                                 # the Phase 4 interval
POLICIES = ["oracle", "age", "point", "point-tuned", "interval", "interval-tuned"]
COMPARISONS = [("interval-tuned", "point-tuned"), ("interval", "point"),
               ("interval-tuned", "age"), ("point-tuned", "age")]


# ---------------------------------------------------------------- out-of-fold predictions
def fit_oof(train: pd.DataFrame, subset: str, seed: int) -> pd.DataFrame:
    """Out-of-fold prediction for every window of every training engine (served recipe, 5 folds).

    Returns one row per window: seed, fold, unit, cycle, uncapped true rul, pred clipped to
    [0, cap]. Sorted by unit then cycle, the order `rul.policy.first_crossing` requires.
    """
    cfg = SELECTED[subset]
    parts = []
    for k, held in enumerate(engine_folds(train.unit.unique(), N_FOLDS, seed)):
        is_held = train.unit.isin(held)
        pipe = FeaturePipeline(cfg, seed).fit(train[~is_held])
        tr = thin(pipe.train_windows(train[~is_held]), TRAIN_STRIDE)
        va = pipe.train_windows(train[is_held])
        model = make_baseline(seed).fit(tr.X, tr.target, sample_weight=tr.weight if cfg.weighting else None)
        parts.append(pd.DataFrame({"seed": seed, "fold": k, "unit": va.unit, "cycle": va.cycle,
                                   "rul": va.rul, "pred": np.clip(model.predict(va.X), 0, cfg.cap)}))
    return pd.concat(parts, ignore_index=True).sort_values(["unit", "cycle"], ignore_index=True)


def oof_path(out_dir: Path, subset: str, seed: int) -> Path:
    """File of the saved out-of-fold predictions of one subset and seed."""
    return out_dir / f"oof_{subset}_seed{seed}.csv.gz"


def fit_all(a) -> None:
    """Compute and save the out-of-fold predictions that are missing (the slow, resumable part)."""
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        for subset in a.subsets:
            path = oof_path(a.out_dir, subset, seed)
            if path.exists():
                continue
            t0 = time.time()
            oof = fit_oof(load_subset(a.data_dir, subset)[0], subset, seed)
            oof.to_csv(path, index=False, float_format="%.3f", lineterminator="\n")
            print(f"{subset} seed {seed}: {oof.unit.nunique()} engines, {len(oof)} windows "
                  f"({time.time() - t0:.0f} s)", flush=True)


# ---------------------------------------------------------------- simulation
class Fold:
    """Windows of one fold, and the decision cycles of every interval level and point margin."""

    def __init__(self, df: pd.DataFrame, k: int, cal_folds: list[int], cap: int, lead: int):
        """Fold `k` of `df` (one seed's out-of-fold predictions), calibrated on `cal_folds` only.

        Cross-conformal: the scores come from other folds' windows, so an engine never
        calibrates its own interval. Decision cycles are computed for every alpha and
        margin at once; tuning then only picks a row.
        """
        own, cal = df[df.fold == k], df[df.fold.isin(cal_folds) & (df.rul <= MAX_EVAL_RUL)]
        cal_score = np.abs(np.minimum(cal.rul.to_numpy(), cap) - cal.pred.to_numpy())
        unit, cycle, pred = own.unit.to_numpy(), own.cycle.to_numpy(), own.pred.to_numpy()
        self.q = cp_bins_halfwidth(pred, cal.pred.to_numpy(), cal_score, ALPHAS)       # (A, n)
        lower = np.clip(pred - self.q, 0, cap)
        self.units = np.unique(unit)
        # Failure cycle of each engine: any window's cycle plus its true RUL gives the same value.
        self.life = (own.cycle + own.rul).groupby(own.unit).first().to_numpy(float)
        self.fire_interval = first_crossing(unit, cycle, lower, [lead])[:, 0, :]        # (A, E)
        self.fire_point = first_crossing(unit, cycle, pred, lead + MARGINS)[0]           # (M, E)
        self.own, self.pred, self.cap = own, pred, cap


def simulate_seed(df: pd.DataFrame, cap: int, lead: int) -> dict:
    """Outcomes of every policy for every engine and cost ratio, and the tuned parameters."""
    folds = sorted(df.fold.unique())
    units = np.sort(df.unit.unique())
    pos = {u: i for i, u in enumerate(units)}
    R, E = len(RATIOS), len(units)
    failed = {p: np.zeros((R, E), bool) for p in POLICIES}
    used = {p: np.zeros((R, E)) for p in POLICIES}
    life = np.zeros(E)
    params = {"margin": [], "alpha": [], "age": []}
    # Row of the untuned 90 % interval in the ALPHAS grid.
    a0 = int(np.flatnonzero(np.isclose(ALPHAS, UNTUNED_ALPHA))[0])
    cover = {"n": 0, "inside": 0, "below": 0, "q_near": []}

    for k in folds:
        others = [f for f in folds if f != k]
        f = Fold(df, k, others, cap, lead)
        idx = np.array([pos[u] for u in f.units])
        life[idx] = f.life

        # coverage check of the untuned interval, windows with true RUL <= 150
        y = np.minimum(f.own.rul.to_numpy(), cap)
        m = f.own.rul.to_numpy() <= MAX_EVAL_RUL
        lo, hi = np.clip(f.pred - f.q[a0], 0, cap), np.clip(f.pred + f.q[a0], 0, cap)
        cover["n"] += int(m.sum())
        cover["inside"] += int(((lo <= y) & (y <= hi))[m].sum())
        cover["below"] += int((y < lo)[m].sum())
        cover["q_near"].append(float(f.q[a0][f.pred < 50].mean()))

        # tuning engines: the other folds, their intervals calibrated without fold k
        # (nested: fold k's engines influence neither the tuned alpha / margin / age nor
        # the intervals used to tune them, so the evaluation on fold k is out of sample)
        tune = [Fold(df, k2, [g for g in others if g != k2], cap, lead) for k2 in others]
        t_life = np.concatenate([t.life for t in tune])
        int_out = outcomes(np.concatenate([t.fire_interval for t in tune], axis=1), t_life, lead)
        pt_out = outcomes(np.concatenate([t.fire_point for t in tune], axis=1), t_life, lead)

        def put(policy, r, out, idx=idx):
            """Store the (failed, used) outcome of fold k's engines for one policy and cost ratio."""
            failed[policy][r, idx], used[policy][r, idx] = out

        for r, ratio in enumerate(RATIOS):
            # Each policy parameter minimises the cost rate on the tuning engines, per cost ratio.
            a_best = int(np.argmin(normalised_cost(*int_out, t_life, ratio)))
            m_best = int(np.argmin(normalised_cost(*pt_out, t_life, ratio)))
            age = weibull_optimal_age(t_life, ratio)
            params["alpha"].append((ratio, float(ALPHAS[a_best])))
            params["margin"].append((ratio, int(MARGINS[m_best])))
            params["age"].append((ratio, age))
            put("interval-tuned", r, outcomes(f.fire_interval[a_best], f.life, lead))
            put("point-tuned", r, outcomes(f.fire_point[m_best], f.life, lead))
            put("age", r, age_outcomes(age, f.life))
            put("interval", r, outcomes(f.fire_interval[a0], f.life, lead))
            put("point", r, outcomes(f.fire_point[0], f.life, lead))
            put("oracle", r, oracle_outcomes(f.life))
    return {"failed": failed, "used": used, "life": life, "params": params, "cover": cover}


# ---------------------------------------------------------------- statistics and report
def _costs(failed, used, life, w):
    """Cost of each bootstrap weight row; failed/used (S, R, E), w (B, E) -> (B, R).

    Same formula as `rul.policy.normalised_cost`, with engine weights: a bootstrap
    resample is a vector of how many times each engine was drawn, so every
    resample is a matrix product instead of a loop. Seeds (S) are pooled.
    """
    ratios = np.asarray(RATIOS, float)[None, :, None]
    cost_e = np.where(failed, ratios, 1.0).sum(axis=0)                  # (R, E)
    used_e = used.sum(axis=0)
    return (w @ cost_e.T) / (w @ used_e.T) * ((w @ life) / w.sum(axis=1))[:, None]


def summarise(sims: list[dict], n_boot: int, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Cost per policy and ratio with engine-bootstrap 95 % intervals, paired comparisons, tuned values.

    `sims` holds one `simulate_seed` result per seed, all on the same engines. The same
    bootstrap weights serve every policy, so the differences in COMPARISONS are paired.
    """
    life = sims[0]["life"]
    E = len(life)
    rng = np.random.default_rng(seed)
    # (n_boot, E) draw counts per engine; a row of ones is the original sample.
    w = np.stack([np.bincount(rng.integers(0, E, E), minlength=E) for _ in range(n_boot)]).astype(float)
    ones = np.ones((1, E))
    stack = {p: (np.stack([s["failed"][p] for s in sims]), np.stack([s["used"][p] for s in sims]))
             for p in POLICIES}
    point, boot, rows = {}, {}, []
    for p in POLICIES:
        fl, us = stack[p]
        point[p], boot[p] = _costs(fl, us, life, ones)[0], _costs(fl, us, life, w)
        for r, ratio in enumerate(RATIOS):
            rows.append({"ratio": ratio, "policy": p, "cost": point[p][r],
                         "cost_lo": np.quantile(boot[p][:, r], 0.025),
                         "cost_hi": np.quantile(boot[p][:, r], 0.975),
                         "failure_rate": float(fl[:, r].mean()),
                         "wasted_cycles": float((life - us[:, r]).mean())})
    comps = {}
    for p1, p2 in COMPARISONS:
        d, db = point[p1] - point[p2], boot[p1] - boot[p2]
        comps[f"{p1} - {p2}"] = {str(ratio): {"diff": float(d[r]),
                                              "ci": [float(np.quantile(db[:, r], 0.025)),
                                                     float(np.quantile(db[:, r], 0.975))]}
                                 for r, ratio in enumerate(RATIOS) if ratio in REPORT_RATIOS}
    params = {}
    for name in ("margin", "alpha", "age"):
        vals = pd.DataFrame([v for s in sims for v in s["params"][name]], columns=["ratio", name])
        params[name] = vals.groupby("ratio")[name].median().to_dict()
    cov = {"coverage": sum(s["cover"]["inside"] for s in sims) / sum(s["cover"]["n"] for s in sims),
           "below": sum(s["cover"]["below"] for s in sims) / sum(s["cover"]["n"] for s in sims),
           "halfwidth_pred_below_50": float(np.mean([q for s in sims for q in s["cover"]["q_near"]]))}
    return pd.DataFrame(rows), {"comparisons": comps, "tuned_median": params, "interval_check": cov,
                                "n_engines": int(E), "mean_life": float(life.mean())}


def report(a) -> None:
    """Simulate every policy from the saved predictions; write costs.csv, summary.json, cost_curves.png."""
    import matplotlib.pyplot as plt

    tables, summary = [], {"leads": LEADS, "ratios": RATIOS, "alphas": ALPHAS.tolist(),
                           "margins": [int(MARGINS[0]), int(MARGINS[-1])], "per_subset": {}}
    subsets = [s for s in a.subsets if any(oof_path(a.out_dir, s, x).exists() for x in a.seeds)]
    for s in subsets:
        dfs = [pd.read_csv(oof_path(a.out_dir, s, x)) for x in a.seeds if oof_path(a.out_dir, s, x).exists()]
        summary["per_subset"][s] = {"seeds": [int(d.seed.iloc[0]) for d in dfs]}
        for lead in LEADS:
            t0 = time.time()
            sims = [simulate_seed(d, SELECTED[s].cap, lead) for d in dfs]
            table, summ = summarise(sims, a.n_boot)
            tables.append(table.assign(subset=s, lead=lead))
            summary["per_subset"][s][f"lead_{lead}"] = summ
            print(f"{s} lead {lead}: simulated in {time.time() - t0:.0f} s, interval check "
                  f"{summ['interval_check']['coverage']:.1%} covered, "
                  f"{summ['interval_check']['below']:.1%} below", flush=True)
    df = pd.concat(tables, ignore_index=True)[["subset", "lead", "ratio", "policy", "cost", "cost_lo",
                                               "cost_hi", "failure_rate", "wasted_cycles"]]
    df.to_csv(a.out_dir / "costs.csv", index=False, float_format="%.4f", lineterminator="\n")
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), newline="\n")

    # Figure: cost curves, primary lead time.
    lead = LEADS[0]
    styles = {"oracle": ("k", ":"), "age": ("C7", "-"), "point": ("C1", "--"), "point-tuned": ("C1", "-"),
              "interval": ("C0", "--"), "interval-tuned": ("C0", "-")}
    fig, axes = plt.subplots(1, len(subsets), figsize=(3.4 * len(subsets), 3.3), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), subsets, strict=True):
        d = df[(df.subset == s) & (df.lead == lead)]
        for p in POLICIES:
            dp = d[d.policy == p]
            c, ls = styles[p]
            ax.plot(dp.ratio, dp.cost, color=c, ls=ls, lw=1.4, label=p)
            if p in ("age", "point-tuned", "interval-tuned"):
                ax.fill_between(dp.ratio, dp.cost_lo, dp.cost_hi, color=c, alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(REPORT_RATIOS, [str(r) for r in REPORT_RATIOS])
        ax.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
        ax.minorticks_off()
        ax.set_xlabel("failure cost / preventive cost")
        ax.set_title(s)
    np.atleast_1d(axes)[0].set_ylabel(f"cost per engine life (x C_p), lead {lead}")
    fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc="lower center",
               ncol=len(POLICIES), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(a.out_dir / "cost_curves.png", dpi=120)
    plt.close(fig)

    for s in subsets:
        for lead in LEADS:
            summ = summary["per_subset"][s][f"lead_{lead}"]
            d = df[(df.subset == s) & (df.lead == lead) & df.ratio.isin(REPORT_RATIOS)]
            q_near = summ["interval_check"]["halfwidth_pred_below_50"]
            print(f"\n{s} lead {lead} (mean life {summ['mean_life']:.0f}, "
                  f"half-width at alpha 0.1 below 50: {q_near:.1f})")
            print(d.pivot(index="policy", columns="ratio", values="cost").loc[POLICIES].round(2).to_string())
            for name, v in summ["comparisons"].items():
                cells = "  ".join(f"{r}: {x['diff']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"
                                  for r, x in v.items())
                print(f"  {name:28s} {cells}")
            print("  tuned (median):", {k: {r: round(x, 3) for r, x in v.items()}
                                        for k, v in summ["tuned_median"].items()})


def main() -> None:
    """Fit the missing out-of-fold predictions, then simulate and report (paper section 6)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subsets", nargs="+", default=SUBSETS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "decisions")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--report", action="store_true", help="only simulate and report from saved predictions")
    a = p.parse_args()
    if not a.report:
        fit_all(a)
    report(a)


if __name__ == "__main__":
    main()
