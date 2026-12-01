"""Train and evaluate the v1.0 baseline and CNN on one C-MAPSS subset.

This is the v1.0 reference (README "Results", quality gate). The model served by
the API is built by `rul.serve`.

Usage:
    python -m rul.train --subset FD001
"""

# The docstring above is the --help text, so notes live in comments. This is the
# first version of the project (FD001/FD003, one operating condition): global
# standardisation (rul.data.Preprocessor), the v1.0 summary features, one 80/20
# split by engine, runs logged to MLflow. Its JSON report feeds the CI quality
# gate (scripts/quality_gate.py) and scripts/seed_study.py repeats it over seeds.

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlflow
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from rul.data import (
    DEFAULT_RUL_CAP,
    Preprocessor,
    add_train_rul,
    load_subset,
    make_last_windows,
    make_train_windows,
)
from rul.drift import build_monitor
from rul.metrics import late_share, mae, nasa_score, rmse, rmse_capped
from rul.models import make_baseline, predict_cnn, train_cnn, window_features


def evaluate(y_true, y_pred, cap: float = DEFAULT_RUL_CAP) -> dict:
    """Error metrics in cycles. `rmse` uses the raw true RUL, `rmse_capped` the clipped one."""
    # nasa_score_mean divides the summed score by the number of engines, so subsets of
    # different sizes can be compared.
    return {"rmse": rmse(y_true, y_pred), "rmse_capped": rmse_capped(y_true, y_pred, cap),
            "mae": mae(y_true, y_pred), "nasa_score": nasa_score(y_true, y_pred),
            "nasa_score_mean": nasa_score(y_true, y_pred) / len(y_true),
            "late_share_30": late_share(y_true, y_pred, horizon=30)}


def run(subset: str, data_dir: Path, out_dir: Path, window: int, cap: int,
        epochs: int, seed: int) -> dict:
    """Train gradient boosting and the 1D CNN on one subset, evaluate both, write the reports.

    `window` and `cap` are in cycles; `seed` fixes the validation split and the models.
    Writes reports/metrics_<subset>.json and reports/predictions_<subset>.csv under
    `out_dir` and returns the metrics dict. Test predictions are clipped to [0, cap].
    """
    train_df, test_df, test_rul = load_subset(data_dir, subset)
    train_df = add_train_rul(train_df, cap=cap)

    raw_train = train_df            # unscaled readings, as the API receives them

    # Validation split by engine, never by window: windows of one engine overlap.
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_rows, _ = next(split.split(train_df, groups=train_df.unit))
    fit_units = set(train_df.unit.iloc[tr_rows])

    # Scaling statistics come from the training engines only, not from the validation engines.
    pre = Preprocessor().fit(train_df[train_df.unit.isin(fit_units)])
    train_df, test_df = pre.transform(train_df), pre.transform(test_df)
    feats = pre.features

    X, y, units = make_train_windows(train_df, feats, window)
    X_test, _ = make_last_windows(test_df, feats, window)
    # Windows are assigned to train/validation through their engine id.
    is_tr = np.isin(units, list(fit_units))
    X_tr, y_tr, X_val, y_val = X[is_tr], y[is_tr], X[~is_tr], y[~is_tr]

    results: dict = {"subset": subset, "window": window, "rul_cap": cap, "seed": seed,
                     "n_features": len(feats), "features": feats,
                     "n_train_windows": int(len(X_tr)), "n_val_windows": int(len(X_val)),
                     "n_test_engines": int(len(X_test))}

    # ---------------- drift monitor (the same construction as the one served by rul.serve)
    monitor = build_monitor(raw_train, feats, seed)
    results["drift_monitor"] = {"threshold": monitor.threshold, **monitor.calibration}

    mlflow.set_experiment(f"turbofan-rul-{subset}")

    # ---------------- baseline
    with mlflow.start_run(run_name="hist-gradient-boosting"):
        t0 = time.time()
        base = make_baseline(seed).fit(window_features(X_tr), y_tr)
        fit_s = time.time() - t0
        val = evaluate(y_val, np.clip(base.predict(window_features(X_val)), 0, cap), cap)
        pred_b = np.clip(base.predict(window_features(X_test)), 0, cap)
        test = evaluate(test_rul, pred_b, cap)
        mlflow.log_params({"model": "HistGradientBoosting", "subset": subset,
                           "window": window, "rul_cap": cap, "seed": seed})
        mlflow.log_metrics({**{f"val_{k}": v for k, v in val.items()},
                            **{f"test_{k}": v for k, v in test.items()}, "fit_seconds": fit_s})
        results["baseline"] = {"val": val, "test": test, "fit_seconds": fit_s}

    # ---------------- CNN
    with mlflow.start_run(run_name="cnn-1d"):
        t0 = time.time()
        model, history = train_cnn(
            X_tr, y_tr, X_val, y_val, epochs=epochs, seed=seed,
            log=lambda e, tr, va: mlflow.log_metrics({"train_rmse": tr, "val_rmse_epoch": va}, step=e))
        fit_s = time.time() - t0
        val = evaluate(y_val, np.clip(predict_cnn(model, X_val), 0, cap), cap)
        pred_c = np.clip(predict_cnn(model, X_test), 0, cap)
        test = evaluate(test_rul, pred_c, cap)
        mlflow.log_params({"model": "CNN1D", "subset": subset, "window": window,
                           "rul_cap": cap, "seed": seed, "epochs_run": len(history)})
        mlflow.log_metrics({**{f"val_{k}": v for k, v in val.items()},
                            **{f"test_{k}": v for k, v in test.items()}, "fit_seconds": fit_s})
        results["cnn"] = {"val": val, "test": test, "fit_seconds": fit_s,
                          "epochs_run": len(history)}

    # The API serves the Phase 2-5 model built by rul.serve; this run only reports v1.0.
    # Selection rule of v1.0, on the validation engines, never on the test set.
    results["better_on_validation"] = min(("baseline", "cnn"), key=lambda m: results[m]["val"]["rmse"])

    report_dir = out_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"metrics_{subset}.json").write_text(json.dumps(results, indent=2), newline="\n")
    with open(report_dir / f"predictions_{subset}.csv", "w", newline="\n") as fh:
        np.savetxt(fh, np.column_stack([np.arange(1, len(test_rul) + 1), test_rul, pred_b, pred_c]),
                   delimiter=",", header="unit,true_rul,baseline,cnn", comments="", fmt="%.3f")
    return results


def main() -> None:
    """Command-line entry point (see the module docstring for usage)."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subset", default="FD001")
    p.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--out-dir", type=Path, default=Path("."))
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--cap", type=int, default=DEFAULT_RUL_CAP)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    res = run(a.subset, a.data_dir, a.out_dir, a.window, a.cap, a.epochs, a.seed)
    for name in ("baseline", "cnn"):
        t = res[name]["test"]
        print(f"{a.subset} {name:8s} test RMSE {t['rmse']:.2f} (capped truth {t['rmse_capped']:.2f})  "
              f"MAE {t['mae']:.2f}  NASA score {t['nasa_score']:.0f}")
    print(f"lower validation RMSE: {res['better_on_validation']}")


if __name__ == "__main__":
    main()
