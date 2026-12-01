"""Plot predicted against true RUL for every test engine (reports/predictions_*.csv).

Draws the v1.0 figure of the README (gradient boosting and 1D CNN on one subset,
engines sorted by true RUL) from the CSV written by `rul.train`.

Usage:
    python scripts/plot_results.py [FD001]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

# Non-interactive backend, set before pyplot is imported: works on CI without a display.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]  # project root: defaults work from any directory


def main(subset: str = "FD001", reports: Path = ROOT / "reports") -> None:
    """Write reports/predictions_<subset>.png; the dashed line marks the training cap of 125 cycles."""
    df =pd.read_csv(reports / f"predictions_{subset}.csv").sort_values("true_rul").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    x = range(len(df))
    ax.plot(x, df.true_rul, color="#222", lw=2, label="true RUL")
    ax.scatter(x, df.baseline, s=14, color="#1f4e9c", label="gradient boosting", zorder=3)
    ax.scatter(x, df.cnn, s=14, color="#e07b1a", marker="^", label="1D CNN", zorder=3)
    ax.axhline(125, color="#999", ls="--", lw=0.8)
    ax.text(1, 127, "cap: 125 cycles", fontsize=8, color="#666")
    ax.set_xlabel("test engines, sorted by true RUL")
    ax.set_ylabel("remaining useful life (cycles)")
    ax.set_title(f"C-MAPSS {subset}: prediction at the last recorded cycle of each test engine", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(reports / f"predictions_{subset}.png", dpi=130)


if __name__ == "__main__":
    main(*sys.argv[1:2])
