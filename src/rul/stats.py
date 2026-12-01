"""Comparing several models over several datasets (Demšar, 2006; Benavoli et al., 2016).

Each *block* (here: subset x seed) gives one score per model. The models are
ranked inside every block; the Friedman test asks whether the average ranks
differ at all, and pairwise Wilcoxon signed-rank tests with Holm's correction
say which pairs differ. The critical-difference diagram draws the average ranks
and joins models that are not significantly different.

Used for the model ranking of RQ1 (paper section 4), the augmentation tests of
RQ4 (appendix A, Holm correction) and the N-CMAPSS ranking of RQ6 (appendix C).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


def average_ranks(scores: pd.DataFrame, lower_is_better: bool = True) -> pd.Series:
    """`scores`: one row per block, one column per model. Rank 1 = best; ties share the mean rank."""
    s = scores if lower_is_better else -scores
    return s.rank(axis=1, method="average").mean().sort_values()


def friedman(scores: pd.DataFrame) -> dict:
    """Friedman test that all models have the same average rank (one row per block, one column per model)."""
    stat, p = stats.friedmanchisquare(*(scores[c].to_numpy() for c in scores.columns))
    return {"statistic": float(stat), "p_value": float(p),
            "n_blocks": len(scores), "n_models": scores.shape[1]}


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    # The i-th smallest p-value (0-based) is multiplied by (m - i); the running
    # maximum enforces that adjusted p-values never decrease along the sorted order.
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def pairwise_wilcoxon(scores: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Wilcoxon signed-rank test for every pair of models, Holm-corrected.

    `median_diff` is the median over blocks of (a - b): negative means a scores lower.
    """
    rows = []
    for a, b in combinations(scores.columns, 2):
        d = scores[a] - scores[b]
        # scipy's wilcoxon fails when every difference is zero; identical models get p = 1.
        # zero_method="pratt" keeps zero differences in the ranking instead of dropping them.
        p = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d, zero_method="pratt").pvalue)
        rows.append({"a": a, "b": b, "median_diff": float(d.median()), "a_wins": int((d < 0).sum()),
                     "b_wins": int((d > 0).sum()), "p_value": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_value)
    out["significant"] = out.p_holm < alpha
    return out


def cliques(ranks: pd.Series, pairwise: pd.DataFrame) -> list[list[str]]:
    """Maximal runs of models, in rank order, whose members are pairwise not significantly different."""
    names = list(ranks.index)
    sig = {frozenset((r.a, r.b)) for r in pairwise.itertuples() if r.significant}
    runs = []
    for i in range(len(names)):
        j = i
        # Extend the run while the next model differs significantly from none of its members.
        while j + 1 < len(names) and not any(frozenset((m, names[j + 1])) in sig for m in names[i:j + 1]):
            j += 1
        if j > i:
            runs.append(names[i:j + 1])
    # keep only runs not contained in an earlier, longer one
    return [r for n, r in enumerate(runs) if not any(set(r) <= set(q) for q in runs[:n])]


def plot_critical_difference(ranks: pd.Series, groups: list[list[str]], ax=None, title: str | None = None):
    """Average ranks on an axis (best on the left); a bar joins models that do not differ.

    `ranks` comes from `average_ranks`, `groups` from `cliques`. The better half of
    the models is labelled on the left, the rest on the right. Returns the axis.
    """
    # Imported here so that the API and tests do not need matplotlib.
    import matplotlib.pyplot as plt

    k = len(ranks)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 1.0 + 0.25 * k))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(-0.5 * ((k + 1) // 2) - 0.3, 1.2)
    ax.hlines(0.6, 1, k, color="black", lw=1)
    for r in range(1, k + 1):
        ax.vlines(r, 0.6, 0.8, color="black", lw=1)
        ax.text(r, 0.95, str(r), ha="center", va="bottom", fontsize=9)
    half = (k + 1) // 2
    for i, (name, r) in enumerate(ranks.items()):
        left = i < half
        y = -0.5 * (i if left else k - 1 - i) - 0.2
        x_text = 0.6 if left else k + 0.4
        ax.plot([r, r, x_text], [0.6, y, y], color="black", lw=0.8)
        ax.text(x_text, y, f"{name} ({r:.2f})" if left else f"({r:.2f}) {name}",
                ha="right" if left else "left", va="center", fontsize=9,
                transform=ax.transData, clip_on=False)
    for g, members in enumerate(groups):
        lo, hi = ranks[members].min(), ranks[members].max()
        y = 0.35 - 0.18 * g
        ax.hlines(y, lo - 0.03, hi + 0.03, color="black", lw=3)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)
    return ax
