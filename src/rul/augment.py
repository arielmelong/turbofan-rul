"""RQ4: does data augmentation help RUL regression, for classical and for deep models?

Three augmentations of the standardised sensor windows, each motivated by a
measured property of the data (notebook 04) and fixed before any run:

* ``jitter`` - Gaussian noise with half the cycle-to-cycle noise of each sensor.
  The noise is close to white (lag-1 autocorrelation -0.03), so its level is
  measured from first differences: std(diff) / sqrt(2).
* ``offset`` - one constant shift per window and sensor, with half the
  engine-to-engine spread of the healthy level (std over engines of the mean of
  their first 30 cycles). Engines start at different levels (56-63 % of the
  healthy-phase variance lies between engines); the shift imitates a new engine.
* ``mixup`` - convex combination of two windows and of their targets
  (Zhang et al., 2018), lambda ~ Beta(0.2, 0.2).

Both noise levels are measured on the training engines of each split only.

How each model family uses them:

* networks: every mini-batch is augmented, with fresh randomness at every epoch
  (`rul.models.fit_network(augment=...)`); early stopping uses clean validation windows;
* gradient boosting: offline, the training windows plus `GB_COPIES` augmented copies,
  summarised by `window_features` afterwards. With every 3rd window kept, the
  augmented set has about as many rows as the full set of windows, so the
  `GB-all-windows` control of Phase 3 tells what as many *real* windows give.

The protocol is that of Phase 3 (`rul.benchmark`): same 80 / 20 split by engine,
same seeds, same thinning; the official test set is scored once per run.

Paper appendix A. Driven by ``scripts/augmentation_study.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd

from rul.benchmark import Split
from rul.models import make_baseline, predict_cnn, train_cnn, window_features
from rul.pipeline import WindowSet

AUGMENTATIONS = ("none", "jitter", "offset", "mixup")
JITTER_SCALE = 0.5          # x the measured cycle-to-cycle noise
OFFSET_SCALE = 0.5          # x the measured engine-to-engine spread of the healthy level
MIXUP_ALPHA = 0.2
GB_COPIES = 2
HEALTHY_CYCLES = 30         # the first window of each engine (cycles 1-30)

Augment = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class Variation:
    """Natural variation of each sensor in the standardised training windows."""

    noise_std: np.ndarray   # cycle to cycle
    level_std: np.ndarray   # engine to engine, healthy level


def measure_variation(ws: WindowSet) -> Variation:
    """Measure both noise levels on training windows (all windows, not thinned)."""
    w = ws.windows.astype(np.float64)
    # For white noise of variance s², a first difference has variance 2 s²; differencing
    # also removes the slow degradation trend, which would otherwise count as noise.
    diffs = np.diff(w, axis=1).reshape(-1, w.shape[2])
    noise = diffs.std(axis=0) / np.sqrt(2)
    # idxmin returns positions in ws (Series index 0..n-1), not cycles.
    first = pd.Series(ws.cycle).groupby(ws.unit).idxmin().to_numpy()   # window ending at cycle 30
    level = w[first].mean(axis=1).std(axis=0, ddof=1)
    return Variation(noise.astype(np.float32), level.astype(np.float32))


def make_augment(kind: str, variation: Variation, seed: int) -> Augment | None:
    """Return `augment(x, y) -> (x, y)` for windows x (n, window, sensors), or None for "none".

    The closure keeps one random generator, so every call (every mini-batch or
    offline copy) draws fresh noise while the whole run stays reproducible from `seed`.
    """
    if kind not in AUGMENTATIONS:
        raise ValueError(f"unknown augmentation {kind!r}; choose from {AUGMENTATIONS}")
    if kind == "none":
        return None
    rng = np.random.default_rng(seed)

    if kind == "jitter":
        sd = JITTER_SCALE * variation.noise_std

        def augment(x, y):
            """Independent noise on every cycle and sensor; the target is unchanged."""
            return (x + rng.normal(size=x.shape) * sd).astype(np.float32), y
    elif kind == "offset":
        sd = OFFSET_SCALE * variation.level_std

        def augment(x, y):
            """One shift per window and sensor (broadcast over the time axis); the target is unchanged."""
            return (x + rng.normal(size=(len(x), 1, x.shape[2])) * sd).astype(np.float32), y
    else:
        def augment(x, y):
            """Mixup: each window is blended with a random partner from the same batch, targets alike."""
            lam = rng.beta(MIXUP_ALPHA, MIXUP_ALPHA, size=len(x))
            j = rng.permutation(len(x))
            xm = lam[:, None, None] * x + (1 - lam[:, None, None]) * x[j]
            return xm.astype(np.float32), (lam * y + (1 - lam) * y[j]).astype(np.asarray(y).dtype)
    return augment


def augment_offline(x: np.ndarray, y: np.ndarray, augment: Augment,
                    copies: int = GB_COPIES) -> tuple[np.ndarray, np.ndarray]:
    """The original windows followed by `copies` augmented copies."""
    xs, ys = [x], [y]
    for _ in range(copies):
        xa, ya = augment(x, y)
        xs.append(xa)
        ys.append(ya)
    return np.concatenate(xs), np.concatenate(ys)


# ---------------------------------------------------------------- models
def fit_gb(split: Split, seed: int, kind: str, variation: Variation) -> Callable:
    """Gradient boosting on the v1.0 window summaries (the same information as the networks)."""
    tr = split.train["default"]
    X, y = tr.X, tr.target
    augment = make_augment(kind, variation, seed)
    if augment is not None:
        # Augment the raw windows, then summarise: the noise must pass through the
        # same feature extraction as real data.
        windows, y = augment_offline(tr.windows, tr.target, augment)
        X = window_features(windows)
    model = make_baseline(seed).fit(X, y)
    return lambda part: model.predict(getattr(split, part)["default"].X)


def fit_cnn(split: Split, seed: int, kind: str, variation: Variation) -> Callable:
    """The 1D CNN of Phase 3, trained on augmented mini-batches."""
    tr, va = split.train["default"], split.val["default"]
    model, _ = train_cnn(tr.windows, tr.target.astype(np.float32), va.windows, va.target.astype(np.float32),
                         epochs=100, seed=seed, augment=make_augment(kind, variation, seed))
    return lambda part: predict_cnn(model, getattr(split, part)["default"].windows)


MODELS: dict[str, Callable] = {"GB": fit_gb, "CNN": fit_cnn}


def fitter(model: str, kind: str, variation: Variation) -> Callable:
    """`fit(split, seed)` for `rul.benchmark.run_model`."""
    return partial(MODELS[model], kind=kind, variation=variation)
