import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from test_pipeline import fleet

import rul.augment
import rul.benchmark
from rul.augment import (
    AUGMENTATIONS,
    GB_COPIES,
    JITTER_SCALE,
    MIXUP_ALPHA,
    OFFSET_SCALE,
    augment_offline,
    fitter,
    make_augment,
    measure_variation,
)
from rul.benchmark import make_split, run_model
from rul.models import predict_cnn, train_cnn, window_features
from rul.pipeline import WindowSet


def windows_with_known_variation(n_units=200, life=60, window=30, noise=0.3, level=2.0, seed=0):
    """Flat engines: a level per engine and sensor, plus white noise."""
    rng = np.random.default_rng(seed)
    xs, units, cycles = [], [], []
    for u in range(n_units):
        series = rng.normal(0, level, (1, 3)) + rng.normal(0, noise, (life, 3))
        for end in range(window, life + 1):
            xs.append(series[end - window:end])
            units.append(u)
            cycles.append(end)
    n = len(xs)
    return WindowSet(np.zeros((n, 1)), np.stack(xs).astype(np.float32), np.asarray(units), np.asarray(cycles),
                     np.zeros(n), np.zeros(n), np.ones(n))


def test_measure_variation_recovers_noise_and_level():
    var = measure_variation(windows_with_known_variation())
    assert np.allclose(var.noise_std, 0.3, rtol=0.05)
    assert np.allclose(var.level_std, 2.0, rtol=0.2)


@pytest.fixture
def batch():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, (4000, 30, 3)).astype(np.float32)
    y = rng.uniform(0, 125, 4000).astype(np.float32)
    var = measure_variation(windows_with_known_variation(n_units=50))
    return x, y, var


def test_jitter_adds_white_noise_of_the_chosen_size(batch):
    x, y, var = batch
    xa, ya = make_augment("jitter", var, seed=0)(x, y)
    assert xa.dtype == np.float32 and ya is y
    assert np.allclose((xa - x).std(axis=(0, 1)), JITTER_SCALE * var.noise_std, rtol=0.05)


def test_offset_is_constant_within_each_window(batch):
    x, y, var = batch
    xa, ya = make_augment("offset", var, seed=0)(x, y)
    shift = xa - x
    assert np.allclose(shift, shift[:, :1, :], atol=1e-5) and ya is y
    assert np.allclose(shift[:, 0].std(axis=0), OFFSET_SCALE * var.level_std, rtol=0.1)


def test_mixup_mixes_windows_and_targets_with_the_same_weight(batch):
    x, y, var = batch
    xa, ya = make_augment("mixup", var, seed=0)(x, y)
    assert xa.shape == x.shape and ya.dtype == y.dtype
    rng = np.random.default_rng(0)                                  # same draws as the augmentation
    lam = rng.beta(MIXUP_ALPHA, MIXUP_ALPHA, size=len(x))
    j = rng.permutation(len(x))
    assert np.allclose(ya, lam * y + (1 - lam) * y[j], atol=1e-3)
    assert np.allclose(xa, lam[:, None, None] * x + (1 - lam[:, None, None]) * x[j], atol=1e-5)
    assert np.mean((lam < 0.1) | (lam > 0.9)) > 0.5                # Beta(0.2, 0.2): mostly near one parent


def test_none_and_unknown_augmentations(batch):
    _, _, var = batch
    assert make_augment("none", var, 0) is None
    with pytest.raises(ValueError):
        make_augment("rotate", var, 0)
    assert AUGMENTATIONS[0] == "none"


def test_augment_offline_keeps_the_originals_first(batch):
    x, y, var = batch
    xa, ya = augment_offline(x[:10], y[:10], make_augment("jitter", var, 0))
    assert len(xa) == (GB_COPIES + 1) * 10
    assert np.array_equal(xa[:10], x[:10]) and not np.allclose(xa[10:20], x[:10])
    assert np.array_equal(ya[10:20], y[:10])


def test_fit_network_applies_the_augmentation_to_training_batches_only():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (300, 30, 2)).astype(np.float32)
    y = (50 + 20 * X[:, -5:, 0].mean(axis=1)).astype(np.float32)
    seen = []

    def augment(xb, yb):
        seen.append(len(xb))
        return xb + 0.01, yb

    model, hist = train_cnn(X[:200], y[:200], X[200:], y[200:], epochs=2, batch_size=64, augment=augment)
    assert sum(seen) == 2 * 200                                     # every training window, every epoch
    assert len(hist) == 2 and predict_cnn(model, X[200:]).shape == (100,)


@pytest.fixture(scope="module")
def split_and_truth():
    train = fleet(n_units=15, min_life=50, max_life=90)
    test = fleet(n_units=6, seed=1, min_life=20, max_life=40)
    return make_split(train, test, "FD002", seed=0), np.full(6, 30.0)


def test_default_features_are_the_window_summaries(split_and_truth):
    """The GB path recomputes features from augmented windows; that must match the pipeline."""
    split, _ = split_and_truth
    tr = split.train["default"]
    assert np.allclose(tr.X, window_features(tr.windows))


def test_gb_without_augmentation_is_the_phase3_model(split_and_truth, monkeypatch):
    def small(seed=0):
        return HistGradientBoostingRegressor(max_iter=30, learning_rate=0.2, random_state=seed)

    monkeypatch.setattr(rul.augment, "make_baseline", small)
    monkeypatch.setattr(rul.benchmark, "make_baseline", small)
    split, y = split_and_truth
    var = measure_variation(split.train["all"])
    a = run_model("GB", split, y, seed=0)
    b = run_model("GB", split, y, seed=0, fit=fitter("GB", "none", var))
    assert a["pred"] == b["pred"]
    for kind in AUGMENTATIONS[1:]:
        res = run_model("GB", split, y, seed=0, fit=fitter("GB", kind, var))
        assert len(res["pred"]) == 6 and all(0 <= p <= 125 for p in res["pred"])
