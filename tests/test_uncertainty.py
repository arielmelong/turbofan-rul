import numpy as np
import pytest

from rul.uncertainty import (
    absolute_scores,
    cqr_scores,
    cv_plus,
    cv_plus_binned,
    interval_metrics,
    rul_bins,
    winkler_score,
)


def _fold_setup(rng, n_cal=2000, n_new=2000, k=5, noise=None):
    """Exchangeable data, fold models with small fold-specific offsets."""
    noise = noise or (lambda n: rng.normal(0, 1, n))
    offset = rng.normal(0, 0.05, k)
    fold = rng.integers(0, k, n_cal)
    y_cal = noise(n_cal)
    scores = np.abs(y_cal - offset[fold])
    base_new = np.tile(offset, (n_new, 1))
    return scores, fold, base_new, noise(n_new)


def test_cv_plus_reaches_nominal_coverage():
    rng = np.random.default_rng(0)
    scores, fold, base, y_new = _fold_setup(rng)
    lo, hi = cv_plus(base, base, scores, fold, alpha=0.1)
    cov = np.mean((lo <= y_new) & (y_new <= hi))
    assert 0.87 <= cov <= 0.93
    assert np.allclose(hi - lo, 2 * np.quantile(scores, 0.9), atol=0.2)   # about +-1.645


def test_cv_plus_is_infinite_when_too_few_scores():
    lo, hi = cv_plus(np.zeros((3, 1)), np.zeros((3, 1)), np.array([1.0, 2.0]), np.zeros(2, int), alpha=0.1)
    assert np.isinf(lo).all() and np.isinf(hi).all()


def test_cv_plus_chunks_give_the_same_result(monkeypatch):
    import rul.uncertainty as U

    rng = np.random.default_rng(1)
    scores, fold, base, _ = _fold_setup(rng, n_new=600)
    full = cv_plus(base, base, scores, fold)
    monkeypatch.setattr(U, "CHUNK", 7)
    assert np.allclose(full, cv_plus(base, base, scores, fold))


def test_binned_calibration_follows_the_noise_level():
    # Noise grows with the predicted value: one global quantile over-covers the quiet bin and
    # under-covers the noisy one; per-bin calibration covers both.
    rng = np.random.default_rng(2)
    n, k = 6000, 5
    pred_cal, pred_new = rng.uniform(0, 150, n), rng.uniform(0, 150, n)
    sd = lambda p: np.where(p < 50, 1.0, 10.0)                                 # noqa: E731
    y_cal, y_new = pred_cal + rng.normal(0, sd(pred_cal)), pred_new + rng.normal(0, sd(pred_new))
    fold = rng.integers(0, k, n)
    scores = absolute_scores(y_cal, pred_cal)
    base = np.tile(pred_new[:, None], (1, k))
    quiet = pred_new < 50

    lo, hi = cv_plus(base, base, scores, fold)
    assert np.mean(((lo <= y_new) & (y_new <= hi))[quiet]) > 0.99

    lo, hi = cv_plus_binned(base, base, scores, fold, rul_bins(pred_cal), rul_bins(pred_new))
    inside = (lo <= y_new) & (y_new <= hi)
    assert 0.86 <= inside[quiet].mean() <= 0.94 and 0.86 <= inside[~quiet].mean() <= 0.94
    assert (hi - lo)[quiet].mean() < (hi - lo)[~quiet].mean() / 5


def test_cqr_corrects_a_too_narrow_quantile_band():
    rng = np.random.default_rng(3)
    n, k = 4000, 5
    y_cal, y_new = rng.normal(0, 1, n), rng.normal(0, 1, n)
    q_lo, q_hi = np.full(n, -0.5), np.full(n, 0.5)                          # covers only ~38 %
    fold = rng.integers(0, k, n)
    lo, hi = cv_plus(np.full((n, k), -0.5), np.full((n, k), 0.5), cqr_scores(y_cal, q_lo, q_hi), fold)
    assert 0.87 <= np.mean((lo <= y_new) & (y_new <= hi)) <= 0.93


def test_cqr_score_sign():
    assert cqr_scores(np.array([0.0, 2.0, -3.0]), np.full(3, -1.0), np.full(3, 1.0)).tolist() == [-1, 1, 2]


def test_winkler_and_metrics():
    y, lo, hi = np.array([5.0, 0.0, 20.0]), np.full(3, 2.0), np.full(3, 10.0)
    assert winkler_score(y, lo, hi, alpha=0.1).tolist() == [8, 8 + 20 * 2, 8 + 20 * 10]
    m = interval_metrics(y, lo, hi, alpha=0.1)
    assert m["coverage"] == pytest.approx(1 / 3) and m["below"] == pytest.approx(1 / 3)
    assert m["above"] == pytest.approx(1 / 3) and m["width"] == 8 and m["n"] == 3


def test_rul_bins():
    assert rul_bins(np.array([0, 49.9, 50, 99, 100, 125])).tolist() == [0, 0, 1, 1, 2, 2]
