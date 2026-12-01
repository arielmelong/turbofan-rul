import numpy as np
import pytest
import torch
from test_pipeline import fleet

from rul.benchmark import _every_nth_window, make_split, run_model
from rul.models import InceptionTimeRegressor, fit_network, predict_cnn


@pytest.fixture(scope="module")
def split_and_truth():
    train = fleet(n_units=15, min_life=50, max_life=90)
    test = fleet(n_units=6, seed=1, min_life=20, max_life=40)        # truncated histories
    test_rul = np.full(6, 30.0)
    return make_split(train, test, "FD002", seed=0), test_rul


def test_split_holds_out_whole_engines(split_and_truth):
    split, _ = split_and_truth
    tr, va = split.train["default"], split.val["default"]
    assert not set(tr.unit) & set(va.unit)
    assert len(set(va.unit)) == 3                                   # 20 % of 15 engines
    assert split.test["selected"].X.shape[1] > split.test["default"].X.shape[1]   # baseline + age
    full = split.train["all"]
    assert len(tr.X) < len(full.X) and set(tr.unit) == set(full.unit)
    assert np.isin(full.rul[full.rul == 0], tr.rul).all()            # the window at failure is kept


def test_run_model_reports_val_and_test(split_and_truth):
    split, y = split_and_truth
    res = run_model("GB", split, y, seed=0)
    assert len(res["pred"]) == 6 and all(0 <= p <= 125 for p in res["pred"])
    assert set(res["test"]) == {"rmse", "rmse_capped", "nasa_score", "late_share_30"}
    assert res["val"]["n_windows"] > 0


def test_every_nth_window_keeps_the_last_window_of_each_engine():
    unit = np.repeat([1, 2], [7, 3])
    keep = _every_nth_window(unit, 3)
    assert keep.tolist() == [True, False, False, True, False, False, True, False, False, True]


def test_inception_time_learns_a_trend():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (600, 30, 4)).astype(np.float32)
    y = (50 + 20 * X[:, -5:, 0].mean(axis=1)).astype(np.float32)
    torch.manual_seed(0)
    model = InceptionTimeRegressor(4, window=30, filters=8, depth=3)
    model, hist = fit_network(model, X[:500], y[:500], X[500:], y[500:], epochs=30, patience=10)
    pred = predict_cnn(model, X[500:])
    assert pred.shape == (100,)
    assert np.sqrt(np.mean((pred - y[500:]) ** 2)) < np.std(y[500:])


def test_aeon_models_run(split_and_truth):
    pytest.importorskip("aeon")
    split, y = split_and_truth
    for name in ("MiniRocket", "DrCIF"):
        assert len(run_model(name, split, y, seed=0)["pred"]) == 6
