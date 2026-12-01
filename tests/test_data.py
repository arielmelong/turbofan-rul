import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rul.data import ALL_COLS, SENSOR_COLS, Preprocessor, add_train_rul, make_last_windows, make_train_windows


def synthetic(n_units=3, length=40, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_units + 1):
        for c in range(1, length + u + 1):
            rows.append([u, c, 0.0, 0.0, 100.0] + list(rng.normal(size=len(SENSOR_COLS))))
    df = pd.DataFrame(rows, columns=ALL_COLS)
    df["s_1"] = 518.67  # constant sensor, must be dropped
    return df


def test_rul_counts_down_to_zero_and_is_capped():
    df = add_train_rul(synthetic(), cap=20)
    for _, g in df.groupby("unit"):
        assert g["rul"].iloc[-1] == 0
        assert g["rul"].max() == 20
        assert (np.diff(g["rul"].to_numpy()) <= 0).all()


def test_preprocessor_drops_constant_sensor_and_standardises():
    df = synthetic()
    pre = Preprocessor().fit(df)
    assert "s_1" not in pre.features
    out = pre.transform(df)
    assert np.allclose(out[pre.features].mean(), 0, atol=1e-6)


def test_preprocessor_roundtrip():
    pre = Preprocessor().fit(synthetic())
    again = Preprocessor.from_dict(pre.to_dict())
    assert again.features == pre.features and again.mean == pre.mean


def test_train_windows_shape_and_labels():
    df = add_train_rul(synthetic(n_units=2, length=40), cap=None)
    feats = SENSOR_COLS[1:]
    X, y, units = make_train_windows(df, feats, window=10)
    # unit 1 has 41 cycles -> 32 windows, unit 2 has 42 -> 33 windows
    assert X.shape == (65, 10, len(feats))
    assert y[0] == 31 and y[31] == 0
    assert set(units) == {1, 2}


def test_short_history_is_padded():
    df = synthetic(n_units=1, length=4)  # 5 cycles
    X, units = make_last_windows(df, SENSOR_COLS[1:], window=10)
    assert X.shape == (1, 10, len(SENSOR_COLS) - 1)
    assert np.allclose(X[0, 0], X[0, 5])  # padded rows repeat the first cycle


# ---------------------------------------------------------------- download
def test_download_keeps_only_verified_files(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import download_data

    served = {"good.txt": b"1 2 3\n", "bad.txt": b"tampered\n"}

    def fake_retrieve(url, dest):
        Path(dest).write_bytes(served[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(download_data.urllib.request, "urlretrieve", fake_retrieve)
    good_sha = hashlib.sha256(served["good.txt"]).hexdigest()
    (tmp_path / "good.txt").write_bytes(b"partial")                # left over from an interrupted run
    download_data.fetch("good.txt", good_sha, tmp_path)
    assert (tmp_path / "good.txt").read_bytes() == served["good.txt"]

    with pytest.raises(SystemExit):
        download_data.fetch("bad.txt", good_sha, tmp_path)
    assert not list(tmp_path.glob("bad.txt*"))                     # nothing corrupt stays behind
