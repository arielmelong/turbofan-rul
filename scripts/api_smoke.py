"""Send official test engines through the API and print what it answers.

A smoke test of the served artifacts (CI) and a demonstration of the response;
it measures nothing and selects nothing. The engines shown are spread evenly over
the range of true RUL, which is printed for reference.

Usage:
    RUL_MODEL_DIR=models/FD002 python scripts/api_smoke.py [--engines 8]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from rul import api
from rul.data import SETTING_COLS, load_subset


def main() -> None:
    """Post the full history of a few test engines to /predict and print the answers."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--engines", type=int, default=8)
    a = p.parse_args()

    # In-process client: exercises the real app and artifacts without starting a server.
    client = TestClient(api.app)
    health = client.get("/health").json()
    assert health["status"] == "ok", f"no model in {api.MODEL_DIR}: run `make models`"
    _, test, true_rul = load_subset(a.data_dir, health["subset"])
    # Evenly spaced positions in the engines sorted by true RUL, from nearly failed to young.
    order = np.argsort(true_rul, kind="stable")
    picks =order[np.linspace(0, len(order) - 1, a.engines).round().astype(int)] + 1   # unit ids

    print(f"{health['model']}, level {health['default_level']}, lead time 10 cycles")
    print(f"{'engine':>6} {'cycles':>6} {'true RUL':>8} {'RUL':>6} {'interval':>15} {'bound':>6}  "
          "recommendation")
    for unit in picks:
        df = test[test.unit == unit]
        cycles = [{"sensors": {k: float(v) for k, v in r.items() if k.startswith("s_")},
                   "settings": {k: float(r[k]) for k in SETTING_COLS}} for r in df.to_dict("records")]
        r = client.post("/predict", json={"cycles": cycles})
        assert r.status_code == 200, r.text
        b = r.json()
        # Invariants of every answer: interval clipped at 0 and containing the prediction.
        assert 0 <= b["lower"] <= b["rul"] <= b["upper"] and b["recommendation"] in ("ok", "plan", "replace")
        print(f"{unit:>6} {len(df):>6} {true_rul[unit - 1]:>8.0f} {b['rul']:>6.1f} "
              f"[{b['lower']:>5.1f}, {b['upper']:>5.1f}] {b['decision_bound']:>6.1f}  {b['recommendation']}")


if __name__ == "__main__":
    main()
