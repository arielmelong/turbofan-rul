"""Build the browser demo as a static site: the page plus precomputed answers.

Every official test engine of FD001 to FD004 is replayed through the served
model with the code of `POST /predict` (`rul.demo`), after each recorded cycle.
The answers are written to `data/<subset>.json`, and `demo.html` is copied as
`index.html` with a tag that makes it read those files instead of the API. The
site needs no server: it is what `scripts/deploy_space.py --static` publishes.

Usage:
    python scripts/build_static_demo.py --out site                # all four subsets
    python scripts/build_static_demo.py --out site --subsets FD004  # one subset (resumable)
"""

from __future__ import annotations

import argparse
import json
import time
from importlib.resources import files
from pathlib import Path

from rul import api, demo

ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
# demo.html looks for this tag: when present it reads data/<subset>.json instead of calling the API.
STATIC_TAG = '<meta name="demo-data" content="data">'
# One letter per cycle keeps the JSON small (a string instead of a list of words).
REC_CODE = {"ok": "o", "plan": "p", "replace": "r"}


def subset_answers(subset: str) -> dict:
    """Answers of the served model after every recorded cycle of every test engine."""
    test, true_rul = demo.test_engines(subset)
    engines = {}
    for unit in sorted(test.unit.unique()):
        t = demo._trajectory.__wrapped__(subset, int(unit))     # not cached: each engine is built once
        # true_rul is stored at the last cycle only; the page derives the earlier values.
        engines[str(unit)] = {"true_rul": float(true_rul[unit - 1]),
                              **{k: t[k] for k in ("rul", "lower", "upper", "decision_bound")},
                              "recommendation": "".join(REC_CODE[r] for r in t["recommendation"])}
    return {"subset": subset, "model": t["model"], "level": t["level"], "lead_time": t["lead_time"],
            "rul_cap": t["rul_cap"], "engines": engines}


def page() -> str:
    """demo.html with STATIC_TAG inserted after the viewport tag (the anchor must exist)."""
    html = (files("rul") / "static" / "demo.html").read_text(encoding="utf-8")
    anchor = '<meta name="viewport" content="width=device-width, initial-scale=1">'
    # Fail loudly if the page changed: a silent no-op would publish a page that calls a missing API.
    assert anchor in html
    return html.replace(anchor, f"{anchor}\n{STATIC_TAG}")


def build(out: Path, subsets=SUBSETS, models: Path = ROOT / "models", data: Path = ROOT / "data" / "raw",
          log=print) -> None:
    """Write out/data/<subset>.json for each subset not built yet, then out/index.html.

    `models` holds the served artifacts (one directory per subset), `data` the raw C-MAPSS files.
    """
    # Point the API and the demo at the given directories (module-level settings).
    # Other subsets are served from siblings of MODEL_DIR, so any subset works here.
    api.MODEL_DIR = models / subsets[0]
    demo.DATA_DIR = data
    (out / "data").mkdir(parents=True, exist_ok=True)
    for subset in subsets:
        path = out / "data" / f"{subset}.json"
        # Resumable: a subset whose file already exists is skipped.
        if path.exists():
            continue
        t0 = time.time()
        answers = subset_answers(subset)
        # Write then rename, so an interrupted run never leaves a truncated .json that would be skipped.
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(answers, separators=(",", ":")), encoding="utf-8")
        tmp.replace(path)
        log(f"{subset}: {len(answers['engines'])} engines, {path.stat().st_size / 1e6:.1f} MB "
            f"({time.time() - t0:.0f} s)")
    (out / "index.html").write_text(page(), encoding="utf-8", newline="\n")


def main() -> None:
    """Command-line entry point (see the module docstring for usage)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--subsets", nargs="+", default=list(SUBSETS), choices=SUBSETS)
    a = p.parse_args()
    build(a.out, tuple(a.subsets))


if __name__ == "__main__":
    main()
