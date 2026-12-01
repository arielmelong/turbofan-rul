"""Publish the browser demo, or the whole API, as a Hugging Face Space.

Two kinds of Space:

* `--static` (free): the demo page with answers precomputed by the served model
  (`scripts/build_static_demo.py`). No server; the card is
  `deploy/huggingface/README_static.md`.
* default, Docker (needs a paid Hugging Face plan since 2026): a copy of what the
  Docker image needs, i.e. the Dockerfile, the package, the served models
  (`make models`) and the data download script. The card
  `deploy/huggingface/README.md` tells Hugging Face to build the Dockerfile and
  open port 8000. No data file is uploaded: the image downloads the C-MAPSS test
  engines when it is built.

Usage:
    pip install -e ".[deploy]"
    hf auth login                                   # once, with a token that can write
    python scripts/deploy_space.py --static --space <user>/turbofan-rul
    python scripts/deploy_space.py --static --site site --space <user>/turbofan-rul   # prebuilt site
    python scripts/deploy_space.py --space <user>/turbofan-rul-api                    # Docker
    python scripts/deploy_space.py --dry-run [--static]   # stage the files only, print where
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "deploy" / "huggingface"
FILES = ["Dockerfile", "LICENSE", "pyproject.toml", "scripts/download_data.py"]
DIRS = ["src", "models"]
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info")


def check_models() -> None:
    """Stop with a clear message if the served artifacts of any subset are missing."""
    missing = [s for s in SUBSETS if not (ROOT / "models" / s / "config.json").exists()]
    if missing:
        raise SystemExit(f"served models missing for {', '.join(missing)}: run `make models`")


def stage_docker(target: Path) -> None:
    """Copy what the image needs into `target`."""
    check_models()
    for f in FILES:
        (target / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, target / f)
    for d in DIRS:
        shutil.copytree(ROOT / d, target / d, ignore=IGNORE)
    shutil.copy2(CARDS / "README.md", target / "README.md")


def stage_static(target: Path, site: Path | None) -> None:
    """The static site (built now unless `site` is given) and its card."""
    if site is None:
        import importlib.util

        check_models()
        # scripts/ is not a package, so the builder is loaded from its file path.
        path = ROOT / "scripts" / "build_static_demo.py"
        spec = importlib.util.spec_from_file_location("build_static_demo", path)
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        builder.build(target)
    else:
        missing = [s for s in SUBSETS if not (site / "data" / f"{s}.json").exists()]
        if missing or not (site / "index.html").exists():
            raise SystemExit(f"{site} is not a complete static build (missing: {missing or 'index.html'})")
        shutil.copy2(site / "index.html", target / "index.html")
        shutil.copytree(site / "data", target / "data", ignore=shutil.ignore_patterns("*.part"))
    shutil.copy2(CARDS / "README_static.md", target / "README.md")


def main() -> None:
    """Stage the files in a temporary directory, then create or update the Space and upload them."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--space", help="Space id, <user or organisation>/<name>")
    p.add_argument("--static", action="store_true", help="the free static demo instead of the Docker API")
    p.add_argument("--site", type=Path, help="with --static: a site already built by build_static_demo.py")
    p.add_argument("--dry-run", action="store_true", help="stage the files and stop")
    a = p.parse_args()
    if not a.dry_run and not a.space:
        p.error("--space is required unless --dry-run")
    if a.site and not a.static:
        p.error("--site needs --static")

    target = Path(tempfile.mkdtemp(prefix="rul-space-"))
    if a.static:
        stage_static(target, a.site)
    else:
        stage_docker(target)
    files = [q for q in target.rglob("*") if q.is_file()]
    print(f"staged {len(files)} files ({sum(q.stat().st_size for q in files) / 1e6:.1f} MB) in {target}")
    if a.dry_run:
        return

    # Imported only for a real upload: huggingface_hub is an optional dependency ([deploy]).
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(a.space, repo_type="space", space_sdk="static" if a.static else "docker", exist_ok=True)
    api.upload_folder(folder_path=target, repo_id=a.space, repo_type="space",
                      commit_message="Deploy turbofan-rul " + ("static demo" if a.static else "API and demo"))
    shutil.rmtree(target, ignore_errors=True)
    user, name = a.space.split("/")
    print(f"uploaded: https://huggingface.co/spaces/{a.space} (page: https://{user}-{name}.static.hf.space)"
          if a.static else f"uploaded; the build starts now: https://huggingface.co/spaces/{a.space}")


if __name__ == "__main__":
    main()
