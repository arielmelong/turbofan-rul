"""Download the C-MAPSS FD001 to FD004 files into data/raw.

The data set was published by the NASA Prognostics Center of Excellence
(Saxena et al., 2008). This script uses a public GitHub mirror and checks the
SHA-256 of every file so the results in the README can be reproduced exactly.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # project root: defaults work from any directory

MIRROR = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData"
FILES = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    "train_FD003.txt": "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
    "test_FD003.txt": "299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790",
    "RUL_FD003.txt": "df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb",
    "train_FD002.txt": "dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f",
    "test_FD002.txt": "de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02",
    "RUL_FD002.txt": "c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b",
    "train_FD004.txt": "27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218",
    "test_FD004.txt": "1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5",
    "RUL_FD004.txt": "196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1",
}


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file (the C-MAPSS files are small enough to read at once)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(name: str, sha: str, target: Path, mirror: str = MIRROR) -> None:
    """Download one file to a temporary name and keep it only if its checksum matches.

    An interrupted or corrupted download therefore never stays behind under the
    real name, and the next run simply tries again.
    """
    path = target / name
    if path.exists() and sha256(path) == sha:
        return
    path.unlink(missing_ok=True)                       # wrong content from an earlier run
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"downloading {name}")
    try:
        urllib.request.urlretrieve(f"{mirror}/{name}", tmp)
        if sha256(tmp) != sha:
            raise SystemExit(f"checksum mismatch for {name}: the mirror served different data")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main(target: Path = ROOT / "data" / "raw") -> None:
    """Fetch every file that is missing or has the wrong checksum; verified files are skipped."""
    target.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        fetch(name, sha, target)
    print(f"all files present and verified in {target}")


if __name__ == "__main__":
    main()
