"""Download N-CMAPSS (Arias Chao et al., 2021) and keep a compact copy in data/ncmapss.

NASA distributes the data set as one 15.8 GB archive that holds a second archive
with one HDF5 file per data set (DS01 to DS08). Stored whole and unpacked it
would need about 30 GB of disk. This script streams it instead:

* the outer archive is fetched with parallel HTTP range requests and inflated on
  the fly, so nothing but the current HDF5 file touches the disk;
* each HDF5 file is checked against the CRC-32 stored in the archive, reduced,
  written as Parquet, then deleted.

The reduction keeps every flight of every engine, sampled at 0.1 Hz (one second
in ten, counted from the start of each flight), as in the reference CNN of
Arias Chao et al. (2022). Columns:

    split ("dev" or "test"), unit, cycle, Fc (flight class), hs (health state),
    alt, Mach, TRA, T2 (flight conditions), the 14 measured sensors, RUL,
    and the 10 health parameters (theta, simulation truth, used for analysis only).

The virtual sensors (X_v) are dropped. DS08d is truncated in the archive and skipped
(`UNREADABLE`). One pass takes about 40 minutes at 6 MB/s.

Usage:
    python scripts/download_ncmapss.py                   # all data sets
    python scripts/download_ncmapss.py --until DS02      # stop after DS02
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import struct
import time
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = ("https://phm-datasets.s3.amazonaws.com/NASA/"
       "17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip")
OUTER_SIZE = 15_760_443_389     # Content-Length of the archive (last modified 18 September 2022)
CHUNK = 8 << 20                 # 8 MiB per HTTP range request
THREADS = 12
DOWNSAMPLE = 10                 # 1 Hz -> 0.1 Hz
AUX = ["unit", "cycle", "Fc", "hs"]
# DS08d-010.h5 in the archive is 32 bytes shorter than its HDF5 superblock says. The CRC-32
# stored in the archive matches these bytes, so the published file itself is truncated; its
# group table lies in the missing end and h5py cannot open it. It is skipped (RQ6 uses 9 data sets).
UNREADABLE = {"N-CMAPSS_DS08d-010"}


def _get(start: int, end: int, tries: int = 5) -> bytes:
    """Bytes [start, end) of the archive by one HTTP range request, with exponential back-off retries."""
    for k in range(tries):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end - 1}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            # A short read (dropped connection) counts as a failure and is retried.
            if len(data) == end - start:
                return data
        except OSError:
            pass
        time.sleep(2 ** k)
    raise SystemExit(f"download failed at bytes {start}-{end}")


def remote_bytes(start: int, end: int, threads: int = THREADS):
    """Bytes start..end of the archive, in order, fetched by parallel range requests."""
    offsets = range(start, end, CHUNK)
    with cf.ThreadPoolExecutor(threads) as ex:
        pending = {}
        it = iter(offsets)
        # Keep at most 2 x threads chunks in flight: enough to saturate the link,
        # bounded memory (about 200 MB at 8 MiB per chunk).
        for o in it:
            pending[o] = ex.submit(_get, o, min(o + CHUNK, end))
            if len(pending) >= 2 * threads:
                break
        # Yield strictly in order (the inflater needs a contiguous stream) and refill
        # the window by one request for every chunk consumed.
        for o in offsets:
            data = pending.pop(o).result()
            nxt = next(it, None)
            if nxt is not None:
                pending[nxt] = ex.submit(_get, nxt, min(nxt + CHUNK, end))
            yield data


def outer_member() -> tuple[int, int]:
    """Start and compressed size of the inner archive inside the outer one."""
    head = _get(0, 4096)
    # ZIP local file header: signature PK\x03\x04, 30 fixed bytes, then file name and extra field
    # (their lengths are the two uint16 at offsets 26 and 28).
    assert head[:4] == b"PK\x03\x04"
    # first entry is the directory, the second the inner archive
    p = 30 + sum(struct.unpack("<HH", head[26:30]))
    assert head[p:p + 4] == b"PK\x03\x04"
    method, = struct.unpack("<H", head[p + 8:p + 10])
    n, m = struct.unpack("<HH", head[p + 26:p + 30])
    assert head[p + 30:p + 30 + n].endswith(b"data_set.zip") and method == 8
    start = p + 30 + n + m
    return start, OUTER_SIZE - start          # read to the end; the inflater stops by itself


class Stream:
    """The inner archive, inflated from the outer stream, read forward only."""

    def __init__(self, start: int, end: int):
        """Stream bytes start..end of the outer archive (compressed data of the inner one)."""
        # wbits=-15: raw deflate data, as stored in a ZIP entry (no zlib header).
        self.src, self.z, self.buf, self.done = remote_bytes(start, end), zlib.decompressobj(-15), b"", 0

    def _fill(self, n: int) -> None:
        """Inflate more input until at least `n` bytes are buffered or the input ends."""
        while len(self.buf) < n:
            chunk = next(self.src, None)
            if chunk is None:
                break
            self.buf += self.z.decompress(chunk)
            self.done += len(chunk)

    def read(self, n: int) -> bytes:
        """Next `n` bytes of the inner archive (fewer only at its end)."""
        self._fill(n)
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def chunks(self, n: int):
        """n bytes, in pieces."""
        while n > 0:
            self._fill(min(n, 4 << 20))
            if not self.buf:
                raise SystemExit("archive ended early")
            piece, self.buf = self.buf[:n], self.buf[n:]
            n -= len(piece)
            yield piece


def keep_rows(a: np.ndarray, prev: tuple, pos: int) -> tuple[np.ndarray, tuple, int]:
    """Rows at 0, 10, 20... seconds into each flight; `prev`/`pos` carry the flight across blocks.

    `a` holds the auxiliary columns (unit, cycle, ...) of one block of rows. Returns the
    boolean mask of rows to keep, the flight key of the last row and the position the
    next block starts at within that flight.
    """
    # One key per flight (unit, cycle); a flight starts where the key changes.
    key = a[:, 0] * 100_000 + a[:, 1]
    start = np.r_[key[0] != prev, key[1:] != key[:-1]]
    idx = np.arange(len(a))
    # Row index of the latest flight start, carried forward with a running maximum;
    # the row's second within its flight is then its distance to that start.
    base = np.where(start, idx, np.iinfo(np.int64).min)
    base[0] = 0 if start[0] else -pos                  # a flight that began in the previous block
    sec = idx - np.maximum.accumulate(base)
    return sec % DOWNSAMPLE == 0, key[-1], int(sec[-1]) + 1


def reduce(h5_path: Path, block: int = 400_000) -> pd.DataFrame:
    """Read the HDF5 file in blocks of rows (the laptop has little free memory).

    Returns the kept rows of the dev and test splits with the columns listed in the
    module docstring. Integer columns are stored as int16 and floats as float32 to
    keep the Parquet files small.
    """
    # Imported lazily: h5py is only needed by this download script.
    import h5py

    parts = []
    with h5py.File(h5_path, "r") as f:
        # Column names of W (conditions), X_s (sensors) and T (health parameters), stored as bytes.
        names = {k: [s.decode() if isinstance(s, bytes) else str(s) for s in np.array(f[f"{k}_var"]).ravel()]
                 for k in ("W", "X_s", "T")}
        for split in ("dev", "test"):
            n_rows, prev, pos = f[f"A_{split}"].shape[0], None, 0
            for lo in range(0, n_rows, block):
                hi = min(lo + block, n_rows)
                a = f[f"A_{split}"][lo:hi]
                keep, prev, pos = keep_rows(a, prev, pos)
                cols = {"split": split}
                cols |= {c: a[keep, i].astype(np.int16) for i, c in enumerate(AUX)}
                for k in ("W", "X_s", "T"):
                    x = f[f"{k}_{split}"][lo:hi][keep].astype(np.float32)
                    cols |= {name: x[:, i] for i, name in enumerate(names[k])}
                cols["RUL"] = f[f"Y_{split}"][lo:hi][keep, 0].astype(np.float32)
                parts.append(pd.DataFrame(cols))
    df = pd.concat(parts, ignore_index=True)
    df["split"] = df["split"].astype("category")
    return df


def main() -> None:
    """Walk the inner archive entry by entry: verify, reduce and save each HDF5 file, then delete it."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=ROOT / "data" / "ncmapss")
    p.add_argument("--until", default=None, help="stop after this data set, e.g. DS02")
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    s = Stream(*outer_member())
    t0 = time.time()
    # Forward-only parse of local file headers; the central directory at the end is never needed.
    while True:
        head = s.read(30)
        if head[:4] != b"PK\x03\x04":            # central directory: no more files
            break
        flags, method = struct.unpack("<HH", head[6:10])
        crc, comp, size = struct.unpack("<III", head[14:26])
        n, m = struct.unpack("<HH", head[26:30])
        name = s.read(n).decode()
        s.read(m)
        # Bit 3: sizes and CRC come after the data, so `comp` would be unknown here.
        if flags & 8:
            raise SystemExit(f"{name}: data descriptors are not supported")
        stem = Path(name).stem
        if not name.endswith(".h5"):
            # Skip other entries (directories, documents) by consuming their bytes.
            for _ in s.chunks(comp):
                pass
            continue
        out = a.out_dir / f"{stem}.parquet"
        tmp = a.out_dir / f"{stem}.h5.part"
        # Method 8 = deflate; anything else is treated as stored (uncompressed).
        inflate, got = zlib.decompressobj(-15) if method == 8 else None, 0
        check = 0
        with open(tmp, "wb") as fh:
            for piece in s.chunks(comp):
                piece = inflate.decompress(piece) if inflate else piece
                check = zlib.crc32(piece, check)
                got += len(piece)
                fh.write(piece)
            if inflate:
                rest = inflate.flush()
                check, got = zlib.crc32(rest, check), got + len(rest)
                fh.write(rest)
        if check != crc or got != size:
            tmp.unlink()
            raise SystemExit(f"{name}: CRC or size mismatch, the archive is corrupted")
        if stem in UNREADABLE:
            tmp.unlink()
            print(f"{stem}: {size / 1e9:.2f} GB checked, skipped (truncated in the archive)", flush=True)
        else:
            df = reduce(tmp)
            df.to_parquet(out, index=False)
            tmp.unlink()
            print(f"{stem}: {size / 1e9:.2f} GB checked, {len(df):,} rows kept, "
                  f"{df.unit.nunique()} engines ({s.done / 1e9:.1f} GB read, {time.time() - t0:.0f} s)",
                  flush=True)
        # Checked for skipped files too, so that --until DS08d also stops there.
        if a.until and a.until in stem:
            break
    print(f"done: {sorted(x.name for x in a.out_dir.glob('*.parquet'))}")


if __name__ == "__main__":
    main()
