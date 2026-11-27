"""Label-free model sizing: held-out code length (bits per row) per series and k_max cap.

For every file and cap, learn the first 80% of the train part and code the last 20% (normal
data the model has not seen); fewer bits = the better-sized model (minimum description
length). Pair it with the per-cap VUS-PR results to test whether the MDL choice beats a fixed
cap. Resumable: (file, cap) pairs already in OUT are skipped.

Usage: python scripts/mdl_caps.py OUT.csv --list L [--caps 8 12 16 32 64 256] [--jobs 8]
Env: TSBAD_REPO, TSBAD_DATA (defaults under ~/data/gravbits).
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from gravbits.tsbad import HP, file_list, holdout_bits, load, quantize

REPO = Path(os.environ.get("TSBAD_REPO", Path.home() / "data/gravbits/repos/TSB-AD"))
DATA = Path(os.environ.get("TSBAD_DATA", Path.home() / "data/gravbits/tsb-ad/TSB-AD-M/TSB-AD-M"))


def one(args: tuple[str, int]) -> dict:
    name, cap = args
    data, _, n_train = load(DATA / name)
    q = quantize(data, len(data), HP().clip)  # norm "all", as in the published setting
    t0 = time.monotonic()
    bits = holdout_bits(q, n_train, HP(k_max=cap))
    return {
        "file": name,
        "cap": cap,
        "bits": round(bits, 6),
        "seconds": round(time.monotonic() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--list", required=True, help="a TSB-AD list name or a csv path")
    ap.add_argument("--caps", type=int, nargs="+", default=[8, 12, 16, 32, 64, 256])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    done: set[tuple[str, str]] = set()
    if a.out.exists():
        with a.out.open() as fh:
            done = {(r["file"], r["cap"]) for r in csv.DictReader(fh)}
    todo = [(n, c) for c in a.caps for n in file_list(REPO, a.list) if (n, str(c)) not in done]
    with ProcessPoolExecutor(a.jobs) as pool:
        for row in pool.map(one, todo):
            new = not a.out.exists() or a.out.stat().st_size == 0
            with a.out.open("a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
            print(row, flush=True)


if __name__ == "__main__":
    main()
