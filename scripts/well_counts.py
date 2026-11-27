"""How many wells does gravity settle on? Learn each TSB-AD file's train part (as `trained`
mode does) and print the final well count for each cap.

Usage: uv run python scripts/well_counts.py OUT.csv [--caps 64 256] [--jobs 8] [--list L]
                                             [--dies 0,1,...]  (CUDA: task i runs on die i % n)
Resumable: files already in OUT.csv are skipped.
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from gravbits.backend import Backend, CpuBackend
from gravbits.online import OnlineGravity
from gravbits.tsbad import HP, file_list, load, quantize

REPO = Path.home() / "data/gravbits/repos/TSB-AD"
DATA = Path.home() / "data/gravbits/tsb-ad/TSB-AD-M/TSB-AD-M"


def count(args: tuple[Path, int, int | None]) -> dict:
    path, cap, die = args
    backend: Backend = CpuBackend()
    if die is not None:
        from gravbits.cuda_backend import CudaBackend

        backend = CudaBackend(devices=[die])
    hp = HP()
    data, _, n_train = load(path)
    q = quantize(data, len(data), hp.clip)  # norm "all", as in the published setting
    model = OnlineGravity(
        q.shape[1], k_max=cap, softening=hp.softening, screen=hp.screen, backend=backend
    )
    t0 = time.monotonic()
    peak = 0
    for lo in range(0, n_train, hp.batch):
        model.step(q[lo : min(lo + hp.batch, n_train)])
        peak = max(peak, len(model.centres))
    return {
        "file": path.name,
        "cap": cap,
        "channels": q.shape[1],
        "train_rows": n_train,
        "wells": len(model.centres),
        "peak": peak,
        "seconds": round(time.monotonic() - t0, 1),
        "backend": backend.name if die is None else f"cuda:{die}",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--caps", type=int, nargs="+", default=[64, 256])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--list", default="TSB-AD-M-Eva")
    ap.add_argument("--dies", default="", help="CUDA dies, e.g. 0,1,2,3 (default: CPU)")
    ap.add_argument("--files", default="", help="only names containing this")
    a = ap.parse_args()
    dies = [int(d) for d in a.dies.split(",")] if a.dies else []
    done: set[tuple[str, str]] = set()
    if a.out.exists():
        with a.out.open() as fh:
            done = {(r["file"], r["cap"]) for r in csv.DictReader(fh)}
    names = [n for n in file_list(REPO, a.list) if a.files in n]
    todo = [(DATA / n, c) for c in a.caps for n in names if (n, str(c)) not in done]
    tasks = [(p, c, dies[i % len(dies)] if dies else None) for i, (p, c) in enumerate(todo)]
    with ProcessPoolExecutor(a.jobs) as pool:
        for row in pool.map(count, tasks):
            new = not a.out.exists() or a.out.stat().st_size == 0
            with a.out.open("a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
            print(row, flush=True)


if __name__ == "__main__":
    main()
