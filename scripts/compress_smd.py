"""Compression of real telemetry: gravbits vs xz on the 28 SMD machines.

Usage: python scripts/compress_smd.py SMD_TEST_DIR OUT.json [JOBS]
  SMD_TEST_DIR: OmniAnomaly's ServerMachineDataset/test (28 machines x 38 metrics, values
  already scaled to 0..1). Each machine becomes one byte per metric per time step
  (rint(x * 255)); lossless bits per byte of gravity (one 38-byte vector per time step) vs
  zlib/bz2/xz on the rows, and xz after the two standard time-series tricks: per-channel
  delta and channel-major order.
"""

from __future__ import annotations

import json
import lzma
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gravbits.experiments import learn


def machine(path: Path) -> dict:
    x = np.loadtxt(path, delimiter=",")
    q = np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)  # (T, 38)
    rows = q.tobytes()
    res = learn(rows, dim=q.shape[1], batch=1024)["total"]
    xz = lambda b: 8 * len(lzma.compress(b, preset=9 | lzma.PRESET_EXTREME)) / len(rows)  # noqa: E731
    delta = np.diff(q.astype(np.int16), axis=0, prepend=0).astype(np.uint8)  # mod 256
    res["xz-delta"] = xz(delta.tobytes())
    res["xz-channel-major"] = xz(q.T.tobytes())
    res["xz-delta-channel-major"] = xz(delta.T.tobytes())
    return {"machine": path.stem, "steps": len(q), **{k: round(v, 4) for k, v in res.items()}}


def compress(src: Path, jobs: int) -> dict:
    files = sorted(src.glob("machine-*.txt"))
    if len(files) != 28:
        raise SystemExit(f"expected 28 SMD test machines in {src}, found {len(files)}")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        per = list(pool.map(machine, files))
    for r in per:
        print(r, flush=True)
    keys = [k for k in per[0] if k not in ("machine", "steps")]
    weights = np.array([r["steps"] for r in per], dtype=float)
    mean = {k: round(float(np.average([r[k] for r in per], weights=weights)), 4) for k in keys}
    return {"machines": per, "bits_per_byte": dict(sorted(mean.items(), key=lambda kv: kv[1]))}


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    res = compress(Path(argv[0]), int(argv[2]) if len(argv) > 2 else 4)
    out = Path(argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["bits_per_byte"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
