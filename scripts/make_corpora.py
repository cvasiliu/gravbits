#!/usr/bin/env python3
"""Write the two learning corpora used on the K80 server: numeric sensor bytes and text bytes.

sensor.bin  3 drifting noisy sine channels, 3 bytes per sample (numeric: geometry is real)
text.bin    Python standard-library sources (categorical bytes: geometry is not real)
Deterministic, no network, no private data. Usage: make_corpora.py OUT_DIR [--mb 8]
"""

from __future__ import annotations

import argparse
import sysconfig
from pathlib import Path

import numpy as np


def sensor(n_bytes: int, seed: int = 0) -> bytes:
    n = n_bytes // 3
    t = np.arange(n)
    rng = np.random.default_rng(seed)
    drift = np.cumsum(rng.normal(0, 0.02, n))  # slow wander so the stream is not stationary
    sig = np.stack(
        [128 + 90 * np.sin(t / 50 + i) + drift + rng.normal(0, 4, n) for i in range(3)], 1
    )
    return np.clip(np.rint(sig), 0, 255).astype(np.uint8).tobytes()


def text(n_bytes: int) -> bytes:
    lib = Path(sysconfig.get_paths()["stdlib"])
    out = bytearray()
    for f in sorted(lib.rglob("*.py")):
        out += f.read_bytes()
        if len(out) >= n_bytes:
            break
    return bytes(out[:n_bytes])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--mb", type=float, default=8.0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    n = int(args.mb * 2**20)
    for name, data in (("sensor", sensor(n)), ("text", text(n))):
        (args.out / f"{name}.bin").write_bytes(data)
        print(f"{args.out / name}.bin: {len(data)} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
