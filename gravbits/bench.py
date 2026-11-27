"""``gravbits bench``: force-sum throughput (probe x point interactions per second) per backend.

The GPU only pays off once probes x points is large: kernel launch and PCIe copies cost
fixed time per call. The table shows where that crossover lies on the machine at hand.
"""

from __future__ import annotations

import time

import numpy as np

from gravbits.backend import Backend

SIZES = [(256, 2_000), (512, 20_000), (1024, 100_000), (2048, 400_000)]


def bench(backend: Backend, dim: int = 8, repeats: int = 3, max_pairs: float = 1e12) -> list[dict]:
    rng = np.random.default_rng(0)
    rows = []
    for n_x, n_pts in SIZES:
        if n_x * n_pts > max_pairs:
            continue
        x, pts = rng.uniform(0, 255, (n_x, dim)), rng.uniform(0, 255, (n_pts, dim))
        mass = np.ones(n_pts)
        backend.sums(x, pts, mass, 2.0, 20.0)  # warm-up: kernel compile, resident upload
        t0 = time.perf_counter()
        for _ in range(repeats):
            backend.sums(x, pts, mass, 2.0, 20.0)
        dt = (time.perf_counter() - t0) / repeats
        rows.append(
            {
                "probes": n_x,
                "points": n_pts,
                "dim": dim,
                "seconds": dt,
                "pairs_per_s": n_x * n_pts / dt,
            }
        )
    return rows
