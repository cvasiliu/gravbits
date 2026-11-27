"""CUDA backend for the gravitational mean-shift sums: fp64, all visible GPUs.

Built for a 4x Tesla K80 server (8 dies, sm_37, CUDA 11.4, strong fp64). The kernel is N-body
tiled: one thread per probe, points staged through shared memory, a (probe-block, point-chunk)
grid so a die stays busy with few probes. Measured 2026-11-26: 3.5e10 pairs/s on 8 dies at
2048 x 400k, 6x the first one-block-per-probe kernel.
The points are split into one contiguous slice per die, each die sums its slice for every
probe, and the host adds the partial sums. ``settle`` passes the same ``pts`` array every
iteration, so each die keeps its slice resident and only the probes are copied (PCIe
risers can force Gen2, so copies may be slower than spec).

Needs ``uv sync --extra cuda`` (CuPy) and a CUDA driver. Set CUDA_DEVICE_ORDER=PCI_BUS_ID so
die numbers match the physical cards. Results must match ``CpuBackend`` (tests/test_backend.py
runs with ``-m gpu`` on a GPU host).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

_TILED = r"""
// grid = (ceil(probes / blockDim), chunks). Thread = one probe. The block walks its chunk of
// points in tiles of blockDim points staged in shared memory, so each point is read from
// global memory once per block instead of once per probe (N-body tiling): the loop becomes
// fp64-arithmetic-bound instead of memory-bound. Each block writes partial sums
// P[c, i, 0..D] = (W, S_0..S_{D-1}); the host reduces over c on the GPU (Kepler has no
// fp64 atomicAdd). No fp64 division: one rsqrt, then multiplications.
extern "C" __global__ void grav_tiled(const double* x, const double* pts, const double* mass,
                                      const int n_pts, const int n_x, const double eps2,
                                      const double inv_lam, const int screened, double* P) {
    extern __shared__ double tile[];  // blockDim.x * (D + 1): coordinates then mass
    const int t = threadIdx.x, i = blockIdx.x * blockDim.x + t, c = blockIdx.y;
    const int per = (n_pts + gridDim.y - 1) / gridDim.y;
    const int lo = c * per, hi = min(n_pts, lo + per);
    double xi[D], acc[D + 1];
    for (int d = 0; d < D; ++d) { xi[d] = i < n_x ? x[i * D + d] : 0.0; acc[d + 1] = 0.0; }
    acc[0] = 0.0;
    for (int base = lo; base < hi; base += blockDim.x) {
        const int j = base + t, n_tile = min((int)blockDim.x, hi - base);
        if (j < hi) {
            for (int d = 0; d < D; ++d) tile[t * (D + 1) + d] = pts[j * D + d];
            tile[t * (D + 1) + D] = mass[j];
        }
        __syncthreads();
        for (int k = 0; k < n_tile; ++k) {
            const double* q = tile + k * (D + 1);
            double r2 = eps2;
            for (int d = 0; d < D; ++d) { const double u = q[d] - xi[d]; r2 += u * u; }
            const double inv_s = rsqrt(r2), inv_s2 = inv_s * inv_s, inv_s3 = inv_s2 * inv_s;
            const double w = screened
                ? q[D] * exp(-r2 * inv_s * inv_lam) * (inv_s3 + inv_lam * inv_s2)
                : q[D] * inv_s3;
            acc[0] += w;
            for (int d = 0; d < D; ++d) acc[d + 1] += w * q[d];
        }
        __syncthreads();
    }
    if (i < n_x)
        for (int k = 0; k <= D; ++k) P[((long)c * n_x + i) * (D + 1) + k] = acc[k];
}
"""
_THREADS = 128  # power of two (tree reduction); 128 * (D + 1) doubles of shared memory
_TARGET_BLOCKS = 256  # per die: K80 dies have 13 SMX; keep them busy even with few probes
_MIN_CHUNK = 2048  # points per chunk, so each block still has real work


def split_points(n: int, weights: list[float]) -> list[tuple[int, int]]:
    """Contiguous [lo, hi) ranges over n points, sized in proportion to ``weights``, so a
    slow die gets a smaller share and every die finishes about together."""
    if not weights or min(weights) <= 0:
        raise ValueError(f"weights must be positive, got {weights}")
    edges = np.rint(np.cumsum([0.0, *weights]) / sum(weights) * n).astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def parse_weights(spec: str, devices: list[int]) -> list[float]:
    """``"5:0.33,2:0.5"`` -> per-device weights (default 1.0). Unknown devices fail loudly."""
    w = dict.fromkeys(devices, 1.0)
    for item in filter(None, (part.strip() for part in spec.split(","))):
        dev, _, val = item.partition(":")
        if not val or int(dev) not in w:
            raise ValueError(f"GRAVBITS_GPU_WEIGHTS: bad entry {item!r} for devices {devices}")
        w[int(dev)] = float(val)
    return [w[d] for d in devices]


class CudaBackend:
    name = "cuda"

    def __init__(
        self,
        devices: list[int] | None = None,
        weights: list[float] | None = None,
    ) -> None:
        """``weights`` (or env GRAVBITS_GPU_WEIGHTS="dev:w,...") give a die a smaller share of the
        points; a die that throttles to ~1/3 speed gets e.g. GRAVBITS_GPU_WEIGHTS=5:0.33."""
        import cupy as cp  # optional dependency: ImportError here means `uv sync --extra cuda`

        self.cp = cp
        n = cp.cuda.runtime.getDeviceCount()
        if n == 0:
            raise RuntimeError("CUDA backend: no GPU visible")
        self.devices = list(range(n)) if devices is None else devices
        env = os.environ.get("GRAVBITS_GPU_WEIGHTS", "")
        self.weights = weights or parse_weights(env, self.devices)
        if len(self.weights) != len(self.devices):
            raise ValueError(f"{len(self.weights)} weights for {len(self.devices)} devices")
        self._kernels: dict[tuple[int, int], Any] = {}
        self._bound: tuple[np.ndarray, np.ndarray, list] | None = None

    def _kernel(self, dev: int, dim: int):
        key = (dev, dim)
        if key not in self._kernels:
            with self.cp.cuda.Device(dev):
                self._kernels[key] = self.cp.RawKernel(
                    f"#define D {dim}\n" + _TILED, "grav_tiled", options=("--std=c++11",)
                )
        return self._kernels[key]

    def _slices(self, pts: np.ndarray, mass: np.ndarray) -> list:
        if self._bound and self._bound[0] is pts and self._bound[1] is mass:
            return self._bound[2]
        cp, out = self.cp, []
        ranges = split_points(len(pts), self.weights)
        for dev, (lo, hi) in zip(self.devices, ranges, strict=True):
            if hi == lo:
                continue
            with cp.cuda.Device(dev):
                out.append((dev, cp.asarray(pts[lo:hi]), cp.asarray(mass[lo:hi])))
        self._bound = (pts, mass, out)  # holding the arrays keeps their identity valid
        return out

    def sums(
        self, x: np.ndarray, pts: np.ndarray, mass: np.ndarray, eps: float, lam: float | None
    ) -> tuple[np.ndarray, np.ndarray]:
        cp = self.cp
        dim = x.shape[1]
        pts = np.ascontiguousarray(pts, dtype=np.float64)
        parts = []
        for dev, p_d, m_d in self._slices(pts, mass):
            with cp.cuda.Device(dev):
                x_d = cp.asarray(np.ascontiguousarray(x, dtype=np.float64))
                # one x-block per _THREADS probes; add point chunks until a die has about
                # _TARGET_BLOCKS blocks of real work
                units = -(-len(x) // _THREADS)
                spare = max(1, len(p_d) // _MIN_CHUNK)
                chunks = int(min(max(1, -(-_TARGET_BLOCKS // units)), spare))
                grid = (units, chunks)
                P = cp.empty((chunks, len(x), dim + 1), dtype=cp.float64)
                args = (
                    x_d,
                    p_d,
                    m_d,
                    np.int32(len(p_d)),
                    np.int32(len(x)),
                    np.float64(eps * eps),
                    np.float64(0.0 if lam is None else 1.0 / lam),
                    np.int32(lam is not None),
                    P,
                )
                self._kernel(dev, dim)(grid, (_THREADS,), args, shared_mem=_THREADS * (dim + 1) * 8)
                tot = P.sum(axis=0)
                parts.append((dev, tot[:, 0], tot[:, 1:]))
        W_tot, S_tot = np.zeros(len(x)), np.zeros((len(x), dim))
        for dev, W, S in parts:  # launches above are async; .get() waits per die
            with cp.cuda.Device(dev):
                W_tot += W.get()
                S_tot += S.get()
        return W_tot, S_tot
