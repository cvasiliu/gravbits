"""Backends: CPU against the direct formula; CUDA against CPU (run with -m gpu on a GPU host)."""

from __future__ import annotations

import numpy as np
import pytest

from gravbits.backend import CpuBackend, get_backend, settle


def _direct(x, pts, mass, eps, lam):
    s = np.sqrt(((x[:, None] - pts[None]) ** 2).sum(2) + eps * eps)
    w = mass / s**3 if lam is None else mass * np.exp(-s / lam) * (1 / s**3 + 1 / (lam * s * s))
    return w.sum(1), w @ pts


def _case(dim: int, n_pts: int = 9000, n_x: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 255, (n_pts, dim))
    return rng.uniform(0, 255, (n_x, dim)), pts, rng.integers(1, 5, n_pts).astype(float)


@pytest.mark.parametrize("dim,lam", [(1, None), (3, None), (3, 20.0), (8, 15.0)])
def test_cpu_sums_match_direct_formula_across_block_edges(dim, lam):
    x, pts, mass = _case(dim)  # 9000 points, 300 probes: crosses both CPU block sizes
    W, S = CpuBackend().sums(x, pts, mass, 2.0, lam)
    Wd, Sd = _direct(x, pts, mass, 2.0, lam)
    assert np.allclose(W, Wd, rtol=1e-9, atol=0) and np.allclose(S, Sd, rtol=1e-9, atol=0)


def test_settle_reaches_zero_force_and_is_idempotent():
    rng = np.random.default_rng(1)
    pts = np.vstack([rng.normal(0, 2, (300, 2)), rng.normal(50, 2, (300, 2))])
    mass = np.ones(len(pts))
    x = settle(pts[::50], pts, mass, 1.0, 10.0, iters=300)
    W, S = CpuBackend().sums(x, pts, mass, 1.0, 10.0)
    assert np.abs(S / W[:, None] - x).max() < 1e-3
    again = settle(x, pts, mass, 1.0, 10.0, iters=300)
    assert np.allclose(again, x, atol=1e-3)


def test_unknown_backend_fails_loudly():
    with pytest.raises(ValueError, match="unknown backend"):
        get_backend("tpu")


@pytest.mark.gpu
@pytest.mark.parametrize("dim,lam", [(3, None), (3, 20.0), (8, 15.0)])
def test_cuda_matches_cpu(dim, lam):
    cuda = get_backend("cuda")
    x, pts, mass = _case(dim, n_pts=50_000, n_x=512)
    W, S = cuda.sums(x, pts, mass, 2.0, lam)
    Wc, Sc = CpuBackend().sums(x, pts, mass, 2.0, lam)
    assert np.allclose(W, Wc, rtol=1e-9, atol=0) and np.allclose(S, Sc, rtol=1e-9, atol=0)
    W2, _ = cuda.sums(x, pts, mass, 2.0, lam)  # second call reuses resident slices
    assert np.array_equal(W, W2)


@pytest.mark.gpu
@pytest.mark.parametrize("n_x,n_pts", [(8, 50_001), (3, 7_777), (1, 2_047), (130, 9_000)])
def test_cuda_chunked_grid_matches_cpu_with_few_probes(n_x, n_pts):
    # few probes -> many point chunks per die (uneven splits; 2_047 < one chunk); 130 probes
    # -> a partly filled second tiled block
    cuda = get_backend("cuda")
    x, pts, mass = _case(3, n_pts=n_pts, n_x=n_x, seed=n_x)
    W, S = cuda.sums(x, pts, mass, 1.5, 12.0)
    Wc, Sc = CpuBackend().sums(x, pts, mass, 1.5, 12.0)
    assert np.allclose(W, Wc, rtol=1e-9, atol=0) and np.allclose(S, Sc, rtol=1e-9, atol=0)


def test_weighted_split_gives_a_slow_die_a_third_and_covers_every_point():
    from gravbits.cuda_backend import parse_weights, split_points

    w = parse_weights("5:0.33", list(range(8)))
    assert w == [1, 1, 1, 1, 1, 0.33, 1, 1]
    r = split_points(100_000, w)
    sizes = [hi - lo for lo, hi in r]
    assert (
        r[0][0] == 0
        and r[-1][1] == 100_000
        and all(a[1] == b[0] for a, b in zip(r, r[1:], strict=False))
    )
    assert abs(sizes[5] / sizes[0] - 0.33) < 0.01
    assert split_points(3, [1, 1, 1, 1, 1]) == [(0, 1), (1, 1), (1, 2), (2, 2), (2, 3)]
    for bad in ("9:0.5", "5", "x:1"):
        with pytest.raises(ValueError):
            parse_weights(bad, list(range(8)))
    with pytest.raises(ValueError, match="positive"):
        split_points(10, [1, 0])


@pytest.mark.gpu
@pytest.mark.parametrize("dev", range(8))
def test_every_die_alone_matches_cpu(dev):
    # each die on its own, so a faulty die (one with an ECC history) cannot hide in a sum
    import cupy as cp

    if dev >= cp.cuda.runtime.getDeviceCount():
        pytest.fail(f"die {dev} not visible: set CUDA_VISIBLE_DEVICES to all 8")
    x, pts, mass = _case(8, n_pts=200_000, n_x=256, seed=dev)
    W, S = get_backend("cuda", devices=[dev], weights=[1.0]).sums(x, pts, mass, 2.0, 15.0)
    Wc, Sc = CpuBackend().sums(x, pts, mass, 2.0, 15.0)
    assert np.allclose(W, Wc, rtol=1e-9, atol=0) and np.allclose(S, Sc, rtol=1e-9, atol=0)
