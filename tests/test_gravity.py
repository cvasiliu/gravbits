"""gravbits.gravity: attractors of a softened, optionally screened gravitational field."""

from __future__ import annotations

import numpy as np
import pytest

from gravbits.gravity import force, gravity, nearest, spread


def _blobs(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(0, 3, (400, 3)), rng.normal(100, 3, (400, 3))])


@pytest.mark.parametrize("screen", [None, 0.25])
def test_two_separated_blobs_give_two_attractors_with_zero_net_force(screen):
    pts = _blobs()
    a = gravity(pts, 16, screen=screen)
    assert len(a) == 2
    assert np.allclose(sorted(a[:, 0]), [0, 100], atol=1.5)
    u, c = np.unique(pts, axis=0, return_counts=True)
    m, scale = c.astype(float), spread(u, c.astype(float))
    lam = None if screen is None else screen * scale
    f = force(a, u, m, 0.05 * scale, lam)
    pull = force(a + 5.0, u, m, 0.05 * scale, lam)  # same field 5 units off the attractor
    assert np.abs(f).max() < 1e-3 * np.abs(pull).max()


def test_pure_gravity_has_one_well_on_a_smooth_cloud_screening_keeps_local_wells():
    cloud = np.random.default_rng(1).normal(0, 30, (3000, 3))
    pure = gravity(cloud, 16, screen=None)  # shell theorem: far mass dominates everywhere
    assert len(pure) <= 3 and np.abs(pure).max() < 0.25 * 30 * np.sqrt(3)  # noise dimples only
    assert len(gravity(cloud, 16, screen=0.25)) >= 8


def test_scale_invariant_physics():
    pts = _blobs(2)
    a, b = gravity(pts, 16), gravity(pts * 10, 16)
    assert np.allclose(a * 10, b, rtol=1e-6, atol=1e-6)


def test_deterministic_and_capped_at_k():
    pts = np.random.default_rng(3).uniform(0, 255, (2000, 3))
    a, b = gravity(pts, 5, seed=4), gravity(pts, 5, seed=4)
    assert np.array_equal(a, b) and 1 <= len(a) <= 5


def test_heaviest_attractor_first():
    rng = np.random.default_rng(5)
    pts = np.vstack([rng.normal(0, 2, (100, 3)), rng.normal(80, 2, (700, 3))])
    a = gravity(pts, 2)
    owned = np.bincount(nearest(pts, a), minlength=2)
    assert owned[0] > owned[1] and abs(a[0, 0] - 80) < 2


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"k": 0}, "k must be"),
        ({"k": 3, "softening": 0}, "must be > 0"),
        ({"k": 3, "screen": -1.0}, "must be > 0"),
    ],
)
def test_invalid_arguments_fail_loudly(kwargs, match):
    with pytest.raises(ValueError, match=match):
        gravity(np.zeros((4, 3)), **kwargs)
    with pytest.raises(ValueError, match="at least one point"):
        gravity(np.zeros((0, 3)), 3)
