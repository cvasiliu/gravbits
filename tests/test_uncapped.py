"""k_max=0: no cap on the number of wells; wells are dropped only when they fade out."""

from __future__ import annotations

import numpy as np
import pytest

from gravbits.experiments import auc
from gravbits.online import OnlineGravity
from gravbits.synthetic import joint_anomalies
from gravbits.tsbad import HP, quantize, score


def _states(n_states: int, rows: int, seed: int = 0, dim: int = 8) -> np.ndarray:
    """``rows`` byte vectors cycling through ``n_states`` random states in ``dim`` dimensions
    (random points are far apart relative to the screening length, so each is its own well)."""
    rng = np.random.default_rng(seed)
    centres = rng.uniform(20, 235, (n_states, dim))
    x = centres[np.arange(rows) % n_states] + rng.normal(0, 0.5, (rows, dim))
    return np.clip(np.rint(x), 0, 255)


def _learn(x: np.ndarray, k_max: int) -> OnlineGravity:
    model = OnlineGravity(x.shape[1], k_max=k_max)
    for lo in range(0, len(x), 64):
        model.step(x[lo : lo + 64])
    return model


def test_uncapped_finds_more_states_than_a_cap_allows():
    x = _states(90, 9000)
    assert len(_learn(x, 16).centres) <= 16  # the cap binds (a late merge may leave 15)
    free = len(_learn(x, 0).centres)
    assert free > 64, free  # 90 real states: the data, not a number, sets the count


def test_uncapped_drops_wells_that_fade_out():
    """Old states in a far corner, beyond the screening length of the new data, so gravity
    cannot pull their wells over: only fading (mass decays 0.9999 per row) removes them."""
    rng = np.random.default_rng(2)
    corner_old = rng.uniform(10, 50, (10, 8))
    corner_new = rng.uniform(200, 245, (10, 8))
    old = np.rint(corner_old[np.arange(400) % 10] + rng.normal(0, 0.5, (400, 8)))
    new = np.rint(corner_new[np.arange(70000) % 10] + rng.normal(0, 0.5, (70000, 8)))
    counts = {}
    for min_mass in (0.5, -1.0):  # -1: fading never prunes (the control)
        model = OnlineGravity(8, k_max=0, min_mass=min_mass)
        for x in (old, new):
            for lo in range(0, len(x), 64):
                model.step(x[lo : lo + 64])
        counts[min_mass] = int((model.centres.max(axis=1) < 100).sum())  # wells left in the corner
    assert counts[-1.0] > 0  # without pruning the abandoned wells stay
    assert counts[0.5] == 0  # with it they faded out


def test_negative_cap_is_rejected():
    with pytest.raises(ValueError, match="k_max >= 0"):
        OnlineGravity(2, k_max=-1)


def test_uncapped_scoring_still_finds_joint_anomalies():
    data, labels = joint_anomalies()
    q, test = quantize(data, 1000), slice(1000, None)
    s = score(q, 1000, HP(k_max=0, batch=32, mode="trained"))
    assert auc(s[test], labels[test]) > 0.9
    assert np.array_equal(s, score(q, 1000, HP(k_max=0, batch=32, mode="trained")))
