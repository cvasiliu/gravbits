"""The slot-indexed WellModel must reproduce the old dense one exactly (bits, counts, sampling)."""

from __future__ import annotations

import numpy as np
import pytest

from gravbits.codelength import WellModel
from gravbits.online import OnlineGravity
from gravbits.synthetic import joint_anomalies, regimes
from gravbits.tsbad import HP, quantize, score
from tests._dense_wellmodel import DenseWellModel


def _stream(q: np.ndarray, k_max: int, dense: bool, batch: int = 32):
    model = OnlineGravity(q.shape[1], k_max=k_max)
    if dense:
        model.model = DenseWellModel(q.shape[1])  # type: ignore[assignment]
    bits = [model.step(q[lo : lo + batch], per_dim=True) for lo in range(0, len(q), batch)]
    return model, np.vstack(bits)


@pytest.mark.parametrize("k_max", [4, 16, 64])  # 4: constant pruning and merging pressure
def test_slots_match_dense_exactly(k_max):
    q = quantize(regimes(3000, seed=3), 1500)
    slow, b_slow = _stream(q, k_max, dense=True)
    fast, b_fast = _stream(q, k_max, dense=False)
    assert np.array_equal(b_slow, b_fast)  # every bit of every step, bit-identical
    assert np.array_equal(slow.model.trans, fast.model.trans)
    assert np.array_equal(slow.model.resid, fast.model.resid)
    assert slow.model.last == fast.model.last
    assert np.array_equal(slow.sample(200, seed=1), fast.sample(200, seed=1))


def test_tsbad_scores_unchanged_on_joint_anomalies(monkeypatch):
    import gravbits.online as online

    data, _ = joint_anomalies()
    q = quantize(data, 1000)
    for mode in ("online", "frozen", "trained"):
        hp = HP(k_max=8, batch=32, mode=mode)
        new = score(q, 1000, hp)
        with monkeypatch.context() as m:
            m.setattr(online, "WellModel", DenseWellModel)
            old = score(q, 1000, hp)
        assert np.array_equal(new, old), mode


def test_unused_slots_stay_zero_and_are_reused():
    wm = WellModel(2)
    x = np.array([[10, 10], [200, 200], [10, 12]], dtype=np.float64)
    c = np.array([[10.0, 10.0], [200.0, 200.0], [100.0, 100.0]])
    wm.update(x, c, np.array([0, 1, 0]))
    wm.remap(np.array([0, -1, 1]), 2)  # prune well 1, well 2 -> 1
    used = set(wm.slot.tolist())
    assert all(wm.store[s].sum() == 0 for s in range(len(wm.store)) if s not in used)
    n_store = len(wm.store)
    wm._grow(3)  # a new well takes the freed slot instead of growing the store
    assert len(wm.store) == n_store and len(set(wm.slot.tolist())) == 3


def test_resid_setter_round_trips():
    wm = WellModel(3)
    dense = np.random.default_rng(0).integers(0, 5, (4, 3, 16, 256)).astype(np.float64)
    wm.resid = dense
    assert np.array_equal(wm.resid, dense) and wm.slot.tolist() == [0, 1, 2, 3]
