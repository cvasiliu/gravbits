"""Self-learning gravity model, code lengths and the two value experiments."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from gravbits.cli import main
from gravbits.codelength import WellModel, byte_model_bits
from gravbits.experiments import anomaly, auc, inject, learn, windows
from gravbits.gravity import nearest
from gravbits.online import OnlineGravity


def sensor(n: int = 60_000, seed: int = 0) -> bytes:
    """3 drifting noisy sine channels as bytes: numeric data where geometry means something."""
    t = np.arange(n)
    sig = np.stack(
        [
            128 + 90 * np.sin(t / 50 + i) + np.random.default_rng(seed + i).normal(0, 4, n)
            for i in range(3)
        ],
        1,
    )
    return np.clip(np.rint(sig), 0, 255).astype(np.uint8).tobytes()


def test_kt_byte_model_first_batch_is_8_bits_and_repetition_gets_cheap():
    bits = byte_model_bits(b"a" * 4000, 0, 1000)
    assert np.allclose(bits[:1000], 8.0)
    assert np.isclose(bits[-1], -np.log2(3000.5 / (3000 + 128)))  # KT after 3000 a's
    with pytest.raises(ValueError, match="order"):
        byte_model_bits(b"ab", 3, 10)


def test_self_learning_beats_byte_models_and_xz_on_numeric_data():
    res = learn(sensor(), dim=3, batch=2048)
    tot = res["total"]
    assert tot["gravity"] < tot["order2"] and tot["gravity"] < tot["xz-9e"], tot
    curve = [c["gravity"] for c in res["curve"]]
    assert curve[0] == 8.0 and np.mean(curve[-3:]) < min(curve[1], 6.0)  # keeps learning
    assert all(1 <= c["wells"] <= 256 for c in res["curve"])


def test_code_length_is_causal_batch_is_coded_before_it_is_learned():
    vecs = windows(sensor(20_000), 3)
    m = OnlineGravity(3)
    m.step(vecs[:2048])
    frozen = copy.deepcopy(m)
    batch = vecs[2048:4096].astype(float)
    expected = frozen.model.bits(batch, frozen.centres, nearest(batch, frozen.centres))
    assert np.array_equal(m.step(batch), expected)


def test_deterministic_rerun_and_capped_wells():
    data = sensor(20_000)
    a, b = learn(data, 3, 1024, k_max=12), learn(data, 3, 1024, k_max=12)
    assert a["total"] == b["total"] and max(c["wells"] for c in a["curve"]) <= 12


def test_invalid_inputs_fail_loudly():
    with pytest.raises(ValueError, match="dim >= 1 and k_max >= 0"):
        OnlineGravity(0)
    with pytest.raises(ValueError, match="batch"):
        OnlineGravity(3).step(np.zeros((5, 4)))
    with pytest.raises(ValueError, match="nothing learned"):
        OnlineGravity(3).sample(4)
    with pytest.raises(ValueError, match="at least 4 bytes"):
        learn(b"abc", dim=4)


def test_remap_carries_counts_through_merge_and_prune():
    wm = WellModel(1)
    centres = np.array([[0.0], [10.0], [20.0]])
    x = np.array([[0.0], [10.0], [20.0], [10.0]])
    wm.update(x, centres, np.array([0, 1, 2, 1]))
    assert wm.trans.sum() == 3
    wm.remap(np.array([0, 0, -1]), 1)  # wells 0+1 merge, well 2 pruned
    assert wm.trans.shape == (1, 1) and wm.trans.sum() == 1  # only 0->1 survives (as 0->0)
    assert wm.resid.sum() == 3  # residual counts of the pruned well dropped
    assert wm.last == 0


def test_sample_generates_bytes_from_learned_wells():
    res = learn(sensor(20_000), dim=3, batch=2048)
    out = res["model"].sample(50, seed=1)
    assert out.shape == (50, 3) and out.dtype == np.uint8
    assert np.array_equal(out, res["model"].sample(50, seed=1))


def test_auc_helper():
    labels = np.array([0, 0, 1, 1])
    assert auc(np.array([1, 2, 3, 4.0]), labels) == 1.0
    assert auc(np.array([4, 3, 2, 1.0]), labels) == 0.0
    assert auc(np.ones(4), labels) == 0.5
    with pytest.raises(ValueError, match="both"):
        auc(np.ones(3), np.zeros(3))


def test_inject_replaces_exactly_the_labelled_windows():
    data, foreign = bytes(4096), b"\xff" * 1000
    mixed, labels = inject(data, foreign, 256, 0.25, seed=3)
    wins = np.frombuffer(mixed, np.uint8).reshape(-1, 256)
    assert labels.sum() == 4 and np.array_equal(wins.max(axis=1) == 255, labels)


def test_anomaly_noise_bursts_in_sensor_stream_are_found():
    noise = np.random.default_rng(9).integers(0, 256, 30_000, dtype=np.uint8).tobytes()
    res = anomaly(sensor(), noise, dim=3, window=255, rate=0.05)
    assert res["auc_gravity"] > 0.95 and res["auc_gravity"] > res["auc_order2"], res


def test_cli_learn_sample_and_missing_file(tmp_path, capsys):
    f = tmp_path / "s.bin"
    f.write_bytes(sensor(12_000))
    assert main(["learn", str(f), "--dim", "3", "--json", str(tmp_path / "r.json")]) == 0
    assert "gravity" in capsys.readouterr().out and (tmp_path / "r.json").is_file()
    with pytest.raises(SystemExit, match="not a file"):
        main(["learn", str(tmp_path / "nope")])


def test_new_regime_spawns_new_wells_and_cost_recovers():
    # second half lives in a region of byte space the first half never visited
    first = np.frombuffer(sensor(30_000), np.uint8).reshape(-1, 3)
    second = (first.astype(int) // 4 + np.array([10, 200, 10])).clip(0, 255).astype(np.uint8)
    res = learn(first.tobytes() + second.tobytes(), dim=3, batch=2048)
    centres = res["model"].centres
    assert np.any(np.linalg.norm(centres - [42, 232, 42], axis=1) < 40)  # a well moved in
    late = [c["gravity"] for c in res["curve"][-5:]]
    assert np.mean(late) < 5.0, late
