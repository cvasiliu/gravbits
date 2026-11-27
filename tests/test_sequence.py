"""Sequence models over well ids, conditioned rendering, and the generation evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from gravbits.cli import main
from gravbits.generate import evaluate
from gravbits.sequence import ContextModel, autocorr, stats
from tests.test_learning import sensor

PATTERN = np.array([0, 0, 1] * 400)  # after a 0, order-1 cannot tell what comes next


def test_order1_is_ambiguous_order2_is_not():
    late1 = ContextModel(2, 1).bits(PATTERN)[-300:].mean()
    late2 = ContextModel(2, 2).bits(PATTERN)[-300:].mean()
    assert late1 > 0.5 and late2 < 0.05, (late1, late2)


def test_first_symbol_costs_log2_n_and_distributions_normalise():
    m = ContextModel(5, 3)
    assert np.isclose(m.bits(np.array([3]))[0], np.log2(5))
    m.bits(np.random.default_rng(0).integers(0, 5, 500))
    for h in ([], [1], [4, 2], [0, 1, 2], [3, 3, 3, 3]):
        assert np.isclose(m._dist(h).sum(), 1.0)


def test_sampling_reproduces_a_learned_pattern():
    m = ContextModel(2, 2).fit(PATTERN)
    out = m.sample(300, np.random.default_rng(1), history=[0, 1])
    triples = {tuple(out[i : i + 3]) for i in range(0, 297)}
    assert triples <= {(0, 0, 1), (0, 1, 0), (1, 0, 0)}


def test_context_model_rejects_bad_input():
    with pytest.raises(ValueError, match="outside"):
        ContextModel(3).bits(np.array([0, 3]))
    with pytest.raises(ValueError, match="n_ids"):
        ContextModel(0)


def test_autocorr_and_stats():
    x = np.sin(np.arange(1000) / 10)
    assert autocorr(x, 1) > 0.99 and autocorr(np.ones(10), 1) == 0.0
    s = stats(np.stack([x, x], 1), (1,))
    assert np.isclose(s["corr01"], 1.0) and "ac1" in s


def test_long_context_restores_rhythm_and_smoothness():
    res = evaluate(sensor(150_000), dim=3, orders=(1, 8), softening=0.02, lags=(1, 157))
    real, c1, c8 = (res["stats"][k] for k in ("real", "context-1", "context-8"))
    assert res["bits_per_id"]["context-8"] < res["bits_per_id"]["context-1"]
    assert abs(c8["ac157"] - real["ac157"]) < 0.5 * abs(c1["ac157"] - real["ac157"])
    assert c8["jerk"] < 2 * real["jerk"]  # conditioned residuals: smooth, not noise
    assert abs(c8["corr01"] - real["corr01"]) < 0.05


def test_evaluate_rejects_too_little_data():
    with pytest.raises(ValueError, match="need more data"):
        evaluate(sensor(600), dim=3)


def test_cli_seq_and_generate(tmp_path, capsys):
    f = tmp_path / "s.bin"
    f.write_bytes(sensor(30_000))
    assert main(["seq", str(f), "--orders", "1,4"]) == 0
    assert "context-4" in capsys.readouterr().out
    out = tmp_path / "gen.bin"
    assert main(["generate", str(f), "--n", "200", "--out", str(out)]) == 0
    assert len(out.read_bytes()) == 600
    again = tmp_path / "gen2.bin"
    main(["generate", str(f), "--n", "200", "--out", str(again)])
    assert out.read_bytes() == again.read_bytes()  # deterministic for a seed


@pytest.mark.nn
def test_gru_learns_the_pattern_and_samples_deterministically():
    from gravbits.neural import GRUModel

    m = GRUModel(2, hidden=16, emb=8, seq=30, epochs=150, seed=0).fit(PATTERN)
    assert m.losses[-1] < m.losses[0] and m.bits(PATTERN[:300])[10:].mean() < 0.1  # after warm-up
    a = m.sample(60, np.random.default_rng(2), history=[0, 1])
    assert np.array_equal(a, m.sample(60, np.random.default_rng(2), history=[0, 1]))
    with pytest.raises(ValueError, match="seq"):
        GRUModel(2, seq=50).fit(PATTERN[:10])
