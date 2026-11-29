"""The rolling baseline (HP.baseline): the score minus its own recent median, so a lasting
change of operating regime stops counting as surprise while short anomalies still stand out."""

from __future__ import annotations

import numpy as np
import pytest

from gravbits import cli
from gravbits.experiments import auc
from gravbits.synthetic import joint_anomalies, regimes
from gravbits.tsbad import HP, quantize, rolling_baseline, score


def brute(s: np.ndarray, window: int) -> np.ndarray:
    """Reference: the exact trailing median before every step (first step: its own value)."""
    return np.array([s[0]] + [np.median(s[max(0, t - window) : t]) for t in range(1, len(s))])


def test_matches_the_exact_trailing_median_at_every_update():
    s = np.random.default_rng(0).normal(size=1000)
    assert np.allclose(rolling_baseline(s, 64, updates=64), brute(s, 64))  # every step
    got, ref = rolling_baseline(s, 160), brute(s, 160)  # updated every 10 steps
    assert np.allclose(got[:10], ref[:10])  # exact while history builds up
    assert np.allclose(got[10::10], ref[10::10])  # exact at each update
    assert np.array_equal(got[10:20], np.full(10, got[10]))  # held between updates


def test_is_causal_future_steps_change_nothing():
    s = np.random.default_rng(1).normal(size=900)
    assert np.array_equal(rolling_baseline(s[:500], 100), rolling_baseline(s, 100)[:500])


def test_a_lasting_level_shift_is_absorbed_and_a_spike_is_not():
    s = np.r_[np.zeros(1000), np.full(1000, 5.0)]
    s[1600:1610] += 20  # short spike inside the new level
    r = s - rolling_baseline(s, 200)
    assert r[1000] == 5.0  # the shift is surprising at first
    assert np.abs(r[1300:1600]).max() == 0.0  # then it is the new normal
    assert r[1600:1610].min() == 20.0  # the spike still stands out in full


def test_empty_input_and_bad_window():
    assert rolling_baseline(np.zeros(0), 10).shape == (0,)
    with pytest.raises(ValueError, match="window"):
        rolling_baseline(np.zeros(5), 0)
    with pytest.raises(ValueError, match="baseline"):
        HP(baseline=-1)


def test_score_subtracts_the_baseline_and_zero_keeps_the_fixed_reference():
    q = quantize(regimes(1200), 400)
    raw = score(q, 400, HP(k_max=8, batch=40, mode="trained"))
    rolled = score(q, 400, HP(k_max=8, batch=40, mode="trained", baseline=300))
    assert np.allclose(rolled, raw - rolling_baseline(raw, 300))
    assert np.array_equal(raw, score(q, 400, HP(k_max=8, batch=40, mode="trained", baseline=0)))


def test_joint_anomalies_are_still_found_with_a_long_baseline():
    data, labels = joint_anomalies()  # 40-step anomalies; baseline 10x longer
    q, test = quantize(data, 1000), slice(1000, None)
    s = score(q, 1000, HP(k_max=16, batch=32, mode="trained", baseline=400))
    assert auc(s[test], labels[test]) > 0.9


def test_after_a_regime_change_a_fixed_threshold_stops_firing_on_normal_rows():
    """ESA-ADB's failure mode: a fixed reference alarms on every row of a new, lasting regime.
    Measured (2026-11-29): fixed 100% of normal rows after the change, baseline 300 32%, while
    90% of the anomaly's rows still alarm. Ranking (AUC) does not improve: within the new
    regime every row is equally unfamiliar; the baseline fixes the alarm level, not that."""
    rng = np.random.default_rng(2)
    data = regimes(4000)
    data[1500:, 1] += 0.6  # a new, lasting operating regime: in range, never seen in training
    data[3200:3240] = [2.0, 1.0, 1.0] + rng.normal(0, 0.1, (40, 3))  # the real anomaly
    q, normal = quantize(data, 1000), np.r_[2000:3200, 3300:4000]

    def alert_rates(baseline: int) -> tuple[float, float]:
        s = score(q, 1000, HP(k_max=16, batch=40, mode="trained", smooth=20, baseline=baseline))
        thr = np.quantile(s[700:1000], 0.99)  # threshold from the end of the train part
        return float(np.mean(s[normal] > thr)), float(np.mean(s[3200:3240] > thr))

    fixed_normal, _ = alert_rates(0)
    rolled_normal, rolled_anomaly = alert_rates(300)
    assert fixed_normal > 0.99
    assert rolled_normal < 0.5 and rolled_anomaly > 0.8


def test_cli_passes_the_baseline_through(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(cli, "file_list", lambda repo, name, contains: ["x.csv"])

    def fake_run(names, data, repo, hp, out, jobs):
        seen["hp"] = hp
        return [{"file": "x.csv", "VUS-PR": "0.5"}]

    monkeypatch.setattr(cli, "run_files", fake_run)
    monkeypatch.setattr(cli, "published", lambda repo, kind: None)
    args = ["tsbad", "--repo", str(tmp_path), "--data", str(tmp_path), "--out", str(tmp_path / "o")]
    assert cli.main([*args, "--list", "TSB-AD-M-Tuning", "--baseline", "5000"]) == 0
    assert seen["hp"].baseline == 5000
