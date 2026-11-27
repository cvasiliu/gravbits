"""TSB-AD adapter: naming, quantisation, scoring modes, comparison table, file lists."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gravbits.experiments import auc
from gravbits.synthetic import joint_anomalies, regimes
from gravbits.tsbad import (
    HP,
    compare,
    file_list,
    holdout_bits,
    kmeans,
    quantize,
    score,
    train_length,
)

REPO = Path.home() / "data/gravbits/repos/TSB-AD"
DATA = Path.home() / "data/gravbits/tsb-ad/TSB-AD-M/TSB-AD-M"


def test_train_length_reads_tsbad_names_and_rejects_others():
    assert train_length("057_SMD_id_1_Facility_tr_4529_1st_4629.csv") == 4529
    with pytest.raises(ValueError, match="not a TSB-AD file name"):
        train_length("sensor.csv")


def test_quantize_uses_train_stats_clips_and_handles_flat_channels():
    data = np.column_stack([np.r_[np.zeros(50), np.ones(50)], np.full(100, 7.0)])
    data[:50:2, 0] = 1.0  # train part: mean 0.5, std 0.5
    q = quantize(data, 50, clip=4.0)
    assert q.dtype == np.uint8 and q[:, 1].tolist() == [128] * 100  # flat -> middle
    assert q[60, 0] == round((1.0 + 4) / 8 * 255)  # z = +1
    assert quantize(data * 1000, 50).max() <= 255
    with pytest.raises(ValueError, match="train"):
        quantize(data, 0)


@pytest.mark.parametrize("agg", ["sum", "zsum", "zmax"])
def test_unseen_combinations_are_found_and_frozen_beats_online(agg):
    data, labels = joint_anomalies()
    q, test = quantize(data, 1000), slice(1000, None)
    frozen = score(q, 1000, HP(k_max=16, batch=32, mode="frozen", agg=agg))
    online = score(q, 1000, HP(k_max=16, batch=32, mode="online", agg=agg))
    assert frozen.shape == (3000,) and np.isfinite(frozen).all()
    assert auc(frozen[test], labels[test]) > 0.9, agg  # measured 0.95-0.96
    assert auc(online[test], labels[test]) < auc(frozen[test], labels[test])  # online learns it


def test_frozen_mode_keeps_repeated_anomalies_surprising():
    data = regimes(2400)
    for lo in range(1200, 2400, 200):
        data[lo : lo + 40] = [2.0, 1.0, 1.0]  # the same anomaly, six times
    q = quantize(data, 800)
    online = score(q, 800, HP(k_max=16, batch=40, mode="online"))
    frozen = score(q, 800, HP(k_max=16, batch=40, mode="frozen"))
    first, last = slice(1200, 1240), slice(2200, 2240)
    assert online[last].mean() < online[first].mean()  # online learned the anomaly
    assert frozen[last].mean() > 0.9 * frozen[first].mean()  # frozen did not


def test_score_is_deterministic():
    q = quantize(regimes(400), 200)
    assert np.array_equal(score(q, 200, HP(batch=32)), score(q, 200, HP(batch=32)))


def test_hp_rejects_unknown_options():
    with pytest.raises(ValueError, match="mode/agg"):
        HP(mode="sometimes")


def test_compare_ranks_over_exactly_our_files_and_rejects_unknown(tmp_path):
    table = tmp_path / "t.csv"
    table.write_text("file,PCA,KNN,ts_len\na.csv,0.5,0.1,10\nb.csv,0.3,0.3,10\nc.csv,0.9,0.9,10\n")
    ranks = dict(compare({"a.csv": 0.6, "b.csv": 0.4}, table))
    assert ranks == {"gravbits": 0.5, "PCA": 0.4, "KNN": 0.2}  # c.csv and ts_len ignored
    with pytest.raises(ValueError, match="not in"):
        compare({"zzz.csv": 0.1}, table)


def test_file_list_filters_and_fails_on_unknown_list(tmp_path):
    lists = tmp_path / "Datasets/File_List"
    lists.mkdir(parents=True)
    (lists / "X.csv").write_text("file_name\n1_SMD_a.csv\n2_MSL_b.csv\n")
    assert file_list(tmp_path, "X", "SMD") == ["1_SMD_a.csv"]
    assert file_list(tmp_path, str(lists / "X.csv")) == ["1_SMD_a.csv", "2_MSL_b.csv"]  # a path
    with pytest.raises(FileNotFoundError, match="no file list"):
        file_list(tmp_path, "Y")


@pytest.mark.local_data
def test_real_file_is_graded_by_tsbad_metrics():
    from gravbits.tsbad import evaluate_file

    r = evaluate_file(DATA / "065_SMD_id_9_Facility_tr_737_1st_837.csv", REPO, HP(batch=256))
    assert 0.0 <= r["VUS-PR"] <= 1.0 and {"AUC-ROC", "PA-F1", "Standard-F1"} <= set(r)


def test_trained_mode_has_no_cold_start():
    """Frozen mode codes the first batch with an empty model (8 bits per byte), a false alarm
    at the start of every series; trained mode learns the train part first, then scores it."""
    q = quantize(regimes(2000), 1000)
    frozen = score(q, 1000, HP(k_max=16, batch=32, mode="frozen"))
    trained = score(q, 1000, HP(k_max=16, batch=32, mode="trained"))
    normal = slice(200, 1000)
    assert frozen[:32].mean() == 8.0 * 3  # the cold start: raw bytes (measured 1.66x normal)
    assert trained[:32].mean() < 1.1 * trained[normal].mean()  # gone (measured 1.05x)
    assert trained[normal].mean() < 0.6 * 24  # and it did learn (measured 11.4 of 24 raw)
    assert np.array_equal(trained, score(q, 1000, HP(k_max=16, batch=32, mode="trained")))


def test_cli_demo_shows_trained_mode_finding_the_joint_anomalies(capsys):
    from gravbits.cli import main

    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    aucs = {line.split()[0]: float(line.split()[1]) for line in out.splitlines()[3:6]}
    assert set(aucs) == {"online", "frozen", "trained"}
    assert aucs["trained"] > 0.9 and aucs["online"] < aucs["trained"], aucs


def test_delay_embed_layout_is_causal_and_edge_padded():
    from gravbits.tsbad import delay_embed

    x = np.arange(10.0)[:, None]
    e = delay_embed(x, 3, 2)
    assert e.shape == (10, 3)
    assert e[5].tolist() == [5.0, 3.0, 1.0]  # x_t, x_t-2, x_t-4: only the past
    assert e[1].tolist() == [1.0, 0.0, 0.0]  # before the start: the first value
    assert delay_embed(x, 1, 0) is x  # embed=1 is off
    with pytest.raises(ValueError, match="lag must be"):
        delay_embed(x, 3, 0)
    with pytest.raises(ValueError, match="embed >= 1"):
        HP(embed=0)


def test_delay_embedding_finds_a_shape_anomaly_plain_values_miss():
    """A flattened peak keeps every value in range, so one channel alone cannot see it;
    a window of the last cycle (delay embedding) turns it into a new combination."""
    from gravbits.tsbad import delay_embed

    rng, period, n = np.random.default_rng(0), 60, 2000
    x = np.sin(2 * np.pi * np.arange(6000) / period)
    labels = np.zeros(6000, dtype=bool)
    for lo in (2600, 3800, 5000):
        x[lo : lo + period] = np.clip(x[lo : lo + period], -1, 0.4)
        labels[lo : lo + period] = True
    x = (x + rng.normal(0, 0.05, 6000))[:, None]
    hp = HP(mode="trained", agg="sum", smooth=20, k_max=32)
    plain = score(quantize(x, n), n, hp)
    embedded = score(quantize(delay_embed(x, 4, period // 4), n), n, hp)
    a_plain, a_embed = auc(plain[n:], labels[n:]), auc(embedded[n:], labels[n:])
    assert a_embed > 0.9 and a_embed > a_plain + 0.15, (a_plain, a_embed)  # 0.71 vs 0.98 here;
    # plain varies with the noise draw (0.53 in another), embedded stays near 0.98


def test_cluster_ablation_options_are_validated():
    with pytest.raises(ValueError, match="unknown cluster"):
        HP(mode="trained", cluster="dbscan")
    with pytest.raises(ValueError, match="needs mode='trained'"):
        HP(mode="frozen", cluster="kmeans")
    with pytest.raises(ValueError, match="kmeans_k"):
        HP(mode="trained", cluster="recount", kmeans_k=8)


def test_fixed_k_kmeans_never_runs_gravity(monkeypatch):
    import gravbits.online

    data, labels = joint_anomalies()
    q, test = quantize(data, 1000), slice(1000, None)

    def boom(*a, **k):
        raise AssertionError("gravity ran")

    monkeypatch.setattr(gravbits.online, "gravity", boom)
    hp = HP(k_max=16, batch=32, mode="trained", cluster="kmeans", kmeans_k=12)
    s = score(q, 1000, hp)
    assert auc(s[test], labels[test]) > 0.9  # k-means states + the coding model alone
    with pytest.raises(AssertionError, match="gravity ran"):
        score(q, 1000, HP(k_max=16, batch=32, mode="trained", cluster="kmeans"))


def test_kmeans_finds_separated_groups_deterministically():
    rng = np.random.default_rng(1)
    pts = np.vstack([rng.normal(m, 1.0, (200, 2)) for m in (0, 50, 100)])
    c = kmeans(pts, 3)
    assert sorted(np.rint(c[:, 0] / 50).astype(int).tolist()) == [0, 1, 2]
    assert np.array_equal(c, kmeans(pts, 3))
    assert len(kmeans(np.ones((5, 2)), 4)) == 1  # never more centres than distinct points
    with pytest.raises(ValueError, match="kmeans needs"):
        kmeans(np.zeros((0, 2)), 3)


@pytest.mark.parametrize("cluster", ["recount", "kmeans"])
def test_ablation_arms_still_detect_joint_anomalies_and_differ_from_gravity(cluster):
    data, labels = joint_anomalies()
    q, test = quantize(data, 1000), slice(1000, None)
    base = score(q, 1000, HP(k_max=16, batch=32, mode="trained"))
    arm = score(q, 1000, HP(k_max=16, batch=32, mode="trained", cluster=cluster))
    assert np.isfinite(arm).all() and not np.array_equal(arm, base)  # the swap took effect
    assert auc(arm[test], labels[test]) > 0.9  # the coding model alone still finds them
    assert np.array_equal(
        arm, score(q, 1000, HP(k_max=16, batch=32, mode="trained", cluster=cluster))
    )


def test_holdout_bits_prefers_enough_wells_for_the_states():
    """MDL: with 40 distinct states, too few wells code new normal rows worse."""
    rng = np.random.default_rng(4)
    centres = rng.uniform(20, 235, (40, 6))
    x = np.rint(centres[rng.integers(0, 40, 6000)] + rng.normal(0, 1.0, (6000, 6)))
    q = np.clip(x, 0, 255).astype(np.uint8)
    bits = {k: holdout_bits(q, 6000, HP(k_max=k, batch=64)) for k in (4, 16, 64)}
    assert bits[64] < bits[16] < bits[4], bits
    assert holdout_bits(q, 6000, HP(k_max=16)) == bits[16]  # deterministic
    with pytest.raises(ValueError, match="too short"):
        holdout_bits(q, 40, HP())
