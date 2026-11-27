"""TSB-AD adapter: naming, quantisation, scoring modes, comparison table, file lists."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gravbits.experiments import auc
from gravbits.synthetic import joint_anomalies, regimes
from gravbits.tsbad import HP, compare, file_list, quantize, score, train_length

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
