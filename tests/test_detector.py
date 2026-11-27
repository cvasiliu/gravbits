"""Detector (fit a normal period, score live rows) and the `gravbits score` command."""

from __future__ import annotations

import numpy as np
import pytest

from gravbits.cli import main
from gravbits.detector import Detector, read_csv
from gravbits.synthetic import joint_anomalies, regimes

SMALL = {"k_max": 16, "batch": 32, "smooth": 10}


@pytest.fixture(scope="module")
def stream():
    """(data, labels): read-only; every test fits its own detector (scoring is stateful)."""
    return joint_anomalies()


def test_finds_and_explains_joint_anomalies(stream):
    data, labels = stream
    r = Detector(**SMALL).fit(data[:1000]).score(data[1000:])
    anom = labels[1000:]
    assert (r.alert & anom).sum() >= 0.85 * anom.sum()  # measured 110 / 120
    assert (r.alert & ~anom).mean() < 0.03  # measured 21 / 1880 = 1.1%
    assert np.mean(r.top[anom] == 1) > 0.9  # channel 1 is the one out of place (119 / 120)
    assert r.parts.shape == (2000, 3) and r.score.shape == (2000,)


def test_threshold_holds_on_new_normal_data():
    x = regimes(6000, seed=3)
    det = Detector(**SMALL).fit(x[:2000])
    assert det.score(x[2000:]).alert.mean() < 0.01  # quantile 0.999 on held-out rows


def test_streaming_in_chunks_equals_one_call(stream):
    data, _ = stream
    a = Detector(**SMALL).fit(data[:1000])
    b = Detector(**SMALL).fit(data[:1000])
    whole = a.score(data[1000:])
    parts = [b.score(data[lo : lo + 77]) for lo in range(1000, 3000, 77)]  # odd chunk size
    assert np.array_equal(whole.score, np.concatenate([p.score for p in parts]))
    assert np.array_equal(whole.top, np.concatenate([p.top for p in parts]))


def test_save_load_round_trip_continues_identically(tmp_path, stream):
    data, _ = stream
    det = Detector(**SMALL).fit(data[:1000])
    det.save(tmp_path / "m.npz")
    loaded = Detector.load(tmp_path / "m.npz")
    a, b = det.score(data[1000:]), loaded.score(data[1000:])
    assert np.array_equal(a.score, b.score) and np.array_equal(a.alert, b.alert)
    assert loaded.threshold == det.threshold and loaded.smooth == det.smooth


def test_load_rejects_unknown_formats(tmp_path):
    np.savez(tmp_path / "bad.npz", meta=np.array('{"format": 99}'))
    with pytest.raises(ValueError, match="unknown model format"):
        Detector.load(tmp_path / "bad.npz")


def test_bad_input_fails_loudly(stream):
    data, _ = stream
    det = Detector(**SMALL).fit(data[:1000])
    gap = data[1000:1100].copy()
    gap[7, 2] = np.nan
    with pytest.raises(ValueError, match="row 7, channel 2"):
        det.score(gap)
    with pytest.raises(ValueError, match="expected 3 channels"):
        det.score(data[:10, :2])
    with pytest.raises(ValueError, match="at least"):
        Detector(**SMALL).fit(data[:50])
    with pytest.raises(ValueError, match="fit or load"):
        Detector().score(data[:10])
    with pytest.raises(ValueError, match="nothing to save"):
        Detector().save(str(data.shape))  # never written: fails before touching the path


def write_csv(path, data, with_time=True):
    head = (["timestamp"] if with_time else []) + ["cpu", "mem", "net"]
    lines = [",".join(head)]
    for i, r in enumerate(data):
        lines.append(",".join(([f"t{i}"] if with_time else []) + [f"{v:.4f}" for v in r]))
    path.write_text("\n".join(lines) + "\n")


def test_cli_score_fit_save_then_load(tmp_path, capsys):
    data, labels = joint_anomalies()
    write_csv(tmp_path / "t.csv", data)
    common = ["--time-column", "timestamp", "--smooth", "10"]
    assert (
        main(
            [
                "score",
                str(tmp_path / "t.csv"),
                "--train-rows",
                "1000",
                "--save",
                str(tmp_path / "m.npz"),
                "--out",
                str(tmp_path / "s.csv"),
                *common,
            ]
        )
        == 0
    )
    out = (tmp_path / "s.csv").read_text().splitlines()
    assert out[0] == "row,time,score,alert,top_channel,top_z" and len(out) == 2001
    assert out[1].startswith("1001,t1000,")
    alerts = [line.split(",") for line in out[1:] if line.split(",")[3] == "1"]
    assert sum(a[4] == "mem" for a in alerts) > len(alerts) / 2  # the explanation
    assert "rows scored" in capsys.readouterr().err
    assert (
        main(
            [
                "score",
                str(tmp_path / "t.csv"),
                "--load",
                str(tmp_path / "m.npz"),
                "--out",
                str(tmp_path / "s2.csv"),
                *common,
            ]
        )
        == 0
    )
    assert len((tmp_path / "s2.csv").read_text().splitlines()) == 3001  # every row


def test_cli_score_rejects_bad_arguments_and_input_cleanly(tmp_path, capsys):
    write_csv(tmp_path / "t.csv", regimes(400), with_time=False)
    for args in ([], ["--train-rows", "200", "--load", "m.npz"]):
        with pytest.raises(SystemExit):
            main(["score", str(tmp_path / "t.csv"), *args])
    with pytest.raises(SystemExit):
        main(["score", str(tmp_path / "t.csv"), "--train-rows", "400"])  # nothing left
    write_csv(tmp_path / "t.csv", regimes(400))  # a text column, not declared
    with pytest.raises(SystemExit):
        main(["score", str(tmp_path / "t.csv"), "--train-rows", "200"])
    assert "column 'timestamp' is not a number" in capsys.readouterr().err  # no traceback


def test_read_csv_names_the_bad_cell(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("cpu,mem\n1,2\n3,oops\n")
    with pytest.raises(ValueError, match=r"x.csv:3: column 'mem' is not a number: 'oops'"):
        read_csv(p)
    p.write_text("cpu,mem\n1,2,3\n")
    with pytest.raises(ValueError, match="3 cells, header has 2"):
        read_csv(p)
    with pytest.raises(ValueError, match="no column 'time'"):
        read_csv(tmp_path / "x.csv", "time")
    write_csv(p, regimes(5), with_time=False)
    names, times, data = read_csv(p)
    assert names == ["cpu", "mem", "net"] and times is None and data.shape == (5, 3)
