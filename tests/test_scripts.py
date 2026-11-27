"""Helper script: tsbad_best.py (pick the tuning winner)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


best = script("tsbad_best")


def test_flags_round_trip_tsbad_grid_names():
    assert best.flags("norm_all_mode_frozen_agg_zmax_smooth_10") == (
        "--norm all --mode frozen --agg zmax --smooth 10"
    )
    assert best.flags("mode_frozen_kmax_128") == "--mode frozen --k-max 128"
    with pytest.raises(ValueError, match="not a tsbad_grid"):
        best.flags("mode_frozen_agg")


def test_best_picks_highest_mean_among_complete_settings(tmp_path, capsys):
    def write(name, values):
        rows = "".join(f"f{i}.csv,{v}\n" for i, v in enumerate(values))
        (tmp_path / f"{name}.csv").write_text("file,VUS-PR\n" + rows)

    write("mode_online_agg_sum", [0.1, 0.2])
    write("mode_frozen_agg_sum", [0.4, 0.5])
    write("mode_frozen_agg_zmax", [0.9])  # unfinished: must not win
    assert best.main([str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "--mode frozen --agg sum"
    with pytest.raises(SystemExit, match="no results"):
        best.main([str(tmp_path / "empty")])
