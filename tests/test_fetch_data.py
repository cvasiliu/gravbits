"""scripts/fetch_data.sh, run hermetically against file:// sources."""

# ruff: noqa: S603, S607 -- the tests run this repo's own scripts and git on fixed arguments

from __future__ import annotations

import os
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REMOTE = ROOT / "scripts/fetch_data.sh"


@pytest.fixture
def sources(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    with zipfile.ZipFile(src / "A.zip", "w") as z:
        z.writestr("A/series.csv", "1,2,3\n")
    repo = tmp_path / "repo"
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "f.txt").write_text("x")
    subprocess.run([*git, "add", "f.txt"], check=True)
    subprocess.run([*git, "commit", "-qm", "init"], check=True)
    env = {
        **os.environ,
        "TSBAD_BASE": src.as_uri(),
        "TSBAD_ZIPS": "A.zip",
        "REPOS": f"r={repo.as_uri()}",
        "MIN_FREE_GB": "0",
    }
    return src, tmp_path / "dest", env


def run(dest, stage, env):
    return subprocess.run(
        ["bash", str(REMOTE), str(dest), stage], env=env, capture_output=True, text=True
    )


def test_all_stages_download_unpack_and_verify(sources):
    _, dest, env = sources
    for stage in ("check", "tsbad", "repos", "manifest"):
        r = run(dest, stage, env)
        assert r.returncode == 0, (stage, r.stdout, r.stderr)
    assert (dest / "tsb-ad/A/A/series.csv").read_text() == "1,2,3\n"
    assert (dest / "repos/r/f.txt").exists()
    assert "A.zip: OK" in r.stdout
    assert "repo file://" in (dest / "SOURCES.txt").read_text()


def test_rerun_downloads_nothing_again(sources):
    src, dest, env = sources
    run(dest, "tsbad", env)
    run(dest, "repos", env)
    (src / "A.zip").write_bytes(b"changed upstream")  # a re-download would now fail
    r1, r2 = run(dest, "tsbad", env), run(dest, "repos", env)
    assert (
        r1.returncode == 0 and "present and valid" in r1.stdout and "already unpacked" in r1.stdout
    )
    assert r2.returncode == 0 and "not cloned again" in r2.stdout


def test_corrupt_local_zip_is_fetched_again(sources):
    _, dest, env = sources
    run(dest, "tsbad", env)
    (dest / "tsb-ad/A.zip").write_bytes(b"truncated")
    r = run(dest, "tsbad", env)
    assert r.returncode == 0 and "downloading" in r.stdout
    assert zipfile.is_zipfile(dest / "tsb-ad/A.zip")


def test_invalid_upstream_zip_fails_loudly_and_leaves_nothing(sources):
    src, dest, env = sources
    (src / "A.zip").write_bytes(b"<html>not a zip</html>")
    r = run(dest, "tsbad", env)
    assert r.returncode != 0 and "not a valid zip" in r.stdout
    assert not list((dest / "tsb-ad").glob("A.zip*"))


def test_check_refuses_when_space_is_short(sources):
    _, dest, env = sources
    r = run(dest, "check", {**env, "MIN_FREE_GB": "999999999"})
    assert r.returncode != 0 and "not enough space" in r.stdout
