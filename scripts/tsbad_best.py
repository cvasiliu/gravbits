"""Print the `gravbits tsbad` flags of the best setting in a tuning folder (highest mean VUS-PR).

Usage: python scripts/tsbad_best.py DIR [N_FILES]
  DIR holds one csv per setting, named by scripts/tsbad_grid.sh (flags with dashes removed,
  e.g. norm_all_mode_frozen_agg_zmax_smooth_10.csv). Only settings that finished all
  N_FILES files count (default: the most files any setting finished). The ranking goes to
  stderr, the winning flags to stdout, so `$(python scripts/tsbad_best.py DIR)` works.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

RENAME = {"kmax": "k-max"}  # flags whose dash tsbad_grid.sh removed from the file name


def flags(stem: str) -> str:
    t = stem.split("_")
    if len(t) % 2:
        raise ValueError(f"not a tsbad_grid.sh result name: {stem}")
    return " ".join(f"--{RENAME.get(k, k)} {v}" for k, v in zip(t[::2], t[1::2], strict=True))


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    runs = {}
    for f in sorted(Path(argv[0]).glob("*.csv")):
        with f.open() as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            runs[f.stem] = [float(r["VUS-PR"]) for r in rows]
    if not runs:
        raise SystemExit(f"no results in {argv[0]}")
    need = int(argv[1]) if len(argv) > 1 else max(map(len, runs.values()))
    done = {k: sum(v) / len(v) for k, v in runs.items() if len(v) >= need}
    if not done:
        raise SystemExit(f"no setting finished {need} files")
    for k, v in sorted(done.items(), key=lambda kv: -kv[1]):
        print(f"{v:.3f}  {k}", file=sys.stderr)
    print(flags(max(done, key=lambda k: done[k])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
