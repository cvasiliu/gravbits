#!/usr/bin/env bash
# Run `gravbits tsbad` once per setting in GRID over one TSB-AD file list; resumable per file.
# Usage: scripts/tsbad_grid.sh LIST FILTER OUTDIR [JOBS]
#   e.g. scripts/tsbad_grid.sh TSB-AD-M-Tuning SMD results/tsbad/tuning-smd 4
# Env: TSBAD_REPO (default ~/data/gravbits/repos/TSB-AD), TSBAD_DATA (default
#      ~/data/gravbits/tsb-ad/TSB-AD-M/TSB-AD-M), GRID (";"-separated `gravbits tsbad` flag sets),
#      PARALLEL=1 runs every setting at once (JOBS processes each), for many-core hosts.
set -euo pipefail
[[ ${1:-} = -h || ${1:-} = --help || $# -lt 3 ]] && { sed -n 2,6p "$0"; exit 0; }
LIST=$1 FILTER=$2 OUTDIR=$3 JOBS=${4:-4}
REPO=${TSBAD_REPO:-$HOME/data/gravbits/repos/TSB-AD}
DATA=${TSBAD_DATA:-$HOME/data/gravbits/tsb-ad/TSB-AD-M/TSB-AD-M}
GRID=${GRID:-"--mode online --agg sum;--mode online --agg zsum;--mode online --agg zmax;--mode frozen --agg sum;--mode frozen --agg zsum;--mode frozen --agg zmax"}
cd "$(dirname "$0")/.."
mkdir -p "$OUTDIR"
IFS=';' read -ra SETS <<<"$GRID"
one() {
  local flags=$1 name
  name=$(echo "$flags" | tr -d '-' | tr ' ' '_' | sed 's/^_//')
  echo "=== $flags -> $OUTDIR/$name.csv"
  # shellcheck disable=SC2086  # flags are word-split on purpose
  uv run gravbits tsbad --repo "$REPO" --data "$DATA" --list "$LIST" --filter "$FILTER" \
    --out "$OUTDIR/$name.csv" --jobs "$JOBS" $flags 2>&1 |
    grep -v -e SyntaxWarning -e 'ompute the integral' -e _warn_prf || true
}
pids=()
for flags in "${SETS[@]}"; do
  if [[ ${PARALLEL:-0} = 1 ]]; then one "$flags" >"$OUTDIR/.log-$(echo "$flags" | tr -dc 'a-z0-9')" & pids+=($!)
  else one "$flags"; fi
done
rc=0
for p in "${pids[@]+"${pids[@]}"}"; do wait "$p" || rc=1; done
exit $rc
