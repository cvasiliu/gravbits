#!/usr/bin/env bash
# Run the gravbits demo locally: hidden joint anomalies in synthetic telemetry, AUC per mode.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: ./run_me.sh [--seed N]
  Syncs the uv environment, then runs `gravbits demo`: three channels switching between two
  operating states, with three hidden anomalies that are normal channel by channel but never
  occur together. Prints the detection AUC of each scoring mode.
  -h, --help  show this help
USAGE
}

case "${1:-}" in -h | --help) usage; exit 0 ;; esac
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "run_me.sh: uv is required (https://docs.astral.sh/uv/)" >&2; exit 1; }
uv sync --quiet
exec uv run gravbits demo "$@"
