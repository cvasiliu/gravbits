#!/usr/bin/env bash
# Download the benchmark data into $1, idempotently.
# Usage: fetch_data.sh DEST STAGE.
# STAGE: check | tsbad | repos | manifest. Sources can be overridden (the tests use file://).
set -euo pipefail

DEST=${1:?usage: fetch_data.sh DEST STAGE}
STAGE=${2:?usage: fetch_data.sh DEST STAGE}
MIN_FREE_GB=${MIN_FREE_GB:-5}
TSBAD_BASE=${TSBAD_BASE:-https://www.thedatum.org/datasets}
TSBAD_ZIPS=${TSBAD_ZIPS:-TSB-AD-M.zip TSB-AD-U.zip}
# name=url pairs, cloned shallow. TSB-AD: the benchmark's own evaluation code (VUS-PR);
# OmniAnomaly: raw SMD (train/test/labels).
REPOS=${REPOS:-TSB-AD=https://github.com/TheDatumOrg/TSB-AD.git OmniAnomaly=https://github.com/NetManAIOps/OmniAnomaly.git}

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }

stage_check() {
  for t in curl git unzip; do command -v "$t" >/dev/null || { echo "missing tool: $t"; exit 1; }; done
  mkdir -p "$DEST"
  free_kb=$(df -Pk "$DEST" | awk 'NR == 2 { print $4 }')
  echo "dest $DEST: $((free_kb / 1024 / 1024)) GB free (need $MIN_FREE_GB)"
  ((free_kb >= MIN_FREE_GB * 1024 * 1024)) || { echo "not enough space on $DEST"; exit 1; }
}

stage_tsbad() {
  mkdir -p "$DEST/tsb-ad"
  for z in $TSBAD_ZIPS; do
    zip="$DEST/tsb-ad/$z" out="$DEST/tsb-ad/${z%.zip}"
    if [[ -f "$zip" ]] && unzip -tq "$zip" >/dev/null 2>&1; then
      echo "$z: present and valid, not downloaded again"
    else
      echo "$z: downloading"
      rm -f "$zip"  # invalid or absent; a .part from an interrupted run resumes once
      curl -fsSL -C - -o "$zip.part" "$TSBAD_BASE/$z" ||
        { rm -f "$zip.part" && curl -fsSL -o "$zip.part" "$TSBAD_BASE/$z"; }
      unzip -tq "$zip.part" >/dev/null || { rm -f "$zip.part"; echo "$z: not a valid zip"; exit 1; }
      mv "$zip.part" "$zip"
    fi
    if [[ -f "$out/.unpacked" ]]; then
      echo "$z: already unpacked"
    else
      rm -rf "$out.tmp" && mkdir -p "$out.tmp"
      unzip -q "$zip" -d "$out.tmp"
      rm -rf "$out" && mv "$out.tmp" "$out" && touch "$out/.unpacked"
      echo "$z: unpacked $(find "$out" -type f ! -name .unpacked | wc -l | tr -d ' ') files"
    fi
  done
}

stage_repos() {
  mkdir -p "$DEST/repos"
  for pair in $REPOS; do
    name=${pair%%=*} url=${pair#*=} dir="$DEST/repos/${pair%%=*}"
    if [[ -d "$dir/.git" ]]; then
      echo "$name: present at $(git -C "$dir" rev-parse --short HEAD), not cloned again"
    else
      rm -rf "$dir.tmp"
      git clone --quiet --depth 1 "$url" "$dir.tmp" && mv "$dir.tmp" "$dir"
      echo "$name: cloned at $(git -C "$dir" rev-parse --short HEAD)"
    fi
  done
}

stage_manifest() {
  {
    echo "# gravbits benchmark data, written $(date -u +%FT%TZ) by scripts/fetch_data.sh"
    echo "# licenses: TSB-AD data per dataset (see its README); TSB-AD code Apache-2.0;"
    echo "# OmniAnomaly/SMD MIT"
    for z in $TSBAD_ZIPS; do echo "zip  $TSBAD_BASE/$z"; done
    for pair in $REPOS; do echo "repo ${pair#*=} $(git -C "$DEST/repos/${pair%%=*}" rev-parse HEAD)"; done
  } >"$DEST/SOURCES.txt"
  (cd "$DEST" && sha256 tsb-ad/*.zip >SHA256SUMS && sha256 -c SHA256SUMS)
  du -sh "$DEST"
}

"stage_$STAGE"
