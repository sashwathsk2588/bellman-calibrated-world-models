#!/usr/bin/env bash
# Fetch one V-D4RL setting (64px) from the Hugging Face mirror `conglu/vd4rl`. CLOUD MACHINES ONLY.
#
#   scripts/fetch_vd4rl_hf.sh TASK DATASET
#
#   TASK     walker_walk | cheetah_run
#   DATASET  mixed | medium | medium_expert   (`mixed` is tried under its own name, then as `medium_replay`)
#
# Result: $VD4RL_ROOT/main/TASK/DATASET/64px/*.npz  (VD4RL_ROOT defaults to /data/vd4rl), the layout
# bcwm.data.vd4rl.resolve_dir expects, i.e. the same place scripts/fetch_vd4rl.sh (Google Drive) writes to.
#
# THE MIRROR IS NOT THE FULL DATASET. For cheetah_run/medium it held 100 of the Drive folder's 200 episodes when
# checked (docs/cloud.md, "Data fetch caveats"); what it holds for other settings was never checked, and this script
# fetches whatever the mirror lists, no more. Dataset content is in no cache key (bcwm/pipeline/run.py `cache_keys`),
# so artifacts built from this copy get the same keys as ones built from the Drive copy: use one copy per cache root.
# For that reason the script refuses a destination that already holds an `.npz` the mirror does not list (a
# Drive-only episode), instead of topping the folder up into a mix of the two.
#
# How: the file list comes from the Hub API (`/api/datasets/REPO/tree/main/<folder>`), each file is downloaded with
# curl to a `.part.*` name, checked against the listed size and (for LFS files) the listed sha256, and only then
# renamed to `*.npz`. A file already present with the right size and sha256 is not downloaded again, so a rerun
# resumes. The `.complete` marker is written only when every listed file is present and verified; with the marker,
# a rerun reports the folder and touches no network. Each download is tried VD4RL_RETRIES times (default 3,
# VD4RL_RETRY_WAIT seconds apart, default 10).
#
# Needs: bash, curl, python3 (to read the JSON listing), and sha256sum or shasum.
# Environment: VD4RL_ROOT; VD4RL_HF_REPO (default conglu/vd4rl); VD4RL_HF_BASE (default https://huggingface.co;
# the tests point it at a local server); VD4RL_RETRIES; VD4RL_RETRY_WAIT; VD4RL_ALLOW_LOCAL=1 to run on macOS.
# Exit codes: 0 fetched or already present; 1 refused, the setting is not on the mirror, or a file failed;
# 2 bad arguments.
set -euo pipefail

BASE="${VD4RL_HF_BASE:-https://huggingface.co}"
REPO="${VD4RL_HF_REPO:-conglu/vd4rl}"
ROOT="${VD4RL_ROOT:-/data/vd4rl}"
RETRIES="${VD4RL_RETRIES:-3}"
WAIT="${VD4RL_RETRY_WAIT:-10}"

usage() {
  echo "usage: $0 TASK DATASET" >&2
  exit 2
}

[[ $# -eq 2 ]] || usage
TASK="$1"
DATASET="$2"
[[ "$TASK" =~ ^[A-Za-z0-9_]+$ && "$DATASET" =~ ^[A-Za-z0-9_]+$ ]] || { echo "bad TASK or DATASET name" >&2; exit 2; }
[[ "$RETRIES" =~ ^[1-9][0-9]*$ && "$WAIT" =~ ^[0-9]+$ ]] || { echo "bad VD4RL_RETRIES or VD4RL_RETRY_WAIT" >&2; exit 2; }

# Same rule as scripts/fetch_vd4rl.sh: the data belongs on the cloud machine.
if [[ "${HOME:-}" == /Users/* || "$(uname -s)" == "Darwin" ]]; then
  if [[ "${VD4RL_ALLOW_LOCAL:-0}" != "1" ]]; then
    echo "refusing to run on macOS / under /Users: V-D4RL data belongs on the cloud machine." >&2
    echo "(set VD4RL_ALLOW_LOCAL=1 to override)" >&2
    exit 1
  fi
fi
[[ -n "$ROOT" && "$ROOT" != "/" ]] || { echo "bad VD4RL_ROOT" >&2; exit 2; }

case "$DATASET" in
  mixed | medium_replay) NAMES=(mixed medium_replay) ;;
  *) NAMES=("$DATASET") ;;
esac

count_npz() { find "$1" -maxdepth 1 -type f -name '*.npz' | wc -l | tr -d ' '; }

for name in "${NAMES[@]}"; do
  dest="$ROOT/main/$TASK/$name/64px"
  if [[ -f "$dest/.complete" ]]; then
    echo "already present: $dest"
    echo "npz files: $(count_npz "$dest")"
    exit 0
  fi
done

command -v curl >/dev/null || { echo "curl not found" >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 not found (it reads the JSON file listing)" >&2; exit 1; }
if command -v sha256sum >/dev/null; then
  sha256_of() { sha256sum "$1" | cut -d' ' -f1; }
elif command -v shasum >/dev/null; then
  sha256_of() { shasum -a 256 "$1" | cut -d' ' -f1; }
else
  echo "neither sha256sum nor shasum found" >&2
  exit 1
fi
size_of() { wc -c <"$1" | tr -d ' '; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# list_folder NAME -> $TMP/list.tsv, one "file<TAB>size<TAB>sha256-or-empty" line per *.npz the mirror lists in
# main/TASK/NAME/64px. Follows the API's `Link: <...>; rel="next"` pages. Fails if the folder is not there.
list_folder() {
  local url="$BASE/api/datasets/$REPO/tree/main/vd4rl/main/$TASK/$1/64px" next
  : >"$TMP/list.tsv"
  while [[ -n "$url" ]]; do
    curl --fail --silent --show-error --location --connect-timeout 30 -D "$TMP/headers" -o "$TMP/page.json" "$url" \
      2>"$TMP/curl.err" || return 1
    python3 - "$TMP/page.json" >>"$TMP/list.tsv" <<'PY' || return 1
import json, re, sys
for e in json.load(open(sys.argv[1])):
    name = str(e.get("path", "")).rsplit("/", 1)[-1]
    if e.get("type") != "file" or not name.endswith(".npz"):
        continue
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name):  # the name becomes a local path
        sys.exit(f"unexpected file name in the listing: {name!r}")
    print(name, e["size"], (e.get("lfs") or {}).get("oid", ""), sep="\t")
PY
    next="$(tr -d '\r' <"$TMP/headers" | sed -n 's/^[Ll]ink:.*<\([^>]*\)>; *rel="next".*/\1/p' | head -n 1)"
    url="$next"
  done
  [[ -s "$TMP/list.tsv" ]]
}

NAME=""
for name in "${NAMES[@]}"; do
  if list_folder "$name"; then
    NAME="$name"
    break
  fi
done
if [[ -z "$NAME" ]]; then
  echo "the mirror $REPO lists no npz files for $TASK/$DATASET (tried: ${NAMES[*]}) at $BASE" >&2
  [[ ! -s "$TMP/curl.err" ]] || cat "$TMP/curl.err" >&2
  exit 1
fi

dest="$ROOT/main/$TASK/$NAME/64px"
TOTAL="$(wc -l <"$TMP/list.tsv" | tr -d ' ')"

# One copy per folder: an npz the mirror does not list came from somewhere else.
if [[ -d "$dest" ]]; then
  foreign=()
  while IFS= read -r f; do
    b="$(basename "$f")"
    cut -f1 "$TMP/list.tsv" | grep -qxF -- "$b" || foreign+=("$b")
  done < <(find "$dest" -maxdepth 1 -type f -name '*.npz' | sort)
  if [[ ${#foreign[@]} -gt 0 ]]; then
    echo "refusing: $dest holds ${#foreign[@]} npz file(s) not in the mirror listing (another copy of the data?):" >&2
    printf '  %s\n' "${foreign[@]:0:10}" >&2
    echo "Mixing copies under one cache root is unsafe (dataset content is in no cache key). Use an empty VD4RL_ROOT." >&2
    exit 1
  fi
fi
mkdir -p "$dest"

# verified FILE SIZE SHA: the file exists with the listed size and, where the listing gives one, sha256
verified() {
  [[ -f "$1" && "$(size_of "$1")" == "$2" ]] || return 1
  [[ -z "$3" || "$(sha256_of "$1")" == "$3" ]]
}

echo "source: Hugging Face mirror $REPO, main/$TASK/$NAME/64px, $TOTAL npz files listed -> $dest"
FAILED=0
DONE=0
while IFS=$'\t' read -r file size sha; do
  DONE=$((DONE + 1))
  if verified "$dest/$file" "$size" "$sha"; then
    continue
  fi
  rm -f "$dest/$file"
  part="$dest/.part.$file"
  ok=0
  why="download failed"
  for attempt in $(seq 1 "$RETRIES"); do
    if curl --fail --silent --show-error --location --connect-timeout 30 -o "$part" \
        "$BASE/datasets/$REPO/resolve/main/vd4rl/main/$TASK/$NAME/64px/$file"; then
      if verified "$part" "$size" "$sha"; then
        ok=1
        break
      fi
      why="size or sha256 mismatch (listed: $size bytes, sha256 ${sha:-none})"
    fi
    if [[ "$attempt" -lt "$RETRIES" ]]; then sleep "$WAIT"; fi
  done
  if [[ "$ok" -eq 1 ]]; then
    mv "$part" "$dest/$file"
    echo "[$DONE/$TOTAL] $file"
  else
    rm -f "$part"
    echo "FAILED $file: $why" >&2
    FAILED=$((FAILED + 1))
  fi
done <"$TMP/list.tsv"

if [[ "$FAILED" -gt 0 ]]; then
  echo "$FAILED of $TOTAL files failed; $(count_npz "$dest") verified files kept in $dest (rerun to resume)." >&2
  exit 1
fi
touch "$dest/.complete"
echo "fetched: $dest"
echo "npz files: $(count_npz "$dest")"
