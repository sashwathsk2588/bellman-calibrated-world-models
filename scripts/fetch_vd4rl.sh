#!/usr/bin/env bash
# Fetch one V-D4RL setting (64px) from the public Google Drive folder. CLOUD MACHINES ONLY.
#
#   scripts/fetch_vd4rl.sh TASK DATASET [--all]
#
#   TASK     walker_walk | cheetah_run
#   DATASET  mixed | medium | medium_expert   (for `mixed` the folder may be called `medium_replay`)
#   --all    keep the whole downloaded Drive tree (in $VD4RL_ROOT/_gdown_stage) instead of deleting it
#
# Result: $VD4RL_ROOT/main/TASK/DATASET/64px/*.npz  (VD4RL_ROOT defaults to /data/vd4rl), the layout
# bcwm.data.vd4rl.resolve_dir expects. Prints the number of npz files.
#
# `gdown --folder` cannot fetch a sub-folder by path, so the whole Drive folder is downloaded into a staging
# directory, the one wanted directory is moved out, and the staging directory is deleted. Budget the disk
# for the full folder. Extra gdown flags can be passed in GDOWN_ARGS (e.g. GDOWN_ARGS="--remaining-ok").
# See docs/cloud.md: the exact Drive layout is unverified.
set -euo pipefail

FOLDER_ID="15HpW6nlJexJP5A4ygGk-1plqt9XdcWGI"
ROOT="${VD4RL_ROOT:-/data/vd4rl}"

usage() {
  echo "usage: $0 TASK DATASET [--all]" >&2
  exit 2
}

KEEP_ALL=0
POS=()
for arg in "$@"; do
  case "$arg" in
    --all) KEEP_ALL=1 ;;
    -*) usage ;;
    *) POS+=("$arg") ;;
  esac
done
[[ ${#POS[@]} -eq 2 ]] || usage
TASK="${POS[0]}"
DATASET="${POS[1]}"
[[ "$TASK" =~ ^[A-Za-z0-9_]+$ && "$DATASET" =~ ^[A-Za-z0-9_]+$ ]] || { echo "bad TASK or DATASET name" >&2; exit 2; }

# The laptop must never download the data (8 GB RAM, tight disk).
if [[ "${HOME:-}" == /Users/* || "$(uname -s)" == "Darwin" ]]; then
  if [[ "${VD4RL_ALLOW_LOCAL:-0}" != "1" ]]; then
    echo "refusing to run on macOS / under /Users: V-D4RL data belongs on the cloud machine." >&2
    echo "(set VD4RL_ALLOW_LOCAL=1 to override; do not do this on the laptop)" >&2
    exit 1
  fi
fi
[[ -n "$ROOT" && "$ROOT" != "/" ]] || { echo "bad VD4RL_ROOT" >&2; exit 2; }

case "$DATASET" in
  mixed | medium_replay) NAMES=(mixed medium_replay) ;;
  *) NAMES=("$DATASET") ;;
esac

count_npz() { find "$1" -type f -name '*.npz' | wc -l | tr -d ' '; }

# Already fetched?
for name in "${NAMES[@]}"; do
  dest="$ROOT/main/$TASK/$name/64px"
  if [[ -d "$dest" && "$(count_npz "$dest")" -gt 0 ]]; then
    echo "already present: $dest"
    echo "npz files: $(count_npz "$dest")"
    exit 0
  fi
done

command -v gdown >/dev/null || { echo "gdown not found (pip install gdown)" >&2; exit 1; }

STAGE="$ROOT/_gdown_stage"
mkdir -p "$STAGE"

# The whole Drive folder is downloaded (its size is unknown): warn when the free space looks small.
MIN_FREE_GB="${VD4RL_MIN_FREE_GB:-50}"
FREE_GB=$(( $(df -Pk "$ROOT" | awk 'NR == 2 { print $4 }') / 1048576 ))
echo "free space on $ROOT: ${FREE_GB} GB"
if [[ "$FREE_GB" -lt "$MIN_FREE_GB" ]]; then
  echo "WARNING: under ${MIN_FREE_GB} GB free; the full Drive folder may not fit (continuing; set VD4RL_MIN_FREE_GB to change the threshold)." >&2
fi
# shellcheck disable=SC2206  # GDOWN_ARGS is deliberately word-split
EXTRA=(${GDOWN_ARGS:-})
echo "downloading Google Drive folder $FOLDER_ID into $STAGE ..."
gdown --folder "https://drive.google.com/drive/folders/$FOLDER_ID" -O "$STAGE" ${EXTRA[@]+"${EXTRA[@]}"}

first_match() { { "$@" || true; } | head -n 1; }

# Recombine split zips ("X.zip" + "X.z01 X.z02 ..." from `zip -s`, or "X.zip.001 X.zip.002 ...") and unzip.
unpack_archives() {
  local ddir="$1" z base first
  while IFS= read -r z; do
    base="${z%.zip}"
    if compgen -G "$base.z[0-9][0-9]" >/dev/null; then
      echo "recombining split zip (zip -s 0): $z"
      zip -s 0 "$z" --out "$base.joined.zip" >/dev/null
      unzip -q -o "$base.joined.zip" -d "$(dirname "$z")"
      rm -f "$base.joined.zip"
    else
      echo "unzipping: $z"
      unzip -q -o "$z" -d "$(dirname "$z")"
    fi
  done < <(find "$ddir" -type f -name '*.zip' ! -name '*.joined.zip' | sort)
  while IFS= read -r first; do
    base="${first%.001}"
    echo "recombining split parts (cat): $base.*"
    cat "$base".[0-9][0-9][0-9] >"$base.joined.zip"
    unzip -q -o "$base.joined.zip" -d "$(dirname "$base")"
    rm -f "$base.joined.zip"
  done < <(find "$ddir" -type f -name '*.zip.001' | sort)
}

FOUND=0
for name in "${NAMES[@]}"; do
  ddir="$(first_match find "$STAGE" -type d -path "*/main/$TASK/$name")"
  [[ -n "$ddir" ]] || continue
  unpack_archives "$ddir"
  src="$(first_match find "$ddir" -type d -name 64px)"
  if [[ -z "$src" || "$(count_npz "$src")" -eq 0 ]]; then
    npz="$(first_match find "$ddir" -type f -name '*.npz')"  # flat archive: take the directory holding the npz files
    [[ -n "$npz" ]] && src="$(dirname "$npz")"
  fi
  if [[ -z "$src" || "$(count_npz "$src")" -eq 0 ]]; then
    echo "found $ddir but no npz episodes in it" >&2
    continue
  fi
  dest="$ROOT/main/$TASK/$name/64px"
  mkdir -p "$ROOT/main/$TASK/$name"
  rm -rf "$dest"
  mv "$src" "$dest"
  echo "fetched: $dest"
  echo "npz files: $(count_npz "$dest")"
  FOUND=1
done

if [[ "$FOUND" -eq 0 ]]; then
  echo "no main/$TASK/${NAMES[*]}/64px found in the download; the Drive layout differs from what this script expects." >&2
  echo "downloaded tree (kept in $STAGE):" >&2
  find "$STAGE" -maxdepth 5 | head -n 60 >&2
  exit 1
fi

if [[ "$KEEP_ALL" -eq 1 ]]; then
  echo "kept the full download in $STAGE"
else
  rm -rf "$STAGE"
fi
