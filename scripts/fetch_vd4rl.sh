#!/usr/bin/env bash
# Fetch one V-D4RL setting (64px) from the public Google Drive folder. CLOUD MACHINES ONLY.
#
#   scripts/fetch_vd4rl.sh TASK DATASET [--folder-id ID]
#   scripts/fetch_vd4rl.sh TASK DATASET --whole-folder [--all]
#
#   TASK     walker_walk | cheetah_run
#   DATASET  mixed | medium | medium_expert   (`mixed` is the Drive folder `medium_replay`)
#   --folder-id ID  Drive folder id of main/TASK/DATASET/64px, for a setting not in folder_id_for below
#   --whole-folder  old behaviour: download the WHOLE V-D4RL Drive folder (every task, dataset and resolution,
#                   tens of GB) into $VD4RL_ROOT/_gdown_stage and move the wanted directory out. It sends thousands
#                   of requests, which is what got Google Drive to refuse downloads ("Cannot retrieve the public
#                   link of the file ... or have had many accesses"), so use it only to discover a missing id.
#   --all           with --whole-folder: keep the whole downloaded tree instead of deleting it
#
# Result: $VD4RL_ROOT/main/TASK/DATASET/64px/*.npz  (VD4RL_ROOT defaults to /data/vd4rl), the layout
# bcwm.data.vd4rl.resolve_dir expects. Prints the number of npz files.
#
# Default mode downloads only the one 64px folder, by its Drive id, with `gdown --folder --continue`, retried
# VD4RL_RETRIES times (default 3, VD4RL_RETRY_WAIT seconds apart, default 60): Drive refuses individual files under
# load, and `--continue` keeps the files already fetched. A `.complete` marker is written only after an attempt
# that gdown reports as successful, so a partial folder is resumed on the next run instead of being reported as
# present. Extra gdown flags can be passed in GDOWN_ARGS.
set -euo pipefail

ROOT_FOLDER_ID="15HpW6nlJexJP5A4ygGk-1plqt9XdcWGI"
ROOT="${VD4RL_ROOT:-/data/vd4rl}"

# Drive folder ids of main/TASK/DATASET/64px, read off the `gdown --folder` listing of ROOT_FOLDER_ID on a Runpod
# box (2026-11-07). cheetah_run/medium was checked file by file: its 200 episode names include all 100 of the
# Hugging Face mirror (conglu/vd4rl). The others are taken from the listing order (each 64px folder follows its
# dataset folder). walker_walk was not listed before Drive started refusing requests: pass --folder-id.
folder_id_for() {
  case "$1/$2" in
    cheetah_run/medium) echo "1HGyl7qixUn6K2-_A6M8f8F0puytP100t" ;;
    cheetah_run/medium_expert) echo "1zbAqR0gYBNG2W-F5_ItweCGg6_YHpZ7o" ;;
    cheetah_run/mixed | cheetah_run/medium_replay) echo "1xAcRdQHgZlcs2tTcLQNOT_wMO-bm3w44" ;;
    *) echo "" ;;
  esac
}

usage() {
  echo "usage: $0 TASK DATASET [--folder-id ID]   or   $0 TASK DATASET --whole-folder [--all]" >&2
  exit 2
}

KEEP_ALL=0
WHOLE=0
FOLDER_ID=""
POS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --all) KEEP_ALL=1 ;;
    --whole-folder) WHOLE=1 ;;
    --folder-id) [[ $# -ge 2 ]] || usage; FOLDER_ID="$2"; shift ;;
    -*) usage ;;
    *) POS+=("$1") ;;
  esac
  shift
done
[[ ${#POS[@]} -eq 2 ]] || usage
TASK="${POS[0]}"
DATASET="${POS[1]}"
[[ "$TASK" =~ ^[A-Za-z0-9_]+$ && "$DATASET" =~ ^[A-Za-z0-9_]+$ ]] || { echo "bad TASK or DATASET name" >&2; exit 2; }
[[ -z "$FOLDER_ID" || "$FOLDER_ID" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "bad --folder-id" >&2; exit 2; }
[[ "$KEEP_ALL" -eq 0 || "$WHOLE" -eq 1 ]] || { echo "--all only applies to --whole-folder" >&2; exit 2; }
[[ -z "$FOLDER_ID" || "$WHOLE" -eq 0 ]] || { echo "--folder-id and --whole-folder are exclusive" >&2; exit 2; }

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

# Already fetched? A folder without the marker is a partial download (or a --whole-folder result from before the
# marker existed) and is resumed below.
for name in "${NAMES[@]}"; do
  dest="$ROOT/main/$TASK/$name/64px"
  if [[ -f "$dest/.complete" ]]; then
    echo "already present: $dest"
    echo "npz files: $(count_npz "$dest")"
    exit 0
  fi
done

command -v gdown >/dev/null || { echo "gdown not found (pip install gdown)" >&2; exit 1; }
# shellcheck disable=SC2206  # GDOWN_ARGS is deliberately word-split
EXTRA=(${GDOWN_ARGS:-})

# ------------------------------------------------------------------ default: one folder, by id
if [[ "$WHOLE" -eq 0 ]]; then
  [[ -n "$FOLDER_ID" ]] || FOLDER_ID="$(folder_id_for "$TASK" "$DATASET")"
  if [[ -z "$FOLDER_ID" ]]; then
    echo "no known Drive folder id for main/$TASK/$DATASET/64px." >&2
    echo "Find it in the Drive web UI (open the folder; the id is the last part of its URL), or in the" >&2
    echo "'Retrieving folder <id> 64px' lines of a --whole-folder run's output, then pass --folder-id ID." >&2
    exit 2
  fi
  # `mixed` lands under its Drive name, medium_replay (resolve_dir accepts both)
  dest="$ROOT/main/$TASK/${NAMES[${#NAMES[@]}-1]}/64px"
  mkdir -p "$dest"
  RETRIES="${VD4RL_RETRIES:-3}"
  WAIT="${VD4RL_RETRY_WAIT:-60}"
  log="$ROOT/.fetch_${TASK}_${DATASET}.log"
  for attempt in $(seq 1 "$RETRIES"); do
    echo "attempt $attempt/$RETRIES: gdown --folder $FOLDER_ID -> $dest"
    # gdown may report per-file failures and still exit 0, so a clean attempt also needs a log with none of them
    if gdown --folder --continue "https://drive.google.com/drive/folders/$FOLDER_ID" -O "$dest" \
        ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$log" && ! grep -q "Failed to download" "$log" \
        && [[ "$(count_npz "$dest")" -gt 0 ]]; then
      touch "$dest/.complete"
      echo "fetched: $dest"
      echo "npz files: $(count_npz "$dest")"
      exit 0
    fi
    echo "attempt $attempt left $(count_npz "$dest") npz files; Drive may be rate-limiting this machine." >&2
    if [[ "$attempt" -lt "$RETRIES" ]]; then sleep "$WAIT"; fi
  done
  echo "gave up after $RETRIES attempts with $(count_npz "$dest") npz files in $dest (kept; rerun to resume)." >&2
  echo "If Drive keeps refusing, wait for its quota to reset (often a day) or see docs/cloud.md Step 2." >&2
  exit 1
fi

# ------------------------------------------------------------------ --whole-folder (old behaviour)
STAGE="$ROOT/_gdown_stage"
mkdir -p "$STAGE"

MIN_FREE_GB="${VD4RL_MIN_FREE_GB:-50}"
FREE_GB=$(( $(df -Pk "$ROOT" | awk 'NR == 2 { print $4 }') / 1048576 ))
echo "free space on $ROOT: ${FREE_GB} GB"
if [[ "$FREE_GB" -lt "$MIN_FREE_GB" ]]; then
  echo "WARNING: under ${MIN_FREE_GB} GB free; the full Drive folder may not fit (continuing; set VD4RL_MIN_FREE_GB to change the threshold)." >&2
fi
echo "downloading Google Drive folder $ROOT_FOLDER_ID into $STAGE ..."
gdown --folder "https://drive.google.com/drive/folders/$ROOT_FOLDER_ID" -O "$STAGE" ${EXTRA[@]+"${EXTRA[@]}"}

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
  touch "$dest/.complete"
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
