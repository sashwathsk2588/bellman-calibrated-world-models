"""Re-score saved torso-zz traces (`zz_sigma*.npz`, run A / G1) on the one shared flip rule, CPU only, one CSV row
per trace file.

    python scripts/rescore_traces.py --traces /workspace/runs/bc_noise/s0 --out /root/rescore-A.csv --old-csv runs/bc_noise/s0.csv
    python scripts/rescore_traces.py --traces /workspace/runs/bc_g1/s0 --out /root/rescore-G1.csv --old-csv runs/bc_g1/s0.csv

Run both from the repo root. The old CSVs are the in-repo copies; only G1's is confirmed on the volume.
`--old-csv` is optional; without it the rows carry the new rates only.

What it re-scores. `scripts/bc_frozen_latents.py --save-dir` wrote, per (feat_noise, step) cell,
`zz_sigma{sigma:g}_{step:07d}.npz` holding `score` (one normalized score per eval episode) and `ep0000`, `ep0001`,
... (one float32 torso-zz trace per episode). Run A and G1 labelled those episodes under the rule of their day
(median zz < 0.5 over the last 50), so their `flip_rate` is incomparable with anything scored under
`bcwm.eval.flips.FLIP_RULE`, in no guaranteed direction. This script re-labels every saved episode under
`FLIP_RULE` and writes `ROW_FIELDS`.

Why `scripts/rescore_flips.py` can't do this. It reads `metrics.jsonl` rows, never traces, and it enforces the
shared rule rather than re-applying it: a row scored under another rule is refused (exit 2). Only the traces can
be re-labelled.

The labels come from `bc_frozen_latents.episode_flags` and `summarize`, imported, never copied, so each row
means what a fresh `bc_frozen_latents` row on current code would, exactly so on the saved float32 traces (a fresh
run labels the live float64 zz, so a tail median within float32 rounding of the threshold could differ).

`--old-csv` joins the run's old `bc_frozen_latents` CSV one-to-one on (feat_noise, step) and adds `old_flip_rate`
and `old_on_back_rate`. The score match is what proves each trace file is the checkpoint its old row describes. A
trace with no old row, an old row with no trace, a duplicate key on either side, or a mean score off by more than
`tol` is a `CheckpointMismatch`: exit 3, nothing written.

No rewards, no proxy. The `.npz` holds no rewards, so the shared rule's reward proxy (used when the zz trace is not
finite) is unavailable. A non-finite or empty trace is therefore an error naming the file and episode key, never a
silent proxy label. A finite trace never reads the reward, so `episode_flags` gets `{"reward": None}`.

A file that cannot be read (truncated or corrupt) is refused, naming it. So is a `zz_sigma*.npz` whose name
does not parse as `zz_sigma{sigma}_{step}.npz`, rather than being skipped.

Pairing. `score[j]` belongs to `ep{j:04d}`. The `ep*` keys must be exactly `ep0000` ... `ep{n-1:04d}` with
`n == len(score)`; a gap, an extra key or a count mismatch (a partially written file) is refused, naming the file.

The `s0/` trap. G1's traces are in `/workspace/runs/bc_g1/s0/`, not `/workspace/runs/bc_g1/`. The parent holds
`s0/` beside `s0.csv`, `s0.curve.csv`, `s0.log` and `s0.scales.json`, so pointed at the parent this finds no `.npz`.
It then exits 2 naming `s0/` rather than reporting 0 rows.

The volume mounts read-write. Output goes only to `--out`, and an `--out` inside `--traces` is refused before
anything is read.

Prerequisites. Run from a checkout that contains this script, i.e. `main` at or after its merge, not the runs' own
commit. Use the same Python environment `bc_frozen_latents.py` needs (jax, optax, bcwm installed), because
importing it pulls those in. No rendering is needed (`MUJOCO_GL` may be unset) and no GPU.

Exit 0 = rows written; 2 = a refused `--out`, no traces, or a trace file that fails the checks above (message on
stderr, nothing written); 3 = `--old-csv` checkpoint mismatch (nothing written).
"""
import argparse
import csv
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bc_frozen_latents  # noqa: E402  (sibling script: the labelling functions)

from bcwm.eval.flips import FLIP_RULE  # noqa: E402

TRACE_RE = re.compile(r"zz_sigma(?P<sigma>[^_]+)_(?P<step>\d+)\.npz$")
ROW_FIELDS = ("feat_noise", "step", "n_episodes", "score", "flip_rate", "on_back_rate", "score_unflipped",
              "score_flipped", "n_unflipped", "flip_rule")
_EP_RE = re.compile(r"ep\d+$")
OLD_FIELDS = ("old_flip_rate", "old_on_back_rate")


class CheckpointMismatch(ValueError):
    """A trace row and the old CSV do not describe the same set of checkpoints (exit 3)."""


def rescore_file(path: Path) -> dict:
    """One row (`ROW_FIELDS`) from one trace file, labelled on `FLIP_RULE`. `ValueError` names the file (and the
    episode key) on a non-finite or empty trace, or when the `ep*` keys are not exactly `ep0000`..`ep{n-1}`."""
    path = Path(path)
    m = TRACE_RE.search(path.name)
    if m is None:
        raise ValueError(f"{path.name}: not a zz_sigma{{sigma}}_{{step}}.npz trace file")
    try:
        z = np.load(path)
    except (zipfile.BadZipFile, EOFError, OSError, ValueError) as e:
        raise ValueError(f"{path.name}: cannot read the trace file ({type(e).__name__}: {e})") from e
    with z:
        if "score" not in z.files:
            raise ValueError(f"{path.name}: no 'score' array")
        scores = np.asarray(z["score"], np.float64)
        keys = sorted(k for k in z.files if _EP_RE.match(k))
        expected = [f"ep{j:04d}" for j in range(scores.size)]
        if keys != expected:
            raise ValueError(f"{path.name}: {scores.size} scores but episode keys {keys[:3]}{'...' if len(keys) > 3 else ''} "
                             f"({len(keys)}); expected exactly ep0000..ep{scores.size - 1:04d}")
        flags = []
        for k in expected:
            zz = np.asarray(z[k], np.float64)
            if not (zz.size and np.all(np.isfinite(zz))):
                raise ValueError(f"{path.name}: {k} trace is empty or not finite (the .npz holds no rewards, "
                                 "so there is no proxy label)")
            flags.append(bc_frozen_latents.episode_flags({"reward": None}, zz))
    row = {"feat_noise": float(m["sigma"]), "step": int(m["step"]), **bc_frozen_latents.summarize(scores, flags),
           "flip_rule": FLIP_RULE}
    return {k: row[k] for k in ROW_FIELDS}


def rescore_dir(d: Path) -> list[dict]:
    """Rows for every `zz_sigma*.npz` in `d`, sorted by (feat_noise, step). `ValueError` if there are none, naming
    `d/s0` when that is where they are."""
    d = Path(d)
    files = sorted(d.glob("zz_sigma*.npz"))
    bad = [p.name for p in files if not TRACE_RE.search(p.name)]
    if bad:
        raise ValueError(f"{d}: trace file name(s) not zz_sigma{{sigma}}_{{step}}.npz: {', '.join(bad)}")
    if not files:
        hint = f"; the traces are in {d / 's0'} (pass --traces {d / 's0'})" if (d / "s0").is_dir() else ""
        raise ValueError(f"no zz_sigma*.npz in {d}{hint}")
    return sorted((rescore_file(p) for p in files), key=lambda r: (r["feat_noise"], r["step"]))


def join_old(rows: list[dict], old_csv: Path, tol: float = 1e-6) -> list[dict]:
    """`rows` with `old_flip_rate` / `old_on_back_rate` from `old_csv`, joined one-to-one on
    (float(feat_noise), int(step)). `CheckpointMismatch` names the key on a missing or extra checkpoint, a duplicate
    key on either side, or a mean score off by more than `tol`."""
    try:
        with open(old_csv, newline="") as f:
            old = list(csv.DictReader(f))
    except OSError as e:
        raise ValueError(f"cannot read --old-csv {old_csv}: {e}") from e
    by_key: dict = {}
    for o in old:
        k = (float(o["feat_noise"]), int(o["step"]))
        if k in by_key:
            raise CheckpointMismatch(f"{old_csv}: (feat_noise, step) = {k} appears twice")
        by_key[k] = o
    seen, out = set(), []
    for r in rows:
        k = (float(r["feat_noise"]), int(r["step"]))
        if k in seen:
            raise CheckpointMismatch(f"traces: (feat_noise, step) = {k} appears twice")
        seen.add(k)
        if k not in by_key:
            raise CheckpointMismatch(f"(feat_noise, step) = {k} has a trace file but no row in {old_csv}")
        o = by_key[k]
        if abs(float(r["score"]) - float(o["score"])) > tol:
            raise CheckpointMismatch(f"(feat_noise, step) = {k}: trace mean score {r['score']} != {old_csv} score "
                                     f"{o['score']}; not the same checkpoint")
        out.append({**r, "old_flip_rate": float(o["flip_rate"]), "old_on_back_rate": float(o["on_back_rate"])})
    extra = sorted(set(by_key) - seen)
    if extra:
        raise CheckpointMismatch(f"(feat_noise, step) = {', '.join(map(str, extra))} in {old_csv} but no trace file")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", required=True, type=Path, help="directory of zz_sigma*.npz (G1: bc_g1/s0, not bc_g1)")
    ap.add_argument("--out", required=True, type=Path, help="CSV to write; must not be inside --traces")
    ap.add_argument("--old-csv", type=Path, help="the run's old bc_frozen_latents CSV: check and carry its rates")
    args = ap.parse_args(argv)
    if args.out.resolve().is_relative_to(args.traces.resolve()):
        print(f"error: --out {args.out} is inside --traces {args.traces}; the volume mounts read-write, so write "
              "elsewhere", file=sys.stderr)
        return 2
    fields = ROW_FIELDS + OLD_FIELDS if args.old_csv else ROW_FIELDS
    try:
        rows = rescore_dir(args.traces)
        if args.old_csv:
            rows = join_old(rows, args.old_csv)
    except CheckpointMismatch as e:          # before ValueError: it subclasses it
        print(f"error: checkpoint mismatch: {e}", file=sys.stderr)
        return 3
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out} (rule: {FLIP_RULE})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
