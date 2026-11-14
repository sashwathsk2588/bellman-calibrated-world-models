"""Re-test the pilot diagnostic with flipped episodes separated, from saved checkpoints (or from metrics rows).

    python scripts/diag_flips.py --out-root /runs/pilot --data-root /data/vd4rl --cache-root /cache \
        [--arms ours ensemble] [--seeds 0 1 2] [--steps 25000 50000 ...] [--exclude-steps 25000] \
        [--rows-out flips_rows.jsonl] [--report flips.md] [--summary-json flips.json] [--n-boot 2000] [--tiny]

    python scripts/diag_flips.py --out-root /runs/pilot --from-rows [--arms ...] [--report flips.md]

Default mode: for every run `<out-root>/<arm>/s<seed>` it loads the cached world model (and, for `ensemble`,
the cached ensemble; never builds either) and each `ckpt_*.pkl`, then rebuilds that checkpoint's metrics row
with `bcwm.pipeline.run.checkpoint_row`: the same evaluation seed, diagnostic keys and held-out latents as
`run_arm`, so the pre-registered columns reproduce the run's own rows, plus the flip columns of
`bcwm.eval.flips` (torso orientation recorded during evaluation). `mean_len` / `zero_len_frac` / agent losses
are not in a checkpoint and come out null. `--from-rows` instead reads each run's `metrics.jsonl` (rows written
by a `run_arm` that already logs flip columns); it needs no simulator or GPU. `--rows-in` reports from a file
an earlier rebuild wrote with `--rows-out` (CPU only), e.g. to add `--exclude-steps 25000` without re-evaluating.

The report (`bcwm.pipeline.flip_report`) separates the PRE-REGISTERED statistic (unchanged) from the POST-HOC
ones; `--summary-json` writes the post-hoc views (`flip_summary`: all rows, unflipped episodes, flip_rate as
covariate, the two flip strata) as (diff, lo, hi) with row-bootstrap and run-clustered CIs. Rebuilt rows also
carry `oracle_*_err_unflipped`. Exit code 0 = done, 2 = artifacts, checkpoints or rows missing.
"""
import argparse
import json
import math
import pickle
import sys
from pathlib import Path

from bcwm.agent.latents import encode_episodes
from bcwm.agent.td3bc import AgentContext
from bcwm.config import Config
from bcwm.data.vd4rl import _AUTO, load_episodes, resolve_dir, split_episodes
from bcwm.envs.dmc import make_env
from bcwm.pipeline.artifacts import ArtifactCache
from bcwm.pipeline.flip_report import build_flip_report, flip_summary, summary_to_json
from bcwm.pipeline.pilot import DATASET, SEEDS, TASK, run_dir, run_stamp_of
from bcwm.pipeline.run import METRICS_FILE, cache_keys, checkpoint_row, latent_keys, run_stamp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_coverage import _load, checkpoint_paths  # noqa: E402  (sibling script)


def _rows_from_file(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def rebuild_rows(cfg: Config, arm: str, task: str, dataset: str, seed: int, rdir: Path, cache: ArtifactCache,
                 held_eps: list[dict], steps, env_factory, log=print) -> list[dict]:
    """The metrics rows of `rdir`'s checkpoints, rebuilt (see the module docstring)."""
    keys = cache_keys(cfg, arm, task, dataset, seed)
    wm = _load(cache, "world_model", keys["world_model"])
    ens = None
    if arm == "ensemble":
        if cache.path("ensemble", keys["ensemble"]).is_file():
            ens = _load(cache, "ensemble", keys["ensemble"])
        else:
            log(f"[diag_flips] {arm}/s{seed}: ensemble not cached; ens_disagreement will be null")
    stamp = run_stamp(cfg)
    old = run_stamp_of(rdir)
    if old is not None and old != stamp:
        log(f"[diag_flips] WARNING {arm}/s{seed}: the run's rows carry stamp {old}, this config is {stamp}; "
            "rebuilt rows may not reproduce them")
    held_lat = encode_episodes(wm, held_eps, latent_keys(seed)[1])
    rows = []
    for path in checkpoint_paths(rdir, steps):
        with open(path, "rb") as f:
            ck = pickle.load(f)
        ctx = AgentContext(ck["head"], ck["calib"], ck["threshold"], math.nan, math.nan)
        row = checkpoint_row(cfg, arm, task, dataset, seed, int(ck["step"]), wm, ck["agent"], ctx, ens, held_eps,
                             held_lat, env_factory, stamp)
        log(f"[diag_flips] {arm}/s{seed} step {row['step']}: score {row['score']:.1f}, gap {row['gap']:.2f}, "
            f"flipped {row['n_flipped']}/{row['n_eval_episodes']} ({row['flip_source']})")
        rows.append(row)
    return rows


def main(argv=None, env_factory=make_env) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", required=True, type=Path, help="pilot out_root: <out-root>/<arm>/s<seed>")
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--arms", nargs="+", default=["ours", "ensemble"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--data-root", type=Path)
    ap.add_argument("--cache-root", type=Path)
    ap.add_argument("--steps", type=int, nargs="+", help="checkpoint steps (default: all in each run dir)")
    ap.add_argument("--exclude-steps", type=int, nargs="+", default=[], help="drop these steps from the report")
    ap.add_argument("--from-rows", action="store_true", help="report from each run's metrics.jsonl (no rebuild)")
    ap.add_argument("--rows-out", type=Path, help="write the rebuilt rows here (jsonl)")
    ap.add_argument("--rows-in", type=Path, help="report from a --rows-out file (no rebuild, no simulator)")
    ap.add_argument("--report", type=Path, help="also write the markdown report here")
    ap.add_argument("--summary-json", type=Path, help="write every view's (diff, lo, hi) here (flip_summary)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--tiny", action="store_true", help="Config.tiny() and no episode-length check")
    args = ap.parse_args(argv)
    if args.from_rows and args.rows_in is not None:
        ap.error("--from-rows and --rows-in are exclusive")
    if not (args.from_rows or args.rows_in) and (args.data_root is None or args.cache_root is None):
        ap.error("--data-root and --cache-root are required unless --from-rows or --rows-in")

    cfg = Config.tiny() if args.tiny else Config.default()
    runs = [(arm, seed, run_dir(args.out_root, arm, seed)) for arm in args.arms for seed in args.seeds]
    rows: list[dict] = []
    try:
        if args.rows_in is not None:
            if not args.rows_in.is_file():
                raise FileNotFoundError(f"no rows file {args.rows_in}")
            keep = {(a, s) for a, s, _ in runs}
            rows = [r for r in _rows_from_file(args.rows_in) if (r.get("arm"), r.get("seed")) in keep]
        elif args.from_rows:
            for arm, seed, rdir in runs:
                path = rdir / METRICS_FILE
                if not path.is_file():
                    raise FileNotFoundError(f"no {METRICS_FILE} in {rdir}")
                rows += _rows_from_file(path)
        else:
            cache = ArtifactCache(args.cache_root)
            eps = load_episodes(resolve_dir(args.data_root, args.task, args.dataset), cfg.action_repeat,
                                expected_len=None if args.tiny else _AUTO)
            for arm, seed, rdir in runs:
                if not rdir.is_dir():
                    raise FileNotFoundError(f"run directory {rdir} does not exist")
                _, held_eps = split_episodes(eps, cfg.heldout_frac, seed)
                new = rebuild_rows(cfg, arm, args.task, args.dataset, seed, rdir, cache, held_eps, args.steps,
                                   env_factory)
                if not new:
                    raise FileNotFoundError(f"no ckpt_*.pkl in {rdir}")
                rows += new
                if args.rows_out is not None:  # rewritten after every run, so a crash keeps the finished ones
                    args.rows_out.parent.mkdir(parents=True, exist_ok=True)
                    args.rows_out.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    excluded = set(args.exclude_steps)
    kept = [r for r in rows if r.get("step") not in excluded]
    title = f"Diagnostic with flips separated: {args.task} / {args.dataset}, arms {', '.join(args.arms)}"
    if excluded:
        title += f", excluding steps {sorted(excluded)}"
    summary = flip_summary(kept, n_boot=args.n_boot)
    text = build_flip_report(kept, n_boot=args.n_boot, title=title, summary=summary)
    print(text)
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps({"views": summary_to_json(summary), "excluded_steps": sorted(excluded)},
                                                indent=1, allow_nan=False) + "\n")
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
