"""Empirical coverage of the calibrated Bellman bound for a run's saved checkpoints.

    python scripts/check_coverage.py --task cheetah_run --dataset medium --seed 0 \
        --data-root /data/vd4rl --cache-root /cache --run-dir /runs/pilot/ours-s0 \
        [--arm ours] [--steps 125000 250000] [--eval-episodes 10] [--no-policy] [--csv cov.csv] [--tiny]

Needs the world model cached for (task, dataset, seed, arm) and the run's `ckpt_*.pkl` files (written by
`run_arm`). It loads them (never builds them). For each checkpoint it rebuilds the estimator context
(head, calibrator) and measures `diagnostic.coverage_samples` -- the realised k-step Bellman error against
`calib.upper(pred_k, k)`, k = 1..H_max -- on two episode sets:

- `heldout`: the held-out dataset episodes at the logged actions (the split `run_arm` uses). The calibrator
  was fit on windows of these same episodes, so this is a near-in-sample control: it should sit near the
  target 1 - alpha. It is not exactly in-sample, because the checkpoint's critic (and so the Bellman target)
  may have moved on since the last refit.
- `policy`: the policy's own evaluation episodes, rolled out in the real environment with the evaluation
  seed `run_arm` used for that checkpoint (`seed * 1000 + step // ckpt_every`), so the first
  `cfg.eval_episodes` episodes are the ones the run scored. This is where exchangeability can fail.

Each episode gets `--windows-per-episode` windows (drawn with replacement). Coverage is the mean over
episodes of each episode's rate, and the CI is a percentile bootstrap over whole episodes: windows from one
episode are correlated, so a binomial interval over windows would be too narrow. Episodes shorter than
burn_in + H_max + 1 entries are skipped. Exit code 0 = done, 2 = artifacts or checkpoints missing.
"""
import argparse
import csv
import pickle
import re
import sys
from pathlib import Path

import jax
import numpy as np

from bcwm.agent.td3bc import AgentContext
from bcwm.config import Config
from bcwm.data.vd4rl import _AUTO, load_episodes, resolve_dir, split_episodes
from bcwm.envs.dmc import make_env
from bcwm.eval.diagnostic import CI_LEVEL, coverage_rate, coverage_samples
from bcwm.eval.evaluate import evaluate
from bcwm.pipeline.artifacts import ArtifactCache
from bcwm.pipeline.run import cache_keys

CSV_FIELDS = ("arm", "task", "dataset", "seed", "step", "set", "k", "n_episodes", "n_windows",
              "coverage", "ci_lo", "ci_hi", "target")
_CKPT = re.compile(r"ckpt_(\d{7})\.pkl")


def _load(cache: ArtifactCache, group: str, key: str):
    path = cache.path(group, key)
    if not path.is_file():
        raise FileNotFoundError(f"{group} artifact not cached at {path}; run Phases 0-2 for this setting first")
    with open(path, "rb") as f:
        return pickle.load(f)


def checkpoint_paths(run_dir: Path, steps) -> list[Path]:
    """The run's checkpoint files in step order: all of them, or exactly `steps` (FileNotFoundError if one is
    missing)."""
    run_dir = Path(run_dir)
    if steps is None:
        return sorted(p for p in run_dir.iterdir() if _CKPT.fullmatch(p.name))
    paths = [run_dir / f"ckpt_{s:07d}.pkl" for s in sorted(set(steps))]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"checkpoint(s) not found in {run_dir}: {', '.join(missing)}")
    return paths


def cluster_ci(per_episode, n_boot: int, seed: int, level: float = CI_LEVEL):
    """(rate, lo, hi), each [K]: the mean over episodes of `per_episode` [E, K] and its percentile bootstrap
    interval over whole episodes. With one episode the interval is the point."""
    per_episode = np.asarray(per_episode, np.float64)
    rate = per_episode.mean(axis=0)
    e = per_episode.shape[0]
    if e < 2:
        return rate, rate.copy(), rate.copy()
    idx = np.random.default_rng(seed).integers(0, e, size=(n_boot, e))
    draws = per_episode[idx].mean(axis=1)  # [n_boot, K]
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(draws, [tail, 100 - tail], axis=0)
    return rate, np.minimum(lo, rate), np.maximum(hi, rate)


def episode_coverage(cfg: Config, wm, agent, ctx, eps: list[dict], n_per: int, seed: int, key) -> np.ndarray:
    """[E', K]: each usable episode's own coverage rate over `n_per` windows (episodes shorter than one window
    are dropped)."""
    length = cfg.burn_in + cfg.H_max + 1
    rates = []
    for i, ep in enumerate(e for e in eps if len(e["action"]) >= length):
        err, upper = coverage_samples(cfg, wm, agent, ctx, [ep], np.random.default_rng([seed, i]),
                                      jax.random.fold_in(key, i), n=n_per)
        rates.append(coverage_rate(err, upper))
    if not rates:
        raise ValueError(f"no episode has at least {length} entries (burn_in + H_max + 1)")
    return np.stack(rates)


def main(argv=None, env_factory=make_env) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--cache-root", required=True, type=Path)
    ap.add_argument("--run-dir", required=True, type=Path, help="the run's out_dir, holding ckpt_*.pkl")
    ap.add_argument("--arm", default="ours", help="whose world model (default ours)")
    ap.add_argument("--steps", type=int, nargs="+", help="checkpoint steps (default: all in --run-dir)")
    ap.add_argument("--eval-episodes", type=int, help="policy episodes per checkpoint (default cfg.eval_episodes)")
    ap.add_argument("--windows-per-episode", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-policy", action="store_true", help="held-out control only (no environment)")
    ap.add_argument("--csv", type=Path, help="also write the rows here")
    ap.add_argument("--tiny", action="store_true", help="Config.tiny() and no episode-length check")
    args = ap.parse_args(argv)

    cfg = Config.tiny() if args.tiny else Config.default()
    keys = cache_keys(cfg, args.arm, args.task, args.dataset, args.seed)
    try:
        wm = _load(ArtifactCache(args.cache_root), "world_model", keys["world_model"])
        ckpts = checkpoint_paths(args.run_dir, args.steps)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not ckpts:
        print(f"error: no ckpt_*.pkl in {args.run_dir}", file=sys.stderr)
        return 2
    eps = load_episodes(resolve_dir(args.data_root, args.task, args.dataset), cfg.action_repeat,
                        expected_len=None if args.tiny else _AUTO)
    _, held_eps = split_episodes(eps, cfg.heldout_frac, args.seed)
    n_eval = args.eval_episodes or cfg.eval_episodes
    target = 1 - cfg.alpha

    rows = []
    print(f"{args.task}/{args.dataset} seed {args.seed}, {args.arm}: coverage of calib.upper, target {target:.2f}, "
          f"{args.windows_per_episode} windows/episode, {100 * CI_LEVEL:.0f}% episode-bootstrap CI")
    for path in ckpts:
        with open(path, "rb") as f:
            ck = pickle.load(f)
        step = int(ck["step"])
        if ck["head"] is None or ck["calib"] is None:
            print(f"step {step}: no Bellman head / calibrator yet (before the first refit); skipped")
            continue
        ctx = AgentContext(ck["head"], ck["calib"], ck["threshold"], 0.0, 0.0)
        key = jax.random.fold_in(jax.random.PRNGKey(args.seed), step)
        sets = [("heldout", held_eps, "")]
        if not args.no_policy:
            res = evaluate(cfg, args.task, wm, ck["agent"], args.seed * 1000 + step // cfg.ckpt_every, n_eval,
                           env_factory)
            sets.append(("policy", res.episodes, f", score {res.score:.1f}"))
        for j, (name, set_eps, note) in enumerate(sets):
            per_ep = episode_coverage(cfg, wm, ck["agent"], ctx, set_eps, args.windows_per_episode,
                                      args.seed * 7919 + step + j, jax.random.fold_in(key, j))
            rate, lo, hi = cluster_ci(per_ep, args.n_boot, seed=step + j)
            e = per_ep.shape[0]
            print(f"step {step:>7} {name:<8} ({e} eps{note})  "
                  + "  ".join(f"k{k}: {rate[k - 1]:.3f} [{lo[k - 1]:.3f}, {hi[k - 1]:.3f}]"
                              for k in range(1, cfg.H_max + 1)))
            for k in range(1, cfg.H_max + 1):
                rows.append({"arm": args.arm, "task": args.task, "dataset": args.dataset, "seed": args.seed,
                             "step": step, "set": name, "k": k, "n_episodes": e,
                             "n_windows": e * args.windows_per_episode, "coverage": f"{rate[k - 1]:.6f}",
                             "ci_lo": f"{lo[k - 1]:.6f}", "ci_hi": f"{hi[k - 1]:.6f}", "target": f"{target:.6f}"})
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
