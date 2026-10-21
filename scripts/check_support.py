"""Runbook check (final review C2): does the Phase-2 support index respond to the action?

    python scripts/check_support.py --task cheetah_run --dataset medium --seed 0 \
        --data-root /data/vd4rl --cache-root /cache [--arm ours] [--sigma 0.3] [--tiny]

Needs Phases 0-2 cached for (task, dataset, seed, arm's world model), e.g. after
`pilot.py launch --arms ours --seeds 0`. It loads the cached world model and support index (never builds
them), encodes the held-out episodes exactly as `run_arm` does, and prints the in-support rate of
`support_key(feat, a)` for the logged actions, Gaussian perturbations of them (std `--sigma`, clipped) and
uniform-random actions. The last line is PASS if the uniform-random rate is more than 10 points below
the logged rate, otherwise FAIL (the check ignores the action). Exit code 0 = PASS, 1 = FAIL,
2 = artifacts missing.
"""
import argparse
import pickle
import sys
from pathlib import Path

import jax

from bcwm.agent.latents import encode_episodes
from bcwm.agent.td3bc import ARMS
from bcwm.config import Config
from bcwm.data.vd4rl import _AUTO, load_episodes, resolve_dir, split_episodes
from bcwm.pipeline.artifacts import ArtifactCache
from bcwm.pipeline.run import cache_keys, latent_keys
from bcwm.support.knn import action_probe_rates

MARGIN = 0.10  # uniform-random must be more than this far below logged


def verdict(rates: dict[str, float]) -> str:
    gap = rates["logged"] - rates["uniform"]
    if gap > MARGIN:
        return f"PASS: uniform-random in-support rate is {100 * gap:.1f} points below logged (> {100 * MARGIN:.0f})"
    return (f"FAIL: uniform-random in-support rate is within {100 * MARGIN:.0f} points of logged "
            f"({100 * gap:.1f}): the support check ignores the action")


def _load(cache: ArtifactCache, group: str, key: str):
    path = cache.path(group, key)
    if not path.is_file():
        raise FileNotFoundError(f"{group} artifact not cached at {path}; run Phases 0-2 for this setting first")
    with open(path, "rb") as f:
        return pickle.load(f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--cache-root", required=True, type=Path)
    ap.add_argument("--arm", default="ours", choices=sorted(ARMS), help="whose world model (default ours)")
    ap.add_argument("--sigma", type=float, default=0.3, help="perturbation std (default 0.3)")
    ap.add_argument("--tiny", action="store_true", help="Config.tiny() and no episode-length check")
    args = ap.parse_args(argv)

    cfg = Config.tiny() if args.tiny else Config.default()
    keys = cache_keys(cfg, args.arm, args.task, args.dataset, args.seed)
    cache = ArtifactCache(args.cache_root)
    try:
        wm = _load(cache, "world_model", keys["world_model"])
        support = _load(cache, "support", keys["support"])
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    eps = load_episodes(resolve_dir(args.data_root, args.task, args.dataset), cfg.action_repeat,
                        expected_len=None if args.tiny else _AUTO)
    _, held_eps = split_episodes(eps, cfg.heldout_frac, args.seed)
    held = encode_episodes(wm, held_eps, latent_keys(args.seed)[1])
    rates = action_probe_rates(support, held.feat, held.action, jax.random.PRNGKey(args.seed), args.sigma)

    print(f"{args.task}/{args.dataset} seed {args.seed}, {args.arm} world model, "
          f"{len(held.reward)} held-out transitions, support_action_weight={cfg.support_action_weight!r}")
    for name, label in (("logged", "logged actions"), ("perturbed", f"perturbed (sigma={args.sigma})"),
                        ("uniform", "uniform-random")):
        print(f"{name:<10} {100 * rates[name]:6.1f}%   {label}")
    line = verdict(rates)
    print(line)
    return 0 if line.startswith("PASS") else 1


if __name__ == "__main__":
    sys.exit(main())
