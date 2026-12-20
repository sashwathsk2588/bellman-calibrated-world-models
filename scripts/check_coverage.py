"""Empirical coverage of the calibrated Bellman bound for a run's saved checkpoints.

Post-hoc and exploratory: this diagnostic, and its flipped / unflipped split, were added after the R14 pilot
results. They are not pre-registered and enter neither `decide_pilot` nor the
rho(bellman, gap) - rho(latent, gap) statistic.

    python scripts/check_coverage.py --data-root /data/vd4rl --cache-root /cache \
        --run-dir /workspace/runs/pilot/ours/s0 \
        [--task cheetah_run --dataset medium --seed 0 --arm ours] [--steps 125000 250000] [--eval-episodes 10] \
        [--no-policy] [--csv cov.csv] [--override FIELD=VALUE ...] [--pool-from 125000] [--tiny]

Run identity. `--task` / `--dataset` / `--seed` / `--arm` default to the values the run's `metrics.jsonl` rows
record (`run_identity`), so a run directory alone (e.g. on the Runpod volume, /workspace/runs/<sweep>/...) is
enough. Given explicitly, each must agree with the rows (else exit 2: the wrong seed means the wrong split and
eval seeds, the wrong arm the wrong world model). Without rows recording them, task / dataset / seed are required
and `--arm` defaults to `ours`.

The flipped / unflipped split uses `bcwm.eval.flips`. The import is guarded only for older checkouts (a run's own
commit, predating the module): there the script warns and reports `heldout`, `policy` and `policy_pooled` only.

Needs the world model cached for (task, dataset, seed, arm) and the run's `ckpt_*.pkl` files (written by
`run_arm`). It loads them (never builds them). For each checkpoint it rebuilds the estimator context
(head, calibrator) and measures `diagnostic.coverage_samples` -- the realised k-step Bellman error against
`calib.upper(pred_k, k)`, k = 1..H_max -- on these episode sets:

- `heldout`: the held-out dataset episodes at the logged actions (the split `run_arm` uses). The calibrator
  was fit on windows of these same episodes, so this is a near-in-sample control: it should sit near the
  target 1 - alpha. It is not exactly in-sample, because the checkpoint's critic (and so the Bellman target)
  may have moved on since the last refit.
- `policy`: the policy's own evaluation episodes, rolled out in the real environment with the evaluation
  seed `run_arm` used for that checkpoint (`seed * 1000 + step // ckpt_every`), so the first
  `cfg.eval_episodes` episodes are the ones the run scored. This is where exchangeability can fail.
- `policy_flipped` / `policy_unflipped`: the same per-episode rates split by `bcwm.eval.flips.flip_labels`
  (torso orientation when the env records it, else its reward-tail proxy; the source is printed). No
  extra windows are drawn: the split subsets the `policy` episodes, so flipped + unflipped = policy.
  "Flipped" labels the episode, not the window: windows are drawn uniformly over the whole episode, so a late
  flip contributes mostly upright windows (splitting windows at `flips.flip_onset` is a possible follow-up).
  The split inherits the detector's rule as is (e.g. which poses count as flipped).
- `<set>_pooled` (policy sets only): the per-episode rates of every checkpoint with step >= `--pool-from`,
  pooled and bootstrapped over episodes (each checkpoint's policy episodes are independent rollouts). This is the
  number to read for the flipped half, which holds only a few episodes per checkpoint. CSV `step` = pool-from.

Config. The script must see the run's exact config: `--override` takes the same FIELD=VALUE items as
`run_arm.py` (they change the cache keys, H_max / alpha and the eval seeds). The run's `metrics.jsonl`
`config_stamp`s must all agree and equal `run_stamp(cfg)`; otherwise exit 2, since a wrong config would give
coverage for the wrong bound rather than an error. A run directory without stamped rows only warns (torn lines
are skipped, as in `pilot.run_stamp_of`, so a partial run with a torn last line still checks).

Each episode gets `--windows-per-episode` windows (drawn with replacement). Coverage is the mean over
episodes of each episode's rate, and the CI is a percentile bootstrap over whole episodes: windows from one
episode are correlated, so a binomial interval over windows would be too narrow. Episodes shorter than
burn_in + H_max + 1 entries are skipped. A set with fewer than `MIN_EPISODES_CI` episodes gets only its point
rate ("CI n/a"; CSV ci_lo / ci_hi / under left empty) and is never called under target: with so few
episodes a percentile bootstrap has a handful of distinct resamples and under-covers. Otherwise a (set, k) is
`under` when its CI upper end is below 1 - alpha (coverage significantly short of the target). The run ends
with a SUMMARY block listing, per set, the checkpoints with any `under` horizon and those not tested (n too small).
This is a diagnostic, not a gate: exit 0 = done whatever the coverage, 2 = artifacts / checkpoints missing, the
config stamp does not match, the run identity is missing / contradicts the run's rows, or (dry run) the dataset
directory is missing or holds no *.npz, or a checkpoint pickle is unreadable.

`--dry-run` checks every input and measures nothing: after the identity, stamp, world-model and checkpoint checks it
confirms the V-D4RL directory resolves and holds a `*.npz` (`dataset_problem`, a glob: no episode is loaded and no
environment is built) and that every checkpoint pickle reads (`checkpoint_usability`; exit 2 naming the file if
not), then prints `dry run OK:` with the dataset directory and how many checkpoints have both head and calibrator.

CPU only. Nothing is trained: the world model, head and calibrator are loaded, and the work is replay (open-loop
windows in the model) plus the evaluation episodes in MuJoCo. With `JAX_PLATFORMS=cpu` and `MUJOCO_GL=osmesa` it
runs on a CPU machine (see docs/cloud.md).
"""
import argparse
import csv
import json
import pickle
import re
import sys
from pathlib import Path

import jax
import numpy as np

from bcwm.agent.td3bc import AgentContext
from bcwm.config import Config, apply_overrides, parse_overrides
from bcwm.data.vd4rl import _AUTO, load_episodes, resolve_dir, split_episodes
from bcwm.envs.dmc import make_env
from bcwm.eval.diagnostic import CI_LEVEL, coverage_rate, coverage_samples
from bcwm.eval.evaluate import evaluate
from bcwm.pipeline.artifacts import ArtifactCache
from bcwm.pipeline.run import METRICS_FILE, cache_keys, run_stamp

CSV_FIELDS = ("arm", "task", "dataset", "seed", "step", "set", "k", "n_episodes", "n_windows",
              "coverage", "ci_lo", "ci_hi", "target", "under")
SETS = ("heldout", "policy", "policy_flipped", "policy_unflipped")
POLICY_SETS = SETS[1:]
MIN_EPISODES_CI = 10  # fewer episodes: point rate only, no CI and no under-target call
_CKPT = re.compile(r"ckpt_(\d{7})\.pkl")


def _load(cache: ArtifactCache, group: str, key: str):
    path = cache.path(group, key)
    if not path.is_file():
        raise FileNotFoundError(f"{group} artifact not cached at {path}; run Phases 0-2 for this setting first "
                                f"(or pass the run's --override items)")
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


def dataset_problem(data_root: Path, task: str, dataset: str) -> str | None:
    """None when `resolve_dir` finds the (task, dataset) directory and it holds a `*.npz`; else the message to print.
    A glob only: no episode is loaded."""
    try:
        d = resolve_dir(data_root, task, dataset)
    except FileNotFoundError as e:
        return str(e)
    if not any(d.glob("*.npz")):
        return f"no *.npz in {d}"
    return None


def checkpoint_usability(ckpts: list[Path]) -> tuple[list[Path], list[Path]]:
    """(usable, unusable) over `ckpts`: usable = the pickle's `head` and `calib` are both present (not None), the
    condition the measuring loops use to skip a checkpoint from before the first refit. ValueError naming the
    file when a pickle cannot be read (damaged pickles raise many types, so any failure is converted)."""
    usable, unusable = [], []
    for path in ckpts:
        try:
            with open(path, "rb") as f:
                ck = pickle.load(f)
            ok = ck["head"] is not None and ck["calib"] is not None
        except Exception as e:
            raise ValueError(f"cannot read checkpoint {path.name} in {path.parent}: {type(e).__name__}: {e}") from e
        (usable if ok else unusable).append(path)
    return usable, unusable


def run_dir_stamps(run_dir: Path) -> set[str]:
    """Every distinct `config_stamp` on the parsable rows of `run_dir/metrics.jsonl` (torn lines and unstamped
    rows are skipped; empty when there is no file). More than one means the file mixes runs (plan2 R11)."""
    path = Path(run_dir) / METRICS_FILE
    if not path.is_file():
        return set()
    out = set()
    for line in path.read_text().splitlines():
        try:
            stamp = json.loads(line).get("config_stamp") if line.strip() else None
        except (json.JSONDecodeError, AttributeError):
            continue
        if isinstance(stamp, str) and stamp:
            out.add(stamp)
    return out


IDENTITY = ("task", "dataset", "seed", "arm")


def run_identity(run_dir: Path) -> dict:
    """{field: set of values} for each `IDENTITY` field over the parsable rows of `run_dir/metrics.jsonl` (torn
    lines skipped; empty sets when there is no file). `run_arm` writes every field on every row."""
    out = {k: set() for k in IDENTITY}
    path = Path(run_dir) / METRICS_FILE
    if not path.is_file():
        return out
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line) if line.strip() else None
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            for k in IDENTITY:
                if row.get(k) is not None:
                    out[k].add(row[k])
    return out


def resolve_identity(args) -> str | None:
    """Fill `args.task / dataset / seed / arm` from the run's rows; an error message (exit 2) when a field is
    neither given nor recorded, recorded inconsistently, or given and contradicting the rows."""
    seen = run_identity(args.run_dir)
    defaults = {"arm": "ours"}
    for k in IDENTITY:
        vals, given = seen[k], getattr(args, k)
        if len(vals) > 1:
            return f"{args.run_dir / METRICS_FILE} mixes {k} values {sorted(map(str, vals))}"
        if given is None:
            if not vals and k not in defaults:
                return f"--{k} not given and not recorded in {args.run_dir / METRICS_FILE}"
            setattr(args, k, next(iter(vals)) if vals else defaults[k])
        elif vals and given != next(iter(vals)):
            return f"--{k} {given} contradicts the run's rows ({k} = {next(iter(vals))}) in {args.run_dir}"
    return None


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


def episode_coverage(cfg: Config, wm, agent, ctx, eps: list[dict], n_per: int, seed: int,
                     key) -> tuple[np.ndarray, np.ndarray]:
    """(rates [E', K], kept [E']): each usable episode's own coverage rate over `n_per` windows, and the indices
    into `eps` of those episodes (episodes shorter than one window are dropped), so per-episode labels align."""
    length = cfg.burn_in + cfg.H_max + 1
    kept = np.asarray([i for i, e in enumerate(eps) if len(e["action"]) >= length], np.int64)
    if kept.size == 0:
        raise ValueError(f"no episode has at least {length} entries (burn_in + H_max + 1)")
    rates = []
    for i, ep_idx in enumerate(kept):
        err, upper = coverage_samples(cfg, wm, agent, ctx, [eps[ep_idx]], np.random.default_rng([seed, i]),
                                      jax.random.fold_in(key, i), n=n_per)
        rates.append(coverage_rate(err, upper))
    return np.stack(rates), kept


def _default_flip_fns():
    """(flip_labels, flip_source) from `bcwm.eval.flips`, or (None, None) when that module is not available."""
    try:
        from bcwm.eval.flips import flip_labels, flip_source
    except ModuleNotFoundError:
        return None, None
    return flip_labels, flip_source


def main(argv=None, env_factory=make_env, flip_fns=None) -> int:
    """`flip_fns` = (flip_labels, flip_source) for the flipped / unflipped split; default `bcwm.eval.flips`."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", help="default: from the run's metrics.jsonl")
    ap.add_argument("--dataset", help="default: from the run's metrics.jsonl")
    ap.add_argument("--seed", type=int, help="default: from the run's metrics.jsonl")
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--cache-root", required=True, type=Path)
    ap.add_argument("--run-dir", required=True, type=Path, help="the run's out_dir, holding ckpt_*.pkl")
    ap.add_argument("--arm", help="whose world model (default: from the run's metrics.jsonl)")
    ap.add_argument("--steps", type=int, nargs="+", help="checkpoint steps (default: all in --run-dir)")
    ap.add_argument("--eval-episodes", type=int, help="policy episodes per checkpoint (default cfg.eval_episodes)")
    ap.add_argument("--windows-per-episode", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-policy", action="store_true", help="held-out control only (no environment)")
    ap.add_argument("--csv", type=Path, help="also write the rows here")
    ap.add_argument("--override", action="append", default=[], metavar="FIELD=VALUE",
                    help="the run's run_arm.py --override items (repeatable)")
    ap.add_argument("--pool-from", type=int, default=125_000,
                    help="pool policy episodes of checkpoints with step >= this (default 125000)")
    ap.add_argument("--tiny", action="store_true", help="Config.tiny() and no episode-length check")
    ap.add_argument("--dry-run", action="store_true", help="check every input, measure nothing")
    args = ap.parse_args(argv)

    cfg = Config.tiny() if args.tiny else Config.default()
    if args.override:
        cfg = apply_overrides(cfg, parse_overrides(args.override))
    if not args.run_dir.is_dir():
        print(f"error: run directory {args.run_dir} does not exist", file=sys.stderr)
        return 2
    why = resolve_identity(args)
    if why is not None:
        print(f"error: {why}", file=sys.stderr)
        return 2
    stamps = run_dir_stamps(args.run_dir)
    if not stamps:
        print(f"warning: no config_stamp in {args.run_dir / METRICS_FILE}; cannot confirm the run's config",
              file=sys.stderr)
    elif len(stamps) > 1:
        print(f"error: {args.run_dir / METRICS_FILE} mixes config_stamps {sorted(stamps)}", file=sys.stderr)
        return 2
    elif next(iter(stamps)) != run_stamp(cfg):
        print(f"error: run {args.run_dir} has config_stamp {next(iter(stamps))}, this config is {run_stamp(cfg)}; "
              f"pass the run's --override items (or check out the commit that produced it)", file=sys.stderr)
        return 2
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
    if args.dry_run:
        why = dataset_problem(args.data_root, args.task, args.dataset)
        if why is not None:
            print(f"error: {why}", file=sys.stderr)
            return 2
        try:
            usable, unusable = checkpoint_usability(ckpts)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(f"dry run OK: {args.task}/{args.dataset} seed {args.seed} {args.arm}, {len(ckpts)} checkpoint(s); "
              f"world model cached; dataset {resolve_dir(args.data_root, args.task, args.dataset)}; usable "
              f"checkpoints (head and calibrator present): {len(usable)} of {len(ckpts)}"
              + (f"; without: {', '.join(p.name for p in unusable)}" if unusable else ""))
        return 0
    flip_labels, flip_source = (None, None) if args.no_policy else (flip_fns or _default_flip_fns())
    split = flip_labels is not None
    if not args.no_policy and not split:
        print("warning: bcwm.eval.flips not available; flipped / unflipped split skipped", file=sys.stderr)
    policy_sets = POLICY_SETS if split else POLICY_SETS[:1]
    eps = load_episodes(resolve_dir(args.data_root, args.task, args.dataset), cfg.action_repeat,
                        expected_len=None if args.tiny else _AUTO)
    _, held_eps = split_episodes(eps, cfg.heldout_frac, args.seed)
    n_eval = args.eval_episodes or cfg.eval_episodes
    target = 1 - cfg.alpha

    rows, under_at, untested = [], {s: [] for s in SETS}, {s: [] for s in SETS}
    pooled = {s: [] for s in POLICY_SETS}
    print(f"{args.task}/{args.dataset} seed {args.seed}, {args.arm}: coverage of calib.upper, target {target:.2f}, "
          f"{args.windows_per_episode} windows/episode, {100 * CI_LEVEL:.0f}% episode-bootstrap CI; "
          f"'!' = CI below target")

    def report(step, name, per_ep, note, boot_seed, label=None):
        label = label or f"step {step:>7}"
        e = per_ep.shape[0]
        if e == 0:
            print(f"{label} {name:<16} (0 eps)")
            return
        ks = range(1, cfg.H_max + 1)
        if e < MIN_EPISODES_CI:
            rate = per_ep.mean(axis=0)
            untested[name.removesuffix("_pooled")].append(label.strip())
            print(f"{label} {name:<16} ({e} eps{note})  " + "  ".join(f"k{k}: {rate[k - 1]:.3f}" for k in ks)
                  + f"  CI n/a (n<{MIN_EPISODES_CI})")
            lo = hi = under = None
        else:
            rate, lo, hi = cluster_ci(per_ep, args.n_boot, seed=boot_seed)
            under = hi < target
            if under.any():
                under_at[name.removesuffix("_pooled")].append(
                    (label.strip(), [k for k in ks if under[k - 1]]))
            print(f"{label} {name:<16} ({e} eps{note})  " + "  ".join(
                f"k{k}: {rate[k - 1]:.3f} [{lo[k - 1]:.3f}, {hi[k - 1]:.3f}]{'!' if under[k - 1] else ' '}"
                for k in ks))
        for k in ks:
            rows.append({"arm": args.arm, "task": args.task, "dataset": args.dataset, "seed": args.seed,
                         "step": step, "set": name, "k": k, "n_episodes": e,
                         "n_windows": e * args.windows_per_episode, "coverage": f"{rate[k - 1]:.6f}",
                         "ci_lo": "" if lo is None else f"{lo[k - 1]:.6f}",
                         "ci_hi": "" if hi is None else f"{hi[k - 1]:.6f}", "target": f"{target:.6f}",
                         "under": "" if under is None else int(under[k - 1])})

    for path in ckpts:
        with open(path, "rb") as f:
            ck = pickle.load(f)
        step = int(ck["step"])
        if ck["head"] is None or ck["calib"] is None:
            print(f"step {step}: no Bellman head / calibrator yet (before the first refit); skipped")
            continue
        ctx = AgentContext(ck["head"], ck["calib"], ck["threshold"], 0.0, 0.0)
        key = jax.random.fold_in(jax.random.PRNGKey(args.seed), step)
        per_ep, _ = episode_coverage(cfg, wm, ck["agent"], ctx, held_eps, args.windows_per_episode,
                                     args.seed * 7919 + step, jax.random.fold_in(key, 0))
        report(step, "heldout", per_ep, "", step)
        if args.no_policy:
            continue
        res = evaluate(cfg, args.task, wm, ck["agent"], args.seed * 1000 + step // cfg.ckpt_every, n_eval,
                       env_factory)
        per_ep, kept = episode_coverage(cfg, wm, ck["agent"], ctx, res.episodes, args.windows_per_episode,
                                        args.seed * 7919 + step + 1, jax.random.fold_in(key, 1))
        if not split:
            report(step, "policy", per_ep, f", score {res.score:.1f}, no flip split", step + 1)
            parts = (per_ep,)
        else:
            flipped = np.asarray(flip_labels(res.episodes), bool)[kept]
            sources = sorted({flip_source(res.episodes[i]) for i in kept})
            report(step, "policy", per_ep, f", score {res.score:.1f}, {int(flipped.sum())} flipped "
                                           f"[{'/'.join(sources)}]", step + 1)
            report(step, "policy_flipped", per_ep[flipped], "", step + 2)
            report(step, "policy_unflipped", per_ep[~flipped], "", step + 3)
            parts = (per_ep, per_ep[flipped], per_ep[~flipped])
        if step >= args.pool_from:
            for name, part in zip(policy_sets, parts):
                pooled[name].append(part)

    if not args.no_policy:
        for j, name in enumerate(policy_sets):
            if pooled[name]:
                report(args.pool_from, f"{name}_pooled", np.concatenate(pooled[name]), "", 7 + j,
                       label=f"step >={args.pool_from}")
            else:
                print(f"step >={args.pool_from} {name}_pooled (no checkpoint at or after this step)")
    print("SUMMARY (coverage CI below the target at some k; 'not tested' = fewer than "
          f"{MIN_EPISODES_CI} episodes, point rate only)")
    for name in SETS[:1] if args.no_policy else ("heldout",) + policy_sets:
        hits = under_at[name]
        line = ", ".join(f"{s} (k={','.join(map(str, ks))})" for s, ks in hits) if hits else "none"
        if untested[name]:
            line += f"; not tested: {', '.join(untested[name])}"
        print(f"  {name:<16} {line}")
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
