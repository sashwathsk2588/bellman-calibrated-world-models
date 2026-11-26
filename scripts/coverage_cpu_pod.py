"""Coverage of the calibrated Bellman bound for a finished run's checkpoints, on a CPU Pod (held-out control).

    python scripts/coverage_cpu_pod.py --dry-run                 # check the inputs, print the command, run nothing
    python scripts/coverage_cpu_pod.py                           # the g2 defaults below, on the Pod
    python scripts/coverage_cpu_pod.py --run-dir /workspace/runs/g2/ours-s0 --data-root /data/vd4rl \
        --cache-root /cache --out-dir /workspace/runs/g2/coverage [--name ours-s0] [--steps 25000 50000] \
        [--windows-per-episode 64] [--n-boot 2000] [--override FIELD=VALUE ...] [--tiny] \
        [--with-policy [--eval-episodes 30] [--pool-from 25000]]

Post-hoc and exploratory, like `scripts/check_coverage.py` it wraps: this diagnostic is not pre-registered and
enters neither `decide_pilot` nor the rho(bellman, gap) - rho(latent, gap) statistic.

Why a wrapper. The g2 checkpoints were never pulled off the Pod: `runs/g2/ours-s0` in this checkout holds only
`metrics.jsonl`, `flips.json` and `flips.md`, while the `ckpt_*.pkl` stayed at `/workspace/runs/g2/ours-s0` on
the volume. The diagnostic therefore has to run where they are, and the one thing worth automating about that is
not re-running a long job after discovering a path was wrong: this script resolves the run's identity from its
rows, derives the world-model cache key, and reports every missing input (run dir, metrics.jsonl, checkpoints,
dataset directory, cached world model) up front, before any episode is loaded. `--dry-run` stops there.

**It is a script the user launches. It starts nothing** -- no Pod, no GPU, no paid remote work of any kind -- and
does nothing at all until run on a machine that already has the volume mounted. `docs/cloud.md` ("Coverage of the
calibrated bound" and its "CPU Pod setup") is the runbook it fits: Secure Cloud, volume `hxahiqo0cn` at
/workspace with /data and /cache symlinked, plain `pip install -c constraints.txt "jax==0.10.2"`, and the repo
checked out **at the commit that produced the run** -- `check_coverage.py` compares the run's `config_stamp`
against this config and exits 2 on a mismatch rather than measure the wrong bound.

**The held-out control is the default, not the only option: `--no-policy` unless `--with-policy` is passed.**
The two populations `check_coverage.py` can measure differ in what they need:

  `heldout`  the held-out dataset episodes at their logged actions, replayed open-loop inside the world model.
             No environment is constructed at all, so it needs neither EGL nor OSMesa and cannot fail on
             rendering -- which matters because rendering on a CPU Pod is the part of this pipeline that has
             never been exercised in this project: docs/cloud.md records the volume attach verified 2026-11-13,
             but the coverage replay itself had nothing to run on, and the CPU Pod's 2-3x slowdown is an
             estimate, not a measurement.
  `policy`   the checkpoint's own evaluation episodes, i.e. `bcwm.eval.evaluate` stepping MuJoCo and rendering
             every frame through `bcwm.envs`. On a CPU Pod that means the OSMesa software fallback
             (`MUJOCO_GL=osmesa`, which docs/cloud.md's CPU Pod setup already contemplates); on a GPU Pod, EGL,
             the configuration Steps 0-4 actually ran in.

Why the control is the default. It is the near-in-sample set -- the calibrator was fit on windows of these same
episodes -- so it is *expected* near the target 1 - alpha = 0.90, and if it is already low the bound is stale
(the critic moved since the refit) whatever the policy does: policy coverage is only interpretable once the
control holds. And the policy sets are the expensive half on a CPU Pod. docs/cloud.md warns that OSMesa is a
slow fallback and "Do not silently keep the fallback for the benchmark: evaluation episodes in Phase 3 render
every step"; g2 is 4 checkpoints x 30 episodes x ~500 steps of software-rendered frames on a paid Pod. So this
launcher does not reach for them unless asked.

Why it is still reachable. `policy` coverage well below `heldout` is the exchangeability failure the bound is
exposed to -- the most informative comparison the diagnostic offers -- so `--with-policy` drops `--no-policy`
and adds the `policy`, `policy_flipped` / `policy_unflipped` and pooled sets, with `--eval-episodes` and
`--pool-from` to size them. It prints a warning naming what the renderer needs; it never sets `MUJOCO_GL`
itself, since only the operator knows whether this Pod has OSMesa or EGL. Note `JAX_PLATFORMS` (see the last
paragraph): on a GPU Pod, set it yourself or call `check_coverage.py` directly.

**`--pool-from` is part of that promise, so the preflight enforces it.** `check_coverage` pools a checkpoint's
policy episodes only when `step >= --pool-from`, whose default is 125000; below that it prints "(no checkpoint
at or after this step)" and still exits 0. Since each checkpoint holds only a few flipped episodes, the pooled
rate is the one readable number for the flipped half -- so a `--with-policy` run that pools nothing renders
every episode and still cannot answer. g2 is exactly that case: its steps are 25k-100k, all below the default.
This script therefore forwards the effective `--pool-from` explicitly (never inheriting the inner default) and
**refuses, in the preflight, a `--with-policy` run where no checkpoint reaches it**, naming the steps it found
and what to pass. For g2 that is `--pool-from 25000`, pooling all four checkpoints.

What pooling costs in general, and why g2 does not pay it. On an ordinary run, pooling across checkpoints mixes
policies from different points in training -- the checkpoints hold different actors, so the pooled rate belongs
to no single policy. That is what `check_coverage`'s 125000 default avoids, and on such a run a low
`--pool-from` is a real compromise. **g2 is exempt, because its actor never moved.** Under R15 actor early
stopping its rows record `agent_actor_frozen_at = 15000.0` in all four, with `agent_actor_held_bc_mse` =
0.0431557260453701 bit-identical across all four -- and that held-out BC error is a function of the actor's
parameters alone, so identical to the last bit means the same actor. (`agent_actor_loss` does vary slightly; it
is scored against a critic that is still moving, so it is not evidence against the freeze.) Only critic-side
columns change between g2's checkpoints. Pooling them therefore pools **four evaluation seeds of one frozen
policy**: `check_coverage` derives each checkpoint's eval seed in its own code as `seed * 1000 + step //
ckpt_every` (`check_coverage.py:326`), so the four sets are **independent rollouts** of that same actor, not
correlated re-reads of one. That is exactly what a readable flipped half wants, and the opposite of a
compromise -- it is the only way to get 30 x 4 independent episodes of this policy without running it again.

And the arithmetic picks 25000 over any higher step. g2's flipped-episode counts are 2, 2, 3, 3 per checkpoint
(of 30 evaluated), so `--pool-from 25000` pools 10 flipped episodes -- exactly `check_coverage`'s
`MIN_EPISODES_CI` threshold, the minimum for a bootstrap CI rather than a bare point rate -- while
`--pool-from 75000` pools only 3 + 3 = 6 and leaves the flipped half untested. 25000 is the only setting that
reaches the threshold at all.

For g2's flip numbers, `runs/g2/ours-s0/flips.md` is the system of record and `scripts/rescore_flips.py`
re-scores its views on CPU in seconds -- that needs no renderer at all, and is the cheaper answer whenever the
question is about flips rather than about coverage.

Output: `<out-dir>/<name>.csv` (the `check_coverage` CSV rows) and `<out-dir>/<name>.txt` (its stdout and
stderr, as `2>&1 | tee` in the runbook). Importing this module sets `JAX_PLATFORMS=cpu` unless the environment
already set it -- this is the CPU-Pod launcher, so the wrapped script should not go looking for an accelerator,
and that default is reported in the `--with-policy` warning because on a GPU Pod it is the wrong one. Nothing
here ever sets `MUJOCO_GL`: the default path never touches the simulator, and with `--with-policy` the renderer
is the operator's call. Exit codes are `check_coverage.py`'s -- 0 = done (whatever the coverage: a diagnostic,
not a gate), 2 = an input is missing or the config stamp does not match -- plus 2 from this script's own
preflight.
"""
import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")   # before jax is imported below (see the docstring)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_coverage as cc  # noqa: E402  (sibling script)

from bcwm.config import Config, apply_overrides, parse_overrides  # noqa: E402
from bcwm.data.vd4rl import resolve_dir  # noqa: E402
from bcwm.pipeline.artifacts import ArtifactCache  # noqa: E402
from bcwm.pipeline.run import METRICS_FILE, cache_keys  # noqa: E402

RUN_DIR = Path("/workspace/runs/g2/ours-s0")      # the g2 layout on the volume (docs/cloud.md)
DATA_ROOT = Path("/data/vd4rl")
CACHE_ROOT = Path("/cache")
OUT_DIR = Path("/workspace/runs/g2/coverage")
# Mirrors check_coverage.py's own --pool-from default. Under --with-policy we always forward the effective value
# explicitly, so the inner default is never inherited silently and this constant cannot drift us into one.
POOL_FROM_DEFAULT = 125_000


def checkpoint_steps(paths) -> list[int]:
    """The step of each `ckpt_NNNNNNN.pkl` path, in the order given."""
    return [int(p.stem.removeprefix("ckpt_")) for p in paths]


class _Tee:
    """Write to several streams at once (`2>&1 | tee` without a shell)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def preflight(run_dir: Path, data_root: Path, cache_root: Path, cfg: Config, steps, with_policy: bool = False,
              pool_from: int | None = None) -> tuple[list[str], dict]:
    """(problems, found): one message per missing or unusable input, and what was resolved on the way.

    Checks existence, the run's identity, and -- under `with_policy` -- that the checkpoints can actually fill
    the pooled sets at `pool_from`. Never loads or builds an artifact. The config stamp is `check_coverage.py`'s
    business (it owns the comparison and its error message)."""
    problems, found = [], {}
    if not run_dir.is_dir():
        return [f"run directory {run_dir} does not exist (the g2 checkpoints live on the volume, "
                f"not in this checkout)"], found
    found["run_dir"] = run_dir
    if not (run_dir / METRICS_FILE).is_file():
        problems.append(f"no {METRICS_FILE} in {run_dir}; without it task / dataset / seed / arm are unknown "
                        f"(pass --task / --dataset / --seed / --arm to check_coverage.py directly)")
    ident = SimpleNamespace(run_dir=run_dir, task=None, dataset=None, seed=None, arm=None)
    why = cc.resolve_identity(ident)
    if why is not None:
        problems.append(why)
    else:
        found.update(task=ident.task, dataset=ident.dataset, seed=ident.seed, arm=ident.arm)
    try:
        ckpts = cc.checkpoint_paths(run_dir, steps)
        if not ckpts:
            problems.append(f"no ckpt_*.pkl in {run_dir}; there is nothing to measure, and regenerating them "
                            f"is a full Phase 3 run")
        found["checkpoints"] = ckpts
        # The pooled sets are the readable number for the flipped half (check_coverage.py's docstring: each
        # checkpoint holds only a few flipped episodes). check_coverage pools a checkpoint only when
        # step >= --pool-from and otherwise just prints "(no checkpoint at or after this step)" and exits 0 --
        # so without this check a fully rendered --with-policy run can hand back empty pooled sets. g2 is the
        # case in point: its steps are 25k-100k, all below the 125000 default.
        if with_policy and ckpts:
            found["steps"] = have = checkpoint_steps(ckpts)
            if pool_from is not None and not any(s >= pool_from for s in have):
                problems.append(
                    f"--with-policy would pool nothing: no checkpoint at or after --pool-from {pool_from}, "
                    f"the steps in {run_dir} are {', '.join(map(str, have))}. The pooled sets are the readable "
                    f"number for the flipped half, so this run would render every evaluation episode and still "
                    f"not answer. Pass --pool-from {min(have)} to pool every checkpoint -- sound when the "
                    f"actor is frozen (check agent_actor_frozen_at in the run's rows), but on a still-training "
                    f"actor that pools DIFFERENT POLICIES, so prefer a higher step there; see this script's "
                    f"docstring.")
    except FileNotFoundError as e:
        problems.append(str(e))
    try:
        found["dataset_dir"] = resolve_dir(data_root, ident.task, ident.dataset) if why is None else None
    except FileNotFoundError as e:
        problems.append(str(e))
    if why is None:
        key = cache_keys(cfg, ident.arm, ident.task, ident.dataset, ident.seed)["world_model"]
        wm = ArtifactCache(cache_root).path("world_model", key)
        found["world_model"] = wm
        if not wm.is_file():
            problems.append(f"world model not cached at {wm}; this runs Phases 0-2 for no one -- check "
                            f"--cache-root, and that this checkout is the commit that produced the run")
    return problems, found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR, help=f"the run's out_dir (default {RUN_DIR})")
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT, help=f"default {DATA_ROOT}")
    ap.add_argument("--cache-root", type=Path, default=CACHE_ROOT, help=f"default {CACHE_ROOT}")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help=f"csv and log go here (default {OUT_DIR})")
    ap.add_argument("--name", help="basename of the csv / log (default: <arm>-s<seed> from the run's rows)")
    ap.add_argument("--steps", type=int, nargs="+", help="checkpoint steps (default: all in --run-dir)")
    ap.add_argument("--windows-per-episode", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--with-policy", action="store_true",
                    help="also measure the policy sets: drops --no-policy. Off by default -- it rolls out and "
                         "renders every evaluation episode, which on a CPU Pod is the OSMesa software fallback "
                         "(slow) and on a GPU Pod wants EGL and an explicit JAX_PLATFORMS")
    ap.add_argument("--eval-episodes", type=int,
                    help="policy episodes per checkpoint (default cfg.eval_episodes); --with-policy only")
    ap.add_argument("--pool-from", type=int,
                    help=f"pool policy episodes of checkpoints at or after this step (default "
                         f"{POOL_FROM_DEFAULT}, forwarded explicitly); --with-policy only, and the preflight "
                         f"refuses a run where no checkpoint reaches it")
    ap.add_argument("--override", action="append", default=[], metavar="FIELD=VALUE",
                    help="the run's run_arm.py --override items (repeatable)")
    ap.add_argument("--tiny", action="store_true", help="Config.tiny() (tests only; not a real run's config)")
    ap.add_argument("--dry-run", action="store_true", help="preflight and print the command, then stop")
    args = ap.parse_args(argv)
    for flag, value in (("--eval-episodes", args.eval_episodes), ("--pool-from", args.pool_from)):
        if value is not None and not args.with_policy:
            ap.error(f"{flag} only applies to the policy sets; pass --with-policy as well")

    cfg = Config.tiny() if args.tiny else Config.default()
    if args.override:
        cfg = apply_overrides(cfg, parse_overrides(args.override))
    pool_from = (args.pool_from if args.pool_from is not None else POOL_FROM_DEFAULT) if args.with_policy else None
    problems, found = preflight(args.run_dir, args.data_root, args.cache_root, cfg, args.steps,
                                with_policy=args.with_policy, pool_from=pool_from)
    print(f"[coverage_cpu_pod] run dir     {args.run_dir}")
    if found.get("task"):
        print(f"[coverage_cpu_pod] identity    {found['task']}/{found['dataset']} seed {found['seed']}, "
              f"{found['arm']} (from the run's rows)")
    if found.get("checkpoints") is not None:
        steps = [p.name for p in found["checkpoints"]]
        print(f"[coverage_cpu_pod] checkpoints {len(steps)}: {', '.join(steps) if steps else 'none'}")
    for k in ("dataset_dir", "world_model"):
        if found.get(k):
            print(f"[coverage_cpu_pod] {k:<11} {found[k]}")
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 2

    name = args.name or f"{found['arm']}-s{found['seed']}"
    csv, log = args.out_dir / f"{name}.csv", args.out_dir / f"{name}.txt"
    inner = ["--data-root", str(args.data_root), "--cache-root", str(args.cache_root),
             "--run-dir", str(args.run_dir), "--csv", str(csv),
             "--windows-per-episode", str(args.windows_per_episode), "--n-boot", str(args.n_boot)]
    if not args.with_policy:
        inner.append("--no-policy")
    if args.eval_episodes is not None:
        inner += ["--eval-episodes", str(args.eval_episodes)]
    if pool_from is not None:                 # explicit, so check_coverage's own default is never inherited
        inner += ["--pool-from", str(pool_from)]
    if args.steps:
        inner += ["--steps", *(str(s) for s in args.steps)]
    for item in args.override:
        inner += ["--override", item]
    if args.tiny:
        inner.append("--tiny")
    if args.with_policy:
        print("[coverage_cpu_pod] WARNING --with-policy: every evaluation episode is rolled out and rendered. "
              "That needs MUJOCO_GL=osmesa on a CPU Pod (the software fallback: slow, and never exercised here) "
              "or MUJOCO_GL=egl on a GPU Pod. This script does not set it -- export it yourself.",
              file=sys.stderr)
        print(f"[coverage_cpu_pod] WARNING --with-policy: JAX_PLATFORMS={os.environ.get('JAX_PLATFORMS')!r} "
              f"(this launcher defaults it to cpu). On a GPU Pod set it yourself, or call check_coverage.py "
              f"directly.", file=sys.stderr)
    else:
        print("[coverage_cpu_pod] held-out control only (no environment, no renderer); --with-policy adds the "
              "policy sets -- see the module docstring")
    print("[coverage_cpu_pod] running: python scripts/check_coverage.py " + " ".join(inner))
    if args.dry_run:
        print(f"[coverage_cpu_pod] --dry-run: stopping before the measurement (would write {csv} and {log})")
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        out, err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(out, f), _Tee(err, f)
        try:
            code = cc.main(inner)
        finally:
            sys.stdout, sys.stderr = out, err
    print(f"[coverage_cpu_pod] exit {code}; wrote {csv} and {log}")
    return code


if __name__ == "__main__":
    sys.exit(main())
