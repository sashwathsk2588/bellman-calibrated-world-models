# Local M2 runbook: regenerate g2 / g3a and read Phase B on the laptop

> **Historical record, not in force.** This plan was dropped on 2026-12-18. `scripts/bench_timing.py` on the M2
> measured 2.27 s/step for the teacher, 41.75 s/step for the world model and 0.83 s/step for the ensemble, about
> 50 days of CPU before any agent training. The regeneration runbook is `docs/cloud.md`, "Regeneration
> prerequisite", under rulings R18–R21. The R18 this page cites is an earlier, unmerged draft.

impl-1, 2026-12-17, task M1. Written against `59dad76`, and line numbers are against that commit. **Nothing on
this page has been run.**

The network volume `hxahiqo0cn` was deleted, and with it every checkpoint, cache entry and trace that Phase B
was going to read. Phase B is therefore read on **regenerated** runs on the author's Apple M2: 8 GB RAM,
~16 GB free disk, JAX on CPU only, and `MUJOCO_GL=glfw`, which renders fine there.

The data is already in place: `data/vd4rl/main/cheetah_run/medium/64px` has 200 of 200 episodes and `.complete`.
`resolve_dir` reads `<data-root>/main/<task>/<dataset>/64px` (`bcwm/data/vd4rl.py:19-25`), so
`--data-root` below is the `data/vd4rl` directory.

**Runtime: pending the CPU timing benchmark** (`scripts/bench_timing.py`, log at
`/Users/sashwathselvakumar/Documents/QRLWorld/runs-local/bench_m2.log`). This page gives no estimate.

## 0. Environment, set once per shell

```bash
REPO=/Users/sashwathselvakumar/Documents/QRLWorld
CHECKOUT=<absolute path of a checkout at 59dad76 or later>   # NOT $REPO itself: see below
CACHE=$REPO/cache-local
RUNS=$REPO/runs-local
cd $CHECKOUT
export PYTHONPATH=$CHECKOUT JAX_PLATFORMS=cpu MUJOCO_GL=glfw
PY=$REPO/.venv/bin/python
git -C $CHECKOUT log --oneline -1          # confirm the commit before spending hours on it
```

- **`PYTHONPATH=$CHECKOUT` is required.** `python scripts/...` puts `scripts/` on `sys.path`, not the repo root,
  so `bcwm` would resolve to the editable install (`docs/cloud.md:517-519`). That install points at the main
  checkout, whose `bcwm/world_model/rssm.py` currently has a syntax error. Do not run from `$REPO`.
- Every path is durable and local: `cache-local` and `runs-local` under `$REPO`. **Never `/tmp`**; the R14 pilot's
  checkpoints were lost with it (`docs/cloud.md:450-451`).
- **8 GB means one process at a time.** That includes the running benchmark: start step 1 only after it has
  finished. JAX compilation and the loaded dataset both hold memory, and two `run_arm`s would page.
- Check free disk (`df -h $REPO`) before each step. The size of a CPU-built cache isn't measured. g2's four
  checkpoints were 54 MB (`docs/superpowers/findings/2026-11-12-cheetah-flips.md:181-183`).
- A sleeping Mac stops the run. macOS's `caffeinate -i <command>` keeps it awake for one command. That's an OS
  tool, not something from this repo's runbooks.

## 1. Phases 0-2 for cheetah_run / medium seed 0, including the dynamics ensemble

**How the ensemble gets built.** `run_arm` trains the dynamics ensemble **only when `arm == "ensemble"`**
(`bcwm/pipeline/run.py:334-337`). An `ours` run builds teacher, world model and support, but no ensemble. No
script trains the ensemble on its own. The only path in the code is a `run_arm --arm ensemble` run.

That ensemble serves the `ours` runs and `mechanism_check` because:
- The ensemble cache key has no arm in it. It is `{task}-{dataset}-s{seed}-{wm_id}-{ensemble hash}-{calibration
  hash}-{version}` (`bcwm/pipeline/run.py:191-192`).
- `ours` and `ensemble` are both ranked arms (`bcwm/agent/td3bc.py:281-282`), so they share one `wm_id`
  (`bcwm/pipeline/run.py:183-187`).
- The g2/g3a overrides are all `agent`- or `eval`-group fields (`bcwm/config.py:27-30`), which no cache key uses.

So `cache_keys(cfg, "ours", …)["ensemble"]`, which `mechanism_check` loads, is the same file this run writes. The
same reasoning held for the original runs: g3b's ensemble was what an `ours` checkpoint looked up (spec §4.3).

The command takes its form from `scripts/run_arm.py:3-4`, plus `--override` (`scripts/run_arm.py:8-11`). The
overrides are g3b's own (`runs/g3/g3.log:39`: `actor_es_patience=4, agent_steps=100000, eval_episodes=30`).
`--out` is its own directory, per `scripts/run_arm.py:13-15`.

```bash
$PY scripts/run_arm.py --arm ensemble --task cheetah_run --dataset medium --seed 0 \
    --data-root $REPO/data/vd4rl --cache-root $CACHE --out $RUNS/g3b/ensemble-s0 \
    --override actor_es_patience=4 --override agent_steps=100000 --override eval_episodes=30
```

This one command builds Phase 0 (teacher), Phase 1 (world model), Phase 2 (support) and the ensemble, in that
order (`bcwm/pipeline/run.py:317-337`). It then starts Phase 3, an `ensemble`-arm agent, which is g3b
regenerated. Phase B doesn't read that agent; it needs only the cached ensemble.

- **Author's call:** let Phase 3 finish (a full g3b), or stop the process once the ensemble is cached.
- The ensemble is written atomically when its build finishes, before Phase 3 begins (`bcwm/pipeline/run.py:336`
  vs `:348`; `bcwm/pipeline/artifacts.py:45-46`, `:50-52`). So it is on disk exactly when `ls $CACHE/ensemble/`
  shows a `.pkl`, not a `.tmp`.
- Stopping leaves an incomplete `$RUNS/g3b/ensemble-s0`. Leave it out of anything that reads runs.

## 2. The two regenerated agents: arm `ours`, seed 0

Same command form. The overrides are g2's (`runs/g2/g2.log:22`) and g3a's (`runs/g3/g3.log:24`). Both reuse the
teacher, world model and support from step 1, because the keys are unchanged (see step 1). Each trains only
Phase 3 at 100k agent steps. That gives 4 checkpoints at the default `ckpt_every` of 25,000
(`bcwm/config.py:120`), each with 30 eval episodes rendered through glfw. Run them **one after the other**, not
together.

```bash
# g2: actor early stopping on (patience 4)
$PY scripts/run_arm.py --arm ours --task cheetah_run --dataset medium --seed 0 \
    --data-root $REPO/data/vd4rl --cache-root $CACHE --out $RUNS/g2/ours-s0 \
    --override actor_es_patience=4 --override agent_steps=100000 --override eval_episodes=30

# g3a: early stopping off (patience 0)
$PY scripts/run_arm.py --arm ours --task cheetah_run --dataset medium --seed 0 \
    --data-root $REPO/data/vd4rl --cache-root $CACHE --out $RUNS/g3a/ours-s0 \
    --override actor_es_patience=0 --override agent_steps=100000 --override eval_episodes=30
```

## 3. Mechanism check: dry-run, both runs, then combine

These are `scripts/mechanism_check.py:14-18`'s commands verbatim, except for three local substitutions:
- `/data/vd4rl` becomes `$REPO/data/vd4rl`;
- `/cache` becomes `$CACHE`;
- the `/workspace/...` run and output paths become `$RUNS/...`.

The `--override` items must be each run's own, or the config-stamp check exits 2. `--dry-run` loads the world
model, support and ensemble and checks every checkpoint's `mean_len` row, with no windows and no environment
(`scripts/mechanism_check.py:62-63`). Run it first for each run. Output goes to `$RUNS/mech/`.

```bash
$PY scripts/mechanism_check.py --data-root $REPO/data/vd4rl --cache-root $CACHE --run-dir $RUNS/g2/ours-s0 --override actor_es_patience=4 --override agent_steps=100000 --override eval_episodes=30 --dry-run
$PY scripts/mechanism_check.py --data-root $REPO/data/vd4rl --cache-root $CACHE --run-dir $RUNS/g2/ours-s0 --override actor_es_patience=4 --override agent_steps=100000 --override eval_episodes=30 --csv $RUNS/mech/g2.csv --summary-json $RUNS/mech/g2.json
$PY scripts/mechanism_check.py --data-root $REPO/data/vd4rl --cache-root $CACHE --run-dir $RUNS/g3a/ours-s0 --override actor_es_patience=0 --override agent_steps=100000 --override eval_episodes=30 --dry-run
$PY scripts/mechanism_check.py --data-root $REPO/data/vd4rl --cache-root $CACHE --run-dir $RUNS/g3a/ours-s0 --override actor_es_patience=0 --override agent_steps=100000 --override eval_episodes=30 --csv $RUNS/mech/g3a.csv --summary-json $RUNS/mech/g3a.json
$PY scripts/mechanism_check.py --combine $RUNS/mech/g2.json $RUNS/mech/g3a.json
```

- The `policy` sets render evaluation episodes. Here that is glfw on the M2, not the Pod/EGL route the script's
  docstring assumes. No `--no-policy`: `--combine` refuses a summary whose thresholds came from held-out windows.
- The g2-only form (`--combine $RUNS/mech/g2.json --fallback`, `scripts/mechanism_check.py:22`) exists for R16's
  missing-checkpoints case. Whether it applies to regenerated runs is the ruling's question (R18, in progress
  elsewhere), not this runbook's.

## 4. If the Mac sleeps or a process dies: what resumes and what restarts

| Interrupted during | On rerunning the same command | Source |
|---|---|---|
| Phase 0 / 1 / 2 or the ensemble build | Every **finished** artifact is reused from `$CACHE`. The interrupted one restarts from scratch, because only a complete artifact is ever written (temp file plus `os.replace`), so a partial one never exists. An unreadable pickle is deleted and rebuilt. | `bcwm/pipeline/artifacts.py:32-47`, `:50-52` |
| Phase 3 (the agent) | **Restarts from step 0.** `run_arm` truncates `metrics.jsonl` at the start of every run. Nothing resumes an agent from a checkpoint. | `bcwm/pipeline/run.py:291-293`, `:300-301` |
| `mechanism_check` | Restarts. It writes its CSV and JSON only at the end. | `scripts/mechanism_check.py:418-426`, after the checkpoint loop |

**A trap after a Phase 3 restart: stale checkpoint files.**
- A restarted run truncates `metrics.jsonl` but doesn't delete old `ckpt_*.pkl`. It only overwrites each one when
  it reaches that step again.
- If a second interruption leaves a `ckpt_*.pkl` from the first attempt with no matching row,
  `mechanism_check --dry-run` exits 2, naming the step that has no `mean_len`.
- Before rerunning an interrupted agent, **move its out directory aside** (for example `mv $RUNS/g2/ours-s0
  $RUNS/g2/ours-s0.aborted-1`). Don't delete it. Then rerun into a clean directory.

## What this page does not settle

- **Runtime:** pending the benchmark.
- **Disk use of a CPU-built cache:** unmeasured.
- **Whether regenerated runs answer R16** in the place of the deleted originals: that is ruling R18's call,
  written in parallel, which this page does not touch.
