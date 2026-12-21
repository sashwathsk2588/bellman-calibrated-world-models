# Cloud runbook (Task 14)

Everything here runs on a **rented GPU box**. The laptop (8 GB RAM, tight disk) never builds the image,
never downloads V-D4RL, and never runs the benchmark. `scripts/fetch_vd4rl.sh` refuses to run on macOS.

**Volume `hxahiqo0cn` was deleted (notice, 2026-12-20).** The author reports that the Runpod network volume
`hxahiqo0cn` was deleted around 2026-12-06; this repo cannot confirm that, so it is recorded on the author's word.
Lost with it: the g2, g3a and g3b checkpoints; the cached world model, teacher, support index and ensemble; the run A
/ G1 `zz_sigma*.npz` traces; the cheetah_run/medium data copy; the code bundle. What survives is the records under
`runs/` (`bc_g1`, `bc_noise`, `g2`, `g3`): CSVs, `metrics.jsonl`, flip reports, summaries and logs. Wherever this file
names the volume or reads its contents, it describes what was true on the date given, not what exists now. On
2026-12-20 the author chose to regenerate in cheetah_run/medium; see "Regeneration prerequisite" below and ruling R18
in `docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md`.

**Status of this document: Steps 0-4 ran once, on Runpod (2026-11-07; see "On Runpod" under Step 1 and the
Results in Step 5).** The Dockerfile itself has still never been built: Runpod has no Docker inside a Pod, so its
steps ran in a venv instead. Step 2 used a 100-episode Hugging Face subset, because Google Drive was refusing
downloads. The rewritten fetch script (one folder, by id) has been tested only against a fake `gdown`.

Files:

| File | Purpose |
|---|---|
| `docker/Dockerfile` | CUDA 12.4.1 + cuDNN runtime, Ubuntu 22.04, Python 3.11, `jax[cuda12]==0.10.2`, the package, `gdown`, `MUJOCO_GL=egl`; dependency layers precede the source copy |
| `constraints.txt` | exact versions the tests passed with locally (jax/jaxlib 0.10.2, flax 0.12.8, optax 0.2.8, mujoco 3.16.0, dm_control 1.0.49, numpy, scipy); every `pip install` in the image uses it, and `tests/test_pins.py` fails if an environment drifts from it |
| `.dockerignore` | keeps `.venv`, `.git`, caches and data out of the build context |
| `scripts/fetch_vd4rl.sh` | `TASK DATASET [--folder-id ID]`: downloads only `main/TASK/DATASET/64px` by its Drive folder id, with retries (`--whole-folder` for the old full download) |
| `scripts/check_camera.py` | eval camera vs dataset `is_first` frames (PASS / FAIL at 10/255) |
| `scripts/bench_timing.py` | runs 1% of each phase for the `ours` and `ensemble` arms, projects GPU-hours, PASS / FAIL / INVALID against `max_gpu_hours_per_run` |
| `scripts/check_support.py` | after Phases 0-2 are cached: in-support rates of logged / perturbed / uniform-random actions on held-out latents, PASS / FAIL |
| `scripts/check_coverage.py` | after a run: per-checkpoint, per-horizon empirical coverage of the calibrated Bellman bound on held-out and policy episodes (see "Coverage of the calibrated bound") |
| `scripts/coverage_cpu_pod.py` | the above on a **CPU** Pod, held-out control by default (`--no-policy`; `--with-policy` adds the renderer-bound policy sets, and is refused when no checkpoint reaches `--pool-from`): preflights run dir, checkpoints, dataset and the world-model cache key, then writes `<out-dir>/<arm>-s<seed>.{csv,txt}`. `--dry-run` checks the inputs and prints the command without measuring |
| `scripts/rescore_flips.py` | re-scores a run's checkpoint rows on the one shared `bcwm.eval.flips` rule from `metrics.jsonl` alone (no rebuild, no simulator) and checks every field of every view against the run's recorded `flips.json`; exit 3 = they differ. Does not validate the labels themselves |
| `scripts/rescore_traces.py` | re-labels saved torso-zz traces (`zz_sigma*.npz`, run A / G1) on the shared `bcwm.eval.flips` rule, one CSV row per file, CPU only; `--old-csv` adds the old rates after checking each trace is the same checkpoint (see "Re-scoring run A / G1 traces") |

## 0. Pre-flight on the GPU box

You need Docker with the NVIDIA container toolkit (on Runpod, which has no Docker inside a Pod, see "On Runpod"
under Step 1), and about 1 GB of free disk per V-D4RL setting: Step 2 fetches one 64px folder, about 200 MB for
`cheetah_run/medium`. Check:

```bash
nvidia-smi                      # note the GPU model and the $/hr from the provider's page (Step 5)
df -h /data /cache              # create them first: sudo mkdir -p /data /cache && sudo chown $USER /data /cache
git clone <this repo> && cd <repo>
git checkout main
mkdir -p runs                   # mounted into the container; ledger and benchmark output go here
```

## 1. Build the image and run the full test suite

```bash
docker build -f docker/Dockerfile -t bcwm:cloud .

# a helper used by every later step: GPU, data, cache and run output mounted
bcwm() { docker run -i --gpus all --rm -v /data:/data -v /cache:/cache -v "$PWD/runs:/app/runs" bcwm:cloud "$@"; }

bcwm python -c "import jax; print(jax.devices())"   # expect [CudaDevice(id=0)], NOT [CpuDevice(id=0)]
bcwm pytest -v                                      # everything, including the `sim` and `slow` tests
```

**Expected:** the JAX line lists a CUDA device, and `pytest -v` ends with all tests passed (254 were
collected on the laptop when this was written; the count grows with later tasks), no failures, no errors.
The `sim` tests must run, not skip: they render with MuJoCo through EGL.

If the `sim` tests fail with an EGL / GL error:

1. Confirm the container sees the NVIDIA EGL driver: `bcwm bash -c 'ls /usr/share/glvnd/egl_vendor.d/'`
   should list an NVIDIA entry (the image sets `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics`).
2. Software fallback (slow, but fine to unblock tests): `docker run ... -e MUJOCO_GL=osmesa ...`.
   Do not silently keep the fallback for the benchmark: evaluation episodes in Phase 3 render every step.
3. Write what happened in the Results section. Do not skip the `sim` tests.

On a GPU, JAX runs float32 matmuls at reduced (TF32-like) precision by default. `tests/conftest.py` therefore sets
full precision for the test run; without it, 8 tests that compare two computations exactly or to ~1e-6 fail on an
RTX 4090 although the code is correct. Training keeps JAX's default.

### On Runpod (no Docker)

A Runpod Pod is itself a container, so `docker build` and the `bcwm` helper do not work there. This is what ran
Steps 0-4 on 2026-11-07 (Results below):

- **Pod:** Secure Cloud (network volumes attach only there), image
  `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` (official template `runpod-torch-v240`: the same CUDA
  12.4.1, Ubuntu 22.04 and Python 3.11 as `docker/Dockerfile`, and it runs `sshd`), port `22/tcp` with `startSsh`,
  30 GB container disk, env `MUJOCO_GL=egl`.
- **Storage:** a network volume in the Pod's data center mounted at `/workspace`, with `/data -> /workspace/data` and
  `/cache -> /workspace/cache` symlinked, so the data and the artifact cache outlive the Pod. The container disk is
  wiped when a Pod stops.
- **2026-12-20:** the volume described here no longer exists (see the notice at the top); "Regeneration prerequisite"
  below, Step 0, covers storage.
- **Code:** the repo has no remote, so copy a bundle: `git bundle create bcwm.bundle main` on the laptop, `scp` it to
  `/workspace`, then `git clone -b main /workspace/bcwm.bundle /root/QRLWorld` on the Pod.
- **Environment:** the Dockerfile's steps, run in place:
  ```bash
  apt-get update && apt-get install -y --no-install-recommends libegl1 libgl1 libosmesa6 zip unzip
  python3.11 -m venv /root/venv && . /root/venv/bin/activate && cd /root/QRLWorld
  pip install --no-cache-dir -c constraints.txt "jax[cuda12]==0.10.2"
  python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; print('\n'.join(p['dependencies'] + p['optional-dependencies']['dev']))" > /tmp/req.txt
  pip install --no-cache-dir -c constraints.txt -r /tmp/req.txt gdown
  pip install --no-cache-dir -c constraints.txt -e '.[dev]'
  ```
- **Commands:** wherever this runbook writes `bcwm <command>`, run `<command>` in that venv from `/root/QRLWorld`.
  Run long jobs under `nohup setsid ... &`, with output to `/workspace/runs`, so a dropped SSH session does not
  kill them.

## 2. Fetch one V-D4RL setting and load it

**Fetch on a cheap machine, not on the GPU box.** The download is slow, rate-limited and of unknown size
(see the caveats below), and the GPU box bills the whole time. Prefer a small CPU instance (or the
provider's cheapest box) that writes into a **persistent volume** you then attach to the GPU box, or fetch
straight into a persistent volume / network disk from such an instance. Only fall back to fetching on the
GPU box if the provider cannot move a volume between instances, and then count the fetch time in the
ledger (Step 5). The commands are the same either way; the `bcwm` helper only needs `/data` mounted.

```bash
bcwm bash scripts/fetch_vd4rl.sh cheetah_run medium
```

Expected output ends with `fetched: /data/vd4rl/main/cheetah_run/medium/64px` and a line `npz files: N`
(N is the episode count: 200 episodes of 500 transitions for `cheetah_run/medium`, about 100K transitions, as in
V-D4RL Table 5). Then load it with the default `expected_len` check:

```bash
bcwm python - <<'PY'
from pathlib import Path
from bcwm.config import Config
from bcwm.data.vd4rl import load_episodes, resolve_dir

cfg = Config.default()
eps = load_episodes(resolve_dir(Path("/data/vd4rl"), "cheetah_run", "medium"), cfg.action_repeat)
print(len(eps), "episodes,", sum(len(e["action"]) - 1 for e in eps), "transitions")
PY
```

**Expected:** no exception (a `ValueError` about episode length means `action_repeat` does not match how the
data was recorded: stop and report), and about 100,000 transitions in total.

### Data fetch caveats (read before trusting the script)

- **Layout (seen on 2026-11-07).** The Drive folder `15HpW6nlJexJP5A4ygGk-1plqt9XdcWGI` holds `distracting/`
  and `main/TASK/DATASET/{64px,84px}/` with one `.npz` per episode (no zip archives); `mixed` is the folder
  `medium_replay`. `gdown --folder` listed it without hitting any file-count limit.
- **One folder, by id.** The script fetches only `main/TASK/DATASET/64px`, by its Drive folder id, from a table in
  the script (`cheetah_run`: `medium`, `medium_expert`, `mixed`). For any other setting, `walker_walk` included,
  pass `--folder-id ID`: open the folder in the Drive web UI, where the id is the last part of its URL.
  `--whole-folder` keeps the old behaviour (download the whole folder, tens of GB, and move the wanted directory
  out), but use it only to discover an id. It sends thousands of requests, and on 2026-11-07 that is what got
  Drive to refuse every further download from the box.
- **Rate limits.** Drive refuses individual files under load ("Cannot retrieve the public link of the file ...
  or have had many accesses"). The script retries `VD4RL_RETRIES` times (default 3, `VD4RL_RETRY_WAIT` seconds
  apart, default 60) with `gdown --continue`, so fetched files are kept. It writes a `.complete` marker only
  after a clean attempt, so rerunning resumes a partial folder. If Drive keeps refusing, wait for its quota to
  reset (often about a day), or use a copy of the folder in your own Drive.
- **Hugging Face mirror (partial).** `conglu/vd4rl` on Hugging Face has `vd4rl/main/cheetah_run/medium/64px`, but
  only **100 of the 200** episodes on Drive (the same files, about 50K transitions). It is enough for Steps 3-4,
  since timing is per step, but not for the pilot or the main runs: the published baselines use the full
  datasets. `scripts/fetch_vd4rl_hf.sh TASK DATASET` fetches it (sizes and sha256 checked), with `curl` from
  `https://huggingface.co/datasets/conglu/vd4rl/resolve/main/vd4rl/main/TASK/DATASET/64px/<file>.npz`.
- The script is idempotent: a folder with its `.complete` marker is reported and left alone.

## 3. Check that the eval camera matches the data

```bash
bcwm python scripts/check_camera.py --task cheetah_run --dataset medium --data-root /data/vd4rl
```

It compares the per-channel mean (0-255) of 20 `make_env("cheetah_run", 0).reset()` frames against every
dataset `is_first` frame. **Expected:** the last line starts with `PASS` (every channel within 10/255).
On `FAIL`: the camera in `bcwm/envs/dmc.py` (`CAMERA_ID`) is wrong for this task; fix it in Task 3 before going
any further, since every evaluation score depends on it. Repeat for `walker_walk` once its data is fetched.

## 4. Time the pipeline

```bash
set -o pipefail      # so the pipeline's exit status is the benchmark's, not tee's
bcwm python scripts/bench_timing.py --task cheetah_run --dataset medium --data-root /data/vd4rl \
    --ledger /app/runs/ledger.csv --usd-per-hour <price from the provider, e.g. 0.55> 2>&1 | tee runs/bench.txt
echo "exit code: $?"
```

Exit codes: 0 = PASS, 1 = FAIL, 2 = INVALID. In any case the **last line of the output** is the verdict; read
it even if you do not look at the exit code.

The table goes to stdout and progress to stderr (hence `2>&1` for the tee). The benchmark runs 1% of the
steps of each phase for **both** arms the pilot runs on a seed, `ours` and `ensemble`; every step-driven phase
is run three times (throwaway, short, timed), so expect it to take on the order of tens of minutes (my
estimate, not measured).

Output format (numbers below are placeholders to show the shape, not predictions):

```
arm: ours
phase                 measured s   projected h
----------------------------------------------
phase0_teacher             ...          ...
phase1_world_model         ...          ...
phase2_support             ...          ...
phase3_agent               ...          ...
----------------------------------------------
total (Phases 0-3)         ...          ...

arm: ensemble
phase0_teacher             ...          ...
phase1_world_model         ...          ...
phase2_support             ...          ...
phase2_ensemble            ...          ...
phase3_agent               ...          ...
----------------------------------------------
total (Phases 0-3)         ...          ...

phase0: ... ms/step, teacher support ... s
...
PASS: projected X.XX GPU-hours <= 8.00 (max_gpu_hours_per_run) [worst arm: ensemble]
```

**Expected:** the last line is `PASS` (exit code 0): the **larger** of the two arm totals is at most
`max_gpu_hours_per_run` = 8.0. The command exits 1 on `FAIL` (either arm over the cap) and 2 on `INVALID`.

How to read it:

- *measured s* is the compile-free cost of the timed slice (per-step cost times the steps run, plus the
  fixed-cost items). *projected h* is that per-step cost times the full step count from `Config.default()`.
  JIT compile is removed by differencing a short and a longer run (see the script's docstring); the
  `ms/step` notes show the underlying numbers, so look at them if a row looks off.
- The cap is Phases 0-3 combined for one (setting, seed), and the pilot runs the `ensemble` arm on the same
  seed, so both arms are costed standalone (cold cache) and the verdict uses the larger total. The
  `ensemble` arm adds `phase2_ensemble` (`train_dyn_ensemble`) and its Phase 3 uses the ensemble stop signal
  with threshold matching, which makes each gate refit more expensive; those are measured separately.
- Phase 3 is projected from four unit costs per arm (real-only step, imagined step, one gate refit, one
  checkpoint = `eval_episodes` evaluation episodes + diagnostic) times the event counts that the full config
  implies, so the periodic costs are not scaled by 1%. This includes checkpoint evaluation because `run_arm`
  charges it to `phase3_agent` in the ledger. Evaluation needs the simulator, so this step needs working EGL.
- Not included: per-run JIT compile (about a minute per phase, paid on every launch) and data loading.
  Leave some margin: a projection right at the cap has no room for the compile and loading overhead.
- **INVALID** (exit code 2): at least one measured slope was non-positive, i.e. timing noise exceeded that
  phase's per-step cost at this slice size, so the projection is not trustworthy (a clamped slope makes the
  projection too low, which would otherwise read as PASS). The last line names the offending phases. Rerun
  with a larger `--frac` (e.g. `--frac 0.03`). The ledger row is still written: the run cost real money.

**If it FAILs** (either arm's projected total above 8.0 h): shrink `deter`, `hidden`, or the step counts
**globally** in `Config.default()` (`bcwm/config.py`; never per dataset), record the change in the log below,
and rerun this step. Remember that changing any field changes the cache hash, so nothing cached under the old
config is reused.

### Config changes made after benchmarking

| Date | Field | Old | New | Reason (projected hours before / after) |
|---|---|---|---|---|
| 2026-11-11 | `err_threshold_rel` | 0.1 | 0.5 | Pilot gate shut, not a benchmark change: `ours/s0` had `zero_len_frac` 0.92-0.95 from 100k on. A replay of its checkpoints showed that the Bellman bound, not the support check, cuts the rollouts (plan2-rulings R13). |

(Leave empty if the first benchmark passed.)

## 5. Record the hardware, the price and the spend

Fill in the Results table below, and add the benchmark's own spend to the ledger. The `--ledger` flag in
Step 4 already appended one row (`phase = bench_timing`, the wall time of the benchmark at `--usd-per-hour`).
Check it:

```bash
cat runs/ledger.csv        # header + a bench_timing row; usd = gpu_hours * usd_per_hour
```

If you ran the benchmark without `--ledger`, add the row by hand with `CostLedger.record` using the wall time
from the provider's billing page. Also add the cost of Step 1-3 (the box was rented while you built the
image and fetched data) if you want the ledger to match the invoice.

Plan 2 keeps the Phase 3 latents on the GPU when they fit (`agent_device_latents` = 1.0 in `metrics.jsonl`),
which changes Phase 3 step time, so rerun the Step 4 timing benchmark on Plan 2 code before trusting its projection.

### Results (fill in on the GPU box; blank = not yet run)

| Item | Value |
|---|---|
| Date | 2026-11-07 |
| Provider / instance | Runpod Secure Cloud, EU-RO-1, Pod `ddwp10g5pp2i6q` (terminated), network volume `hxahiqo0cn` (100 GB, kept) |
| GPU type | NVIDIA GeForce RTX 4090, 24 GB (driver 595.91.07, host CUDA 13.2); 32 vCPUs, 187 GB RAM |
| $/hr (as billed) | $0.89 (catalog Secure price; whole session ~62 min, ~$0.92 by the clock, plus the volume at ~$0.07/GB/month) |
| Image tag / git commit | `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` + venv from `constraints.txt` (see "On Runpod") / `813aa7f` |
| Step 1: `pytest -v` | 439 passed / 8 failed / 0 skipped (`sim` tests ran with EGL). The 8 were GPU-precision failures: 7 pass at full matmul precision, and `test_teacher_update_folds_unfolded_stacks_on_device` needs a tolerance on GPU. Both are fixed in `tests/` after this run, but the fix has not been re-run on a GPU. |
| Step 2: episodes, transitions | 100 episodes, 50,000 transitions: the Hugging Face subset, because Drive was refusing downloads. The full Drive folder has 200 episodes (~100K). |
| Step 3: camera check (max channel diff, PASS/FAIL) | 0.16, PASS |
| Step 4: projected h per phase (0 / 1 / 2 / 3) | `ours`: 0.20 / 1.40 / 0.00 / 0.59; `ensemble`: 0.20 / 1.40 / 0.00 (+0.03 ensemble) / 0.63 |
| Step 4: projected total, `ours` arm / `ensemble` arm (limit 8.0 for the larger) | 2.19 / 2.25, PASS |
| Step 4: `phase2_ensemble` projected h | 0.03 |
| Benchmark wall time and spend (ledger row) | 0.105 h, $0.093 at $0.89/h |
| Drive layout notes (anything the fetch script had to work around) | The whole-folder download pulled `distracting/` first and triggered Drive's per-file refusals, so the script now fetches one 64px folder by id. Phase 2 was timed on half the data (1.0 s measured), which is negligible against the total. |

> 2026-12-20: the network volume `hxahiqo0cn` named in the second row ("Provider / instance") was deleted (see the
> notice at the top). This table is the 2026-11-07 record.

## 6. Commit

On the GPU box (or back on the laptop after copying `docs/cloud.md` over), commit the filled-in
`docs/cloud.md` plus any `Config.default()` change:

```bash
git add docs/cloud.md bcwm/config.py      # only the files you changed
git commit -m "chore(cloud): docker image, data fetch, timing benchmark"
```

(The code for this task, `docker/Dockerfile`, `scripts/*`, tests and this runbook, is already committed
under that message. Use the same message for the results commit or a `docs(cloud): record benchmark` one.)

## Running a single arm afterwards

```bash
bcwm python scripts/run_arm.py --arm ours --task cheetah_run --dataset medium --seed 0 \
    --data-root /data/vd4rl --cache-root /cache --out runs/ours-s0 --ledger runs/ledger.csv
```

`run_arm.py` records per-phase GPU-hours to the same ledger, which `CostLedger.check_can_launch` uses to
guard the budget.

## Regeneration prerequisite

**Added 2026-12-20.** Volume `hxahiqo0cn` is gone (notice at the top of this file), so the inputs of the coverage
check, the trace re-score and the mechanism check (Phase B) have to be rebuilt before any of them can run. Nothing
below has been run; the author launches every paid step, and the author's decisions are marked OPEN where they are not
yet made.

**What this is, and is not.** These are new runs from the same config and seed, **not** the lost runs. Under current
code the cache keys and `config_stamp`s come out the same as the lost runs' (computed, read-only, at `253cd43`:
`docs/superpowers/findings/2026-12-20-phase-b-inputs.md`). Two things are not established. First, the code of the
training phases was not diffed between `4737e04` and `253cd43`; `4737e04` is the commit of G1, g2 and g3
(`docs/superpowers/findings/2026-11-12-cheetah-flips.md:132`, `:177`; `runs/g3/g3.log:2`), not of everything lost.
Second, run A ran at `4a6db1c` (`docs/superpowers/findings/2026-11-12-cheetah-flips.md:81`) and already loaded a
cached world model, so the lost teacher and world model were built earlier, at a commit these docs do not establish.
Both hashes are pre-rewrite; `docs/commit-map.md` maps them. Scores, `mean_len` and flips may differ from the lost
runs. Ruling R16 is unchanged and is read on the new runs' own checkpoints and their own logged `mean_len` (R18 in
`docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md`).

**Keep the new runs apart from the surviving records.** A new g2-type run gets the same `config_stamp` as the lost
one, so the stamp check (`scripts/mechanism_check.py:305`) accepts the surviving `runs/g2/ours-s0/metrics.jsonl`
beside new checkpoints. No code catches that mix, and the surviving `mean_len` rows belong to the lost run. Do not
copy the repo's `runs/g2` or `runs/g3` into a new run directory, and do not copy new files over them.

**Step 0: storage and setup.** The commands in this file assume `/workspace`, `/data` and `/cache` on a network volume
("On Runpod", Step 1). No line of this runbook creates one. The recorded price is ~$0.07/GB/month (Results table,
`$/hr` row, `docs/cloud.md:278`). Setup is the "On Runpod" bullets (`:80-105`), bundling current `main` rather than
the commit that produced the runs.

**Step 1: data.** Verbatim from `docs/cloud.md:117`:

```bash
bcwm bash scripts/fetch_vd4rl.sh cheetah_run medium
```

Cost: no runbook figure (size about 200 MB, `:39-40`; the runbook calls the download "slow, rate-limited and of
unknown size", `:109-110`). Fetch it on a cheap machine, not the GPU box (`:109-114`).

DECIDED (author, 2026-12-20, R20): the Hugging Face mirror. The Drive folder has 200 episodes, about 100K transitions, and has been
rate-limited (`:120-122`, `:150-154`). The Hugging Face mirror has 100 of the 200 episodes, and the runbook says it is
not enough for the pilot or the main runs (`:155-159`). Dataset content is in no cache key, so the cache cannot tell
the copies apart: never mix copies under one cache root. Evidence, laid out and not resolved: run A and G1 logged
80,000 train and 9,000 held-out transitions (`runs/bc_noise/s0.log:2`, `runs/bc_g1/s0.log:22`), 89,000 in all. That is
more than the mirror's 50,000 and fewer than the full set's ~100,000. Ruling R13 records the 2026-11-11
cheetah_run/medium `ours/s0` run as 178 episodes (`docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md:33`). 178 x
500 = 89,000 transitions, and `split_episodes` at `heldout_frac` 0.1 (`bcwm/config.py:52`) holds out round(17.8) = 18 episodes
(`bcwm/data/vd4rl.py:70`), which gives exactly 80,000 train / 9,000 held-out, the logged counts. 178 is neither the
200-episode nor the 100-episode copy, and the repo does not record why it was 178. With the mirror, skip the Drive
command above and run `bash scripts/fetch_vd4rl_hf.sh cheetah_run medium` (added after R20; needs curl and python3).

**Step 2: the g2-type `ours` run.** Verbatim from `docs/superpowers/findings/2026-11-12-cheetah-flips.md:179-181`:

```
scripts/run_arm.py --arm ours --task cheetah_run --dataset medium --seed 0 --data-root /data/vd4rl \
    --cache-root /cache --out /workspace/runs/g2/ours-s0 --ledger /workspace/runs/ledger.csv \
    --override actor_es_patience=4 --override agent_steps=100000 --override eval_episodes=30
```

From an empty cache this run also builds the teacher, the world model and the support index. Cost of that cold run: no
runbook figure. Related figures, each with its caveat:
- ~54 min, ~$1.98 on an A100 at $2.19/h, reported by the lead and "not checkable locally"
  (`findings/2026-11-12-cheetah-flips.md:177`). That run **loaded** a cached world model. The flips file does not say
  so there; the near-zero `phase1_world_model` GPU-hours in `gpu_hours_by_phase` of `runs/g2/summary.json` (a log
  record, not a runbook figure) does.
- Benchmark projections of 0.20 h (teacher) and 1.40 h (world model) on an RTX 4090 (`docs/cloud.md:283`). They were
  measured at commit `813aa7f` on the 100-episode Hugging Face subset (`:279`, `:281`, `:287`), and the runbook says
  to re-time the benchmark before trusting its projection (`:268-269`).

**Step 3: an ensemble-arm run (g3b's role).** Required: `run_arm` builds the ensemble only when `arm == "ensemble"`
(`bcwm/pipeline/run.py:335-337`), and `scripts/mechanism_check.py:314` loads it. Phase B reads only this run's cache
entry, not its checkpoints. Cost of this 100k-step run: no runbook figure. Figures for an ensemble arm at other
settings, not for this run: the benchmark projects 2.25 GPU-h in total for the 250k-step arm on an RTX 4090
(`:284`, same caveats as above), and the flips file gives "~$2.4 (≈ 4.2 h at $0.57/h)" for one ensemble arm
(`findings/2026-11-12-cheetah-flips.md:72`; see the "$2.4" warning below).

**Step 4: the g3a-type `ours` run**, for R16's second policy. Cost of this 100k-step run: no runbook figure.

**No verbatim launch command for steps 3 and 4 was ever recorded.** `runG3.sh` was on the volume and is gone
(`:727-728`). What follows is a derivation, not a quote: the step 2 command with only `--arm`, `--out` and the
`--override` values replaced, every other argument identical. DERIVED, not verbatim:

```
# step 3, g3b's role
scripts/run_arm.py --arm ensemble --task cheetah_run --dataset medium --seed 0 --data-root /data/vd4rl \
    --cache-root /cache --out /workspace/runs/g3/g3b-ensemble-es4 --ledger /workspace/runs/ledger.csv \
    --override actor_es_patience=4 --override agent_steps=100000 --override eval_episodes=30

# step 4, g3a's role
scripts/run_arm.py --arm ours --task cheetah_run --dataset medium --seed 0 --data-root /data/vd4rl \
    --cache-root /cache --out /workspace/runs/g3/g3a-ours-es0 --ledger /workspace/runs/ledger.csv \
    --override actor_es_patience=0 --override agent_steps=100000 --override eval_episodes=30
```

Sources of each substitution. g3b: `--arm ensemble` from the run id at `runs/g3/g3.log:52`; `--out` from
`runs/g3/g3b-ensemble-es4.summary.json:2`; overrides 4 / 100000 / 30 from `runs/g3/g3.log:39`. g3a: `--arm ours` from
the run id at `runs/g3/g3.log:36`; `--out` from `runs/g3/g3a-ours-es0.summary.json:2`; overrides 0 / 100000 / 30 from
`runs/g3/g3.log:24`.

**What each step unblocks.** The coverage check needs steps 1 and 2. Phase B under R16 as written needs steps 1 to 4.
No total is given, because the runbook has none.

**Do not read "$2.4" as the price of retraining the world model.** The records use that figure for three different
things: "add ~$2.4 to retrain it" and "one TD3+BC `ensemble` arm ... ~$2.4"
(`findings/2026-11-12-cheetah-flips.md:69`, `:72`), and the cost of one whole `ours/s0` run in "Flip-separated
diagnostic" below (`docs/cloud.md:613`).

**Proposals.** Ways to shrink or move this regeneration are written up, not adopted, in
`docs/superpowers/specs/2026-12-20-phase-b-regeneration-amendments.md`.

## Coverage of the calibrated bound (optional diagnostic)

**Post-hoc and exploratory.** Added after the R14 pilot results, with its flipped / unflipped split; not
pre-registered, and it enters neither `decide_pilot` nor the rho(bellman, gap) - rho(latent, gap) statistic.

Needs a finished (or partial) run: the arm's cached world model under `/cache`, the run's `ckpt_*.pkl`
files and its `metrics.jsonl` (for the config stamp), checked out at the commit that produced the run (or one
with the same `ARTIFACT_VERSION`s and config defaults). It trains nothing; the cost is the evaluation episodes
(one `evaluate` per checkpoint, like a run's checkpoint hook) plus the open-loop windows. **No GPU needed**: run
it on a CPU Pod in the volume's data center.

> 2026-12-20: the cached world model and checkpoints this section reads were on the deleted volume `hxahiqo0cn`; see
> the notice at the top and "Regeneration prerequisite" above.

**First check the inputs exist.** `/cache` is on the network volume, but `runs/` lives under the repo checkout on
the container disk unless it was pointed at `/workspace/runs`; a terminated Pod took it with it. On the Pod:
`ls /cache/world_model/ runs/pilot/*/s*/ckpt_*.pkl /workspace/runs/pilot/*/s*/ckpt_*.pkl 2>/dev/null`. Without
the checkpoints there is nothing to measure, and regenerating them is a full Phase 3 run per (arm, seed).

**CPU Pod setup.** Same as Section 1 (Secure Cloud, the volume `hxahiqo0cn` at `/workspace`, `/data` and `/cache`
symlinked, the repo cloned from the bundle **at the commit that produced the run**), except: install plain
`pip install --no-cache-dir -c constraints.txt "jax==0.10.2"` instead of `jax[cuda12]`, and export
`JAX_PLATFORMS=cpu MUJOCO_GL=osmesa` (no EGL without a GPU; `libosmesa6` is in the apt line). A CPU Pod can
attach this volume: verified 2026-11-13 with a `cpu3c` Pod in EU-RO-1, volume mounted read-write at `/workspace`.
`--wait` timed out on create, but `pod get` then showed the mapped SSH ip:port, so check with `pod get` rather than
relying on `--wait`.

> 2026-12-20: the CPU Pod setup above attached volume `hxahiqo0cn`, which was deleted; the 2026-11-13 attach check is
> a dated record, not a current one.

**For future runs.** As of 2026-11-13 the volume holds no R14 pilot checkpoints: `/workspace/runs` has only the stale
pre-R13 `runs/pilot/ours/s0` (stamp `5c647b8297-cc7e6b1353-v9e4bd1`, gate shut at zero_len_frac 0.94), so the
loop below has nothing to run on today. Its stamp differs from current code, so this script refuses it (exit 2)
unless run from the commit that produced it; that would measure the old 0.1-threshold calibrator. New runs log
coverage inline (see the next paragraph), so this replay is needed only for the episode CIs and the flipped split.

```bash
mkdir -p /workspace/runs/coverage
for arm in ours ensemble; do for s in 0 1 2; do
  python scripts/check_coverage.py --data-root /data/vd4rl --cache-root /cache \
      --run-dir /workspace/runs/pilot/$arm/s$s --eval-episodes 30 \
      --csv /workspace/runs/coverage/$arm-s$s.csv 2>&1 | tee /workspace/runs/coverage/$arm-s$s.txt
done; done
```

### On a CPU Pod, via `scripts/coverage_cpu_pod.py` (held-out control by default)

For a run whose checkpoints are still on the volume, `scripts/coverage_cpu_pod.py` is the launcher to use. It
preflights every input — run dir, `metrics.jsonl`, the `ckpt_*.pkl`, the dataset directory and the **world-model
cache key it derives from the run's own rows** — and exits 2 naming what is missing before an episode is loaded,
so a wrong `--cache-root` costs seconds instead of a Pod-hour. `--dry-run` stops after that check.

It passes `--no-policy` **by default, not always**. The held-out control needs no environment, so it cannot fail
on rendering; the `policy` sets roll out and render every evaluation episode, which on a CPU Pod means the
OSMesa software fallback this section's setup already contemplates, and on a GPU Pod means EGL. Default off
because that is the expensive half — §1's fallback note warns "Do not silently keep the fallback for the
benchmark: evaluation episodes in Phase 3 render every step", and g2 is 4 checkpoints x 30 episodes x ~500
software-rendered steps on a paid Pod — and because the control is the one to read first: it is expected near
1 - alpha = 0.90, and if it is already low the bound is stale whatever the policy does.

`--with-policy` opts in, with `--eval-episodes` / `--pool-from` to size the sets. It warns that the renderer is
needed and never sets `MUJOCO_GL` itself — export `MUJOCO_GL=osmesa` (CPU Pod) or `egl` (GPU Pod) first. Note
the launcher defaults `JAX_PLATFORMS=cpu`, so on a GPU Pod set that yourself or call `check_coverage.py`
directly. Honest caveat either way: **rendering on a CPU Pod has not been exercised in this project** — the
2026-11-13 check verified only the volume attach, and the 2-3x CPU slowdown above is an estimate.

Worth knowing that `policy` coverage well below `heldout` is the exchangeability failure the bound is exposed
to, i.e. the most informative comparison this diagnostic offers — so `--with-policy` is the interesting run
once the control holds. For g2's flip numbers, though, `runs/g2/ours-s0/flips.md` plus
`scripts/rescore_flips.py` answer on CPU in seconds with no renderer, rather than the `policy_flipped` split.

> 2026-12-20: the g2 checkpoints this launcher reads were on the deleted volume; it has nothing to run on until steps
> 1 and 2 of "Regeneration prerequisite" are done. `--pool-from 25000` below is justified by the lost g2 run's frozen
> actor and its 10 flipped episodes. Before using it on a regenerated run, check that run's own
> `agent_actor_frozen_at` and flipped-episode counts: pooling a still-training actor mixes policies.

```bash
# g2: the checkpoints are at /workspace/runs/g2/ours-s0 (only metrics.jsonl / flips.* came down)
python scripts/coverage_cpu_pod.py --dry-run                      # inputs and the exact command, measures nothing
python scripts/coverage_cpu_pod.py                                # -> /workspace/runs/g2/coverage/ours-s0.{csv,txt}

# the policy sets too (slow on a CPU Pod; read the control first)
export MUJOCO_GL=osmesa
python scripts/coverage_cpu_pod.py --with-policy --pool-from 25000 --eval-episodes 30 --name ours-s0-policy
```

`--pool-from 25000` is not optional padding here. `check_coverage` pools a checkpoint's policy episodes only
when `step >= --pool-from`, whose default is 125000, and below that it prints "(no checkpoint at or after this
step)" and still exits 0. Each checkpoint holds only a few flipped episodes, so the pooled rate is the one
readable number for the flipped half — a run that pools nothing renders every episode and still cannot answer.
g2's steps are 25k–100k, all below the default, so the launcher's preflight **refuses** `--with-policy` when no
checkpoint reaches the effective threshold, naming the steps it found and what to pass.

**The general caveat, and why g2 escapes it.** On an ordinary run, pooling across checkpoints mixes policies
from different points in training: the checkpoints hold different actors, so the pooled rate belongs to no
single policy. Avoiding that is what the 125000 default is for, and there a low `--pool-from` is a genuine
compromise. **g2 is exempt, because its actor never moved.** Under R15 actor early stopping, all four rows of
`runs/g2/ours-s0/metrics.jsonl` record `agent_actor_frozen_at = 15000.0`, with
`agent_actor_held_bc_mse = 0.0431557260453701` bit-identical across all four — and that held-out BC error
depends only on the actor's parameters, so identical to the last bit means the same actor. (`agent_actor_loss`
does drift slightly across the rows; it is scored against a critic that is still training, so it is not
evidence against the freeze.) Only critic-side columns move between g2's checkpoints. Pooling them therefore
pools **four evaluation seeds of one frozen policy** — the eval seed is `seed * 1000 + step // ckpt_every`, so
each checkpoint rolls out fresh episodes of that same actor — which is what a readable flipped half wants, not
a compromise.

**Why 25000 and not a higher step.** g2's flipped-episode counts are 2, 2, 3, 3 per checkpoint of 30 evaluated.
`--pool-from 25000` pools 10 flipped episodes, exactly `check_coverage`'s `MIN_EPISODES_CI` — the minimum for a
bootstrap CI instead of a bare point rate — while `--pool-from 75000` pools only 3 + 3 = 6 and leaves the
flipped half reported as "not tested". 25000 is the only setting that reaches the threshold at all.

Its defaults are the g2 layout (`--run-dir /workspace/runs/g2/ours-s0`, `--data-root /data/vd4rl`,
`--cache-root /cache`, `--out-dir /workspace/runs/g2/coverage`); every path is a flag, so other runs just pass
theirs. Importing it sets `JAX_PLATFORMS=cpu` unless already set, and never sets `MUJOCO_GL`.

Task, dataset, seed and arm are read from the run's `metrics.jsonl` (pass `--task` etc. only for a run directory
without one; given flags must agree with the rows). Add the run's `--override` items if `run_arm` got any. The
`base` arm has no Bellman head, so it has nothing to measure. Per checkpoint and
horizon k it prints the fraction of windows with realised k-step Bellman error at or below `calib.upper`, with a
90% bootstrap CI over whole episodes, for:

- `heldout`: dataset episodes at the logged actions, a near-in-sample control, **expected** close to
  1 - alpha = 0.90. If this is already low, the bound is stale (the critic moved since the refit), whatever the
  policy does.
- `policy`: the checkpoint's own evaluation episodes, same eval seed as the run, so the first `eval_episodes`
  are the ones it scored. Policy coverage well below heldout is the exchangeability failure the bound is exposed to.
- `policy_flipped` / `policy_unflipped` (uses `bcwm.eval.flips`; on an older checkout that predates it, the
  script warns and skips the split): `policy` split by `bcwm.eval.flips.flip_labels`; the `policy` line
  names the detector's source (`torso`, or the `reward` proxy). A `(0 eps)` line means no episode in that half.
  The label is per episode, but windows are drawn over the whole episode, so a late flip contributes mostly
  upright windows. The split inherits the detector's rule as is: e.g. a pose it does not count as flipped (the
  stuck rear-vertical pose has torso zz ~ +0.07, see impl-a's findings) lands in `unflipped`.
- `<set>_pooled`: each policy set pooled over checkpoints with step >= `--pool-from` (default 125000),
  bootstrapped over episodes. At 10-20% flip rates `--eval-episodes 30` gives only 3-6 flipped episodes per
  checkpoint, so `policy_flipped_pooled` is the flipped number to read.

Runs launched from this commit on also log a cheap version on every checkpoint row (`diagnostic.COVERAGE_KEYS`:
mean and worst-horizon coverage on the oracle and deploy populations, 512 windows each, no episode CI; deploy is
the calibrator's own held-out population, an in-sample control, so read oracle), shown in
an exploratory coverage table in `results/pilot.md` and `diagnostic.md`. They add no config field or artifact
version, so `config_stamp` and the cache keys are unchanged; they are outside `KEYS`, the verdict and every
correlation table. Old runs show `n/a`. This script remains the tool with episode CIs and the flipped split.

Sets with fewer than 10 episodes print the point rate with `CI n/a (n<10)` (empty `ci_lo` / `ci_hi` / `under`
in the CSV) and are never called under target; SUMMARY lists them as `not tested`.

A `!` after a horizon (CSV `under = 1`) means its CI upper end is below the target; the final `SUMMARY` block
lists, per set, the checkpoints with any such horizon. `--no-policy` skips the environment; `--steps 125000
250000` restricts the checkpoints. Exit 0 = done (whatever the coverage: this is a diagnostic, not a gate);
2 = world model or checkpoint missing, or the run's `config_stamp` does not match this config.

Cost (measured on an M2 laptop CPU at `Config.default()` sizes: ~0.45 s per episode for 64 windows, ~2.4 s per
cheetah evaluation episode, 1.6 GB peak RSS plus the loaded dataset): with 30 eval episodes and ~10-20 held-out
episodes (`heldout_frac` 0.1 of the 100-200 downloaded), ~95 s per checkpoint, ~16 min per run of 10 checkpoints, ~1.6 h for the 6 pilot runs. A 2-vCPU CPU Pod
is slower than the laptop (estimate 2-3x, not measured), so ~3-5 h at ~$0.06/h: well under $0.50. A GPU buys
little, since evaluation is a per-step loop bound by MuJoCo rendering. Pick a CPU Pod with >= 8 GB RAM (the
whole dataset is loaded).

## Flip-separated diagnostic (post-hoc re-test)

**No real-data result exists yet.** The pilot preview's ρ-difference failed (-0.15 [-0.43, 0.14]; -0.34 [-0.63,
-0.04] without the 25k rows), the checkpoints and metrics behind it were lost with `/tmp`, and the code here is
tested only on synthetic rows and a tiny fake run. `scripts/diag_flips.py` re-tests the diagnostic with flipped
episodes separated (`bcwm.eval.flips`, `bcwm.pipeline.flip_report`): the pre-registered statistic unchanged, plus
the post-hoc views (unflipped episodes on both sides, flip_rate as a partial-correlation covariate, flip strata),
each with the row-bootstrap CI `decide_pilot` uses and the run-clustered CI.

**No pilot checkpoint can be replayed.** Checked on the volume `hxahiqo0cn` on 2026-11-13: it holds only the stale
pre-R13 `runs/pilot/ours/s0` (stamp `5c647b8297-cc7e6b1353-v9e4bd1`), whose agent params are meaningless under the
current `act`. The cached s0 teacher and world model match the R14 keys, so a new run reuses Phases 0-1.

> 2026-12-20: the volume checked above was deleted; the 2026-11-13 check is a dated record. A new run reuses cached
> Phases 0-1 only if they exist in the cache it is given, and after the deletion they must be rebuilt first
> ("Regeneration prerequisite").

**Inline, in a new run.** `run_arm` labels flips during each checkpoint's evaluation, logs the flip columns and
`oracle_*_err_unflipped` per row, and after every checkpoint rewrites `flips.json` (every view: `n`, `dropped`,
`filtered`, `runs`, `row` and `clustered` as (diff, lo, hi), and the reasons `why` and `clustered_why`)
and `flips.md` next to `metrics.jsonl`. No replay step. Use a fresh out-root: the stale `runs/pilot/ours/s0`
would make `launch` exit 2.

```bash
bcwm python scripts/pilot.py launch --data-root /data/vd4rl --cache-root /cache \
    --out-root /workspace/runs/pilot-r14 --ledger /workspace/runs/ledger.csv --arms ours --seeds 0
cat /workspace/runs/pilot-r14/ours/s0/flips.md                       # the answer, all rows
# the "excluding 25k" variant, CPU only, from the run's rows:
bcwm python scripts/diag_flips.py --out-root /workspace/runs/pilot-r14 --from-rows --arms ours --seeds 0 \
    --exclude-steps 25000 --report /workspace/runs/flips-no25k.md --summary-json /workspace/runs/flips-no25k.json
```

Cost: one `ours/s0` run, ~4.2 GPU-h (~$2.4 at ~$0.57/h; ~$3.7 at the $0.89/h billed for the Secure Cloud Pod
on 2026-11-07). The inline additions are one extra 2048-window observe pass and a few seconds of CPU bootstrap per
checkpoint, 10 checkpoints: well under 0.05 GPU-h (estimate, not measured).

What one run can show: 10 rows (9 without 25k) from a single run. The run-clustered CI needs at least 2 runs, so
it reads n/a; only the row bootstrap (the one `decide_pilot` uses) is defined, over correlated checkpoints, so
its CI is optimistic. A stratum with fewer than 3 rows reads "insufficient data". Treat the result as a
direction for the full pilot, not as a test.

`scripts/diag_flips.py` without `--from-rows` replays saved checkpoints of runs from current code (needs their
`ckpt_*.pkl` and the cached world model); not applicable to anything on the volume today.

### Re-scoring a finished run's rows: `scripts/rescore_flips.py`

Local, CPU-only, seconds. It reads `metrics.jsonl` and re-scores the flip-separated views on the one shared
`bcwm.eval.flips` rule, then compares every view against the `flips.json` the run itself wrote.

```bash
python scripts/rescore_flips.py                                   # default: runs/g2/ours-s0/metrics.jsonl
python scripts/rescore_flips.py --rows runs/g2/ours-s0/metrics.jsonl --report /tmp/g2-rescore.md
```

Two things it deliberately will not do. It cannot recompute the flip *labels*: a row carries the flip columns,
not the per-entry `torso_zz` series, so the rule is **enforced** — a row whose `flip_rule` is not this code's
`FLIP_RULE` is refused (exit 2) rather than pooled, which is the cross-rule mix `bcwm/eval/flips.py` warns about
(the flip investigation's findings and `sim_absorbing.py` use median zz > 0.5 over the last 50). Re-scoring such rows
needs the episodes back, i.e. `diag_flips.py` without `--from-rows`. And it does not overwrite anything:
`flips.md` / `flips.json` are the system of record, so a view that fails to reproduce is exit 3, a finding to
report. The comparison covers **every** per-view field `flip_report` writes — `n`, `dropped`, `filtered`,
`runs`, `row`, `clustered`, `why`, `clustered_why` — numbers within `--tol`, reason strings exactly.

Verified on g2 (2026-11-26): **five substantive views reproduce `runs/g2/ours-s0/flips.json` exactly, plus one
empty stratum** (`strat_none`, which has no rows because no g2 checkpoint has flip_rate 0; it "agrees" only in
having no numbers, so the script labels it vacuous and leaves it out of the count). The totals line reads
"flipped episodes: 10 of 120", matching flips.md.

**What that agreement does not establish.** It is not validation of g2's flip labels. The views are recomputed
from the same stored flip columns by the same seeded code, so the check catches a changed rule, a changed view
definition or a corrupted row — but not an error made when the episodes were first labelled. Validating that
needs the episodes back (`diag_flips.py` without `--from-rows`), and for g2 they are not on this machine.

Note for any run from a worktree: `python scripts/...` puts `scripts/` on `sys.path` rather than the repo root,
so `bcwm` resolves to the editable install (the main checkout) and an unmerged module looks like
`ModuleNotFoundError`. Set `PYTHONPATH=<worktree>` when running these scripts outside the main checkout.

### Preflight before committing to a run A / G1 re-score: list the volume first

> 2026-12-20: volume `hxahiqo0cn` was deleted, so this preflight cannot be run as written and the traces it lists no
> longer exist (see the notice at the top). The 2026-11-27 listing below is a dated record.

**RUN 2026-11-27, and the traces SURVIVE** — verified figures below, replacing what were predictions. The
commands stay here because they are the right preflight before any future re-score. **No agent launches a Pod
without the author's authorization.** This listing was run by the lead agent: it created and deleted CPU Pod
`nprfn4o41e2447` to read volume `hxahiqo0cn`, under the author's explicit in-session authorization for that one
read-only action. Every command is read-only.

**Caveat for anyone who runs these: the volume mounts READ-WRITE by default** (the platform log says so
explicitly). Nothing here writes, and the 2026-11-27 listing wrote nothing, but a re-score run on the same Pod
is one careless `--save-dir` or output flag away from writing into `/workspace/runs`. Point re-score outputs
somewhere else deliberately.

**Why listing comes first.** Run A's and G1's per-episode `torso_zz` traces are the only way to re-score their
flip rates onto the current `bcwm.eval.flips` rule — the rows alone cannot do it (`rescore_flips.py` enforces
the rule and refuses them, exit 2), so the re-score needs the `.npz` traces, not a GPU rerun. `bc_frozen_latents.py`
records that both runs passed `--save-dir` and wrote those traces to the volume. But **"written once" is not
"there now"**: the last time anyone looked at this volume was **2026-11-13**, and what that check recorded is
the paragraph above ("As of 2026-11-13 the volume holds no R14 pilot checkpoints"). That check **predates every
run whose traces are now wanted** — run A, G1 and g2 all ran on **Nov 15**, two days later — so it says
**nothing** about whether their traces survive. Listing the volume cost minutes of a $0.06/h CPU Pod; planning a
re-score around traces that had been cleaned up would have cost the whole plan. The listing is what converted
"the script passed `--save-dir`" into "the files are on the volume today".

**What to look for.** Per `scripts/bc_frozen_latents.py`, each cell writes `zz_sigma{sigma:g}_{step:07d}.npz`
(arrays: `score`, plus `ep0000`...`ep0029`, one float32 torso-zz trace per eval episode) alongside
`bc_sigma{sigma:g}_{step:07d}.pkl` (actor params). **Verified present 2026-11-27** (CPU Pod `nprfn4o41e2447`,
$0.06/h, EU-RO-1, volume `hxahiqo0cn` at `/workspace`; `ls`/`find`/`du` only, Pod then deleted and confirmed
gone). Sweeps are the recorded commands in `findings/2026-11-12-cheetah-flips.md` §6/§7:

| run | volume path (**verified**) | sweep | `zz_*.npz` | each | `du -sh` | trace mtimes |
|---|---|---|---|---|---|---|
| A | `/workspace/runs/bc_noise/s0` | σ ∈ {0, 0.1, 0.3} × steps {10k, 25k, 50k, 100k} | **12** | 67,824 B | 88M | Nov 15 01:20–01:31 |
| G1 | `/workspace/runs/bc_g1/s0` | σ = 0 × steps {1k, 2.5k, 5k, 10k, 20k} | **5** | 67,824 B | 40M | Nov 15 22:46–22:50 |

17 traces in total. Run A also carries its 12 `bc_sigma*.pkl` actor checkpoints at 7,393,504 B each.

**G1's traces are at `bc_g1/s0/`, NOT `bc_g1/`.** This is a correction: `bc_frozen_latents.py`'s docstring,
`findings/2026-11-12-cheetah-flips.md` §7 and an earlier revision of this subsection all gave the **parent**,
`/workspace/runs/bc_g1`; all are now fixed. The listing from a CPU Pod on 2026-11-27 settles it — `bc_g1/` holds a
directory `s0/` with the five `zz_sigma0_*.npz` files (mtimes Nov 15 22:46–22:50) in it, beside the copied-down
`s0.csv`, `s0.curve.csv`, `s0.log` and `s0.scales.json`. **A re-score pointed at the parent finds no `.npz` at all**
and would look exactly like "the traces are gone".

A partial result would still have been a result, and this stays true for future checks: if run A's σ = 0 cells
survive and the σ = 0.1 / 0.3 cells do not, the within-σ = 0 step trend is re-scorable and the noise sweep is
not.

```bash
# On a CPU Pod with the volume attached (see "CPU Pod setup" above: volume hxahiqo0cn at /workspace,
# verified 2026-11-13 with a cpu3c Pod in EU-RO-1, read-write; `--wait` timed out on create, so read the
# mapped SSH ip:port with `pod get` rather than relying on `--wait`). Read-only, measures nothing.
ls -la /workspace/runs/                                      # is anything still there at all?
ls -la /workspace/runs/bc_noise/s0/ /workspace/runs/bc_g1/s0/   # the two that matter (note G1's /s0)
ls -1 /workspace/runs/bc_noise/s0/zz_sigma*.npz 2>/dev/null | wc -l    # 2026-11-27: 12
ls -1 /workspace/runs/bc_g1/s0/zz_sigma*.npz    2>/dev/null | wc -l    # 2026-11-27: 5
du -sh /workspace/runs/bc_noise/s0 /workspace/runs/bc_g1/s0  # 2026-11-27: 88M / 40M
find /workspace/runs -name 'zz_sigma*.npz' -printf '%TF %TT %10s  %p\n' | sort   # mtimes: Nov 15, not Nov 13
```

The `find` line is the one that settled it, and it is the instrument to reuse: a trace written on **Nov 15** is
run A's or G1's, whereas anything dated on or before Nov 13 is the stale pre-R13 material described above.
Counts and mtimes together distinguish "the traces are there" from "something is there". On 2026-11-27 every
trace came back Nov 15, and G1's 22:46–22:50 window sits inside the Pod lifetime §7 records (created 22:42:27Z,
deleted 22:51:29Z) — independent corroboration that these are G1's own traces.

Also on the volume, outside this preflight's scope: `/workspace/runs/g2` and `/workspace/runs/g3` (Nov 16
03:56), `bcwm.bundle`, `gpu-run-2.bundle`, and `runA.sh` / `runA2.sh` / `runG1.sh` / `runG2.sh` / `runG3.sh`.

**The consequence, which is the point of having looked.** `flip_rate`, `on_back_rate` and the
unflipped / flipped score means for both old runs are recomputable from these `.npz` files, so run A and G1 can
be brought onto the current `bcwm.eval.flips` rule **with no GPU rerun** — which is the only thing that makes
old and new `flip_rate` comparable at all. Until that re-score happens, do not plot them on one axis.

**Then, and only then, the coverage preflight.** `--dry-run` preflights every input — run dir, `metrics.jsonl`,
the `ckpt_*.pkl`, the dataset directory and the world-model cache key derived from the run's own rows — and
exits 2 naming what is missing before a single episode is loaded, so a wrong `--cache-root` costs seconds rather
than Pod-hours:

```bash
python scripts/coverage_cpu_pod.py --dry-run --cache-root <ROOT>   # measures nothing; prints the exact command
```

**The `--pool-from` constraint (full reasoning in "Why 25000 and not a higher step" above).** For
`--with-policy` on g2 the author **must** pass `--pool-from 25000`. It pools exactly **10** flipped episodes —
precisely `check_coverage.MIN_EPISODES_CI`, the minimum for a bootstrap CI rather than a bare point rate —
whereas `--pool-from 75000` pools only 6 and leaves the flipped half reported as "not tested". Pooling across
checkpoints is sound here **only because g2's actor never moved** (`agent_actor_frozen_at` = 15000.0 in every
row, corroborated by `agent_actor_held_bc_mse` = 0.0431557260453701 bit-identical across all four), so the sets
are four evaluation seeds of one frozen policy. **On a still-training actor the same flag would pool different
actors and the pooled rate would belong to no single policy** — that is what the 125000 default protects, and
there a low `--pool-from` is a real compromise, not a free one.

> 2026-12-20: this reasoning is the lost g2 run's: its frozen actor and its 10 flipped episodes. For a regenerated
> run, check its own `agent_actor_frozen_at` and flipped-episode counts first, because pooling a still-training actor
> mixes policies.

**The untested path, stated plainly.** **Rendering on a CPU Pod has not been exercised anywhere in this
project** — the 2026-11-13 check verified only that the volume attaches. `--with-policy` on a CPU Pod needs
`MUJOCO_GL=osmesa` exported first (the launcher never sets it) and will be slow; the 2-3x CPU slowdown quoted
above is an estimate, not a measurement. **A GPU Pod with EGL is the exercised path.** The volume listing above
needs no renderer at all, which is the other reason it goes first.

### Re-scoring run A / G1 traces: `scripts/rescore_traces.py`

Brings run A's and G1's flip rates onto the current `bcwm.eval.flips` rule from the saved `.npz` traces. CPU only,
no GPU and no renderer. The author launches the Pod. Run the volume listing above first.

> 2026-12-20: the traces and the volume this section reads were lost with the deletion of `hxahiqo0cn`; see the notice
> at the top and "Regeneration prerequisite" above. Whether to re-create them is an open author decision (author run
> checklist, section 1).

**Prerequisites.**
- A checkout that contains the script: `main` at or after its merge, **not** the commit that produced the runs
  (unlike the coverage "CPU Pod setup" above). `bcwm.bundle` already on the volume predates the script, so cloning
  it as in Section 1 is not enough: bundle `main` again after the merge.
- The same Python environment `bc_frozen_latents.py` needs (jax, optax, bcwm installed); for a CPU Pod see
  "CPU Pod setup" above.

From the repo root (copied from `scripts/rescore_traces.py:4-5`):

```bash
python scripts/rescore_traces.py --traces /workspace/runs/bc_noise/s0 --out /root/rescore-A.csv --old-csv runs/bc_noise/s0.csv
python scripts/rescore_traces.py --traces /workspace/runs/bc_g1/s0 --out /root/rescore-G1.csv --old-csv runs/bc_g1/s0.csv
```

The old CSVs are the in-repo copies; only G1's is confirmed on the volume. G1's traces are in `bc_g1/s0/`, not
`bc_g1/`. The volume mounts **read-write**: the script writes only to `--out` and refuses an `--out` inside
`--traces`, but nothing stops one elsewhere under `/workspace/runs`, so keep the `/root` paths. Exit 0 = rows
written; 2 = a refused `--out`, no traces, or a bad trace file; 3 = `--old-csv` checkpoint mismatch. On 2 and 3
nothing is written.

`/root` is on the container disk, which is wiped when the Pod stops (Section 1). Get the two CSVs off the Pod before
that; this runbook gives no command for it, so it is the author's step.

**Cost.** The re-score's runtime is unmeasured. The "minutes of a $0.06/h CPU Pod" figure above is the cost of the
volume **listing**, not of this.

### Preflight for the mechanism check: list its inputs

Run this before the mechanism check (`docs/superpowers/specs/2026-12-07-mechanism-check-then-mixed-pilot-design.md`
§4.3). Its inputs are inferred to be on volume `hxahiqo0cn` from `run_arm`'s behaviour; none of them has been listed
there. The author runs this.

> 2026-12-20: the inputs this preflight lists were on the deleted volume `hxahiqo0cn`; they must be regenerated first
> ("Regeneration prerequisite"), and the volume paths below then apply to wherever the new storage is mounted.

```bash
# On a CPU Pod with the volume attached (see "CPU Pod setup" above: volume hxahiqo0cn at /workspace,
# verified 2026-11-13 with a cpu3c Pod in EU-RO-1, read-write; `--wait` timed out on create, so read the
# mapped SSH ip:port with `pod get` rather than relying on `--wait`). Read-only, measures nothing.
ls -la /workspace/runs/g2/ours-s0/            # expect ckpt_*.pkl and metrics.jsonl
ls -la /workspace/runs/g3/g3a-ours-es0/       # expect ckpt_*.pkl and metrics.jsonl
ls -la /workspace/cache/world_model/ /workspace/cache/support/ /workspace/cache/ensemble/
```

Each run's `metrics.jsonl` has rows at steps 25000, 50000, 75000 and 100000, so expect a checkpoint for each. A
file being listed does not show that its cache key matches the run. If g3a's checkpoints are missing, the fallback
is already fixed in the rulings ledger (R16): B uses g2's policy alone.

> 2026-12-20: with steps 1 to 3 of "Regeneration prerequisite" done and step 4 not, this preflight shows g3a's
> checkpoints missing. R16's fallback was written for g3a's original checkpoints found missing by a listing of the old
> volume, not for a g3a run deliberately not regenerated; so that does not trigger it, and reading Phase B on g2's policy
> alone would need a new ruling (R18; amendment (a), proposed, not adopted).

### Running the mechanism check: `scripts/mechanism_check.py`

Phase B: at matched rollout length, does the calibrated Bellman stop signal keep imagined steps with lower realised
Bellman-target error than ensemble disagreement? Read against ruling R16
(`docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md`). Nothing is trained. The author launches the Pod.

> 2026-12-20: "Nothing is trained" holds for the script, not for getting its inputs back: the checkpoints and cache
> entries it reads were lost with the deleted volume `hxahiqo0cn` and must be regenerated ("Regeneration
> prerequisite"), which does cost GPU time.

**Before launching.**
- Run the preflight above ("Preflight for the mechanism check").
- Bundle `main` again after the script's merge and clone that bundle on the Pod: `bcwm.bundle` already on the volume
  predates the script. Do **not** check out the commit that produced the runs.
- A **GPU** Pod with the volume attached and EGL rendering, set up as in Section 1 ("On Runpod"), including the
  `/data` and `/cache` symlinks and `MUJOCO_GL=egl`.

From the repo root, in this order (copied from `scripts/mechanism_check.py:15-19`). Each `--dry-run` measures nothing
and checks every input (`:63-68`), including a `*.npz` in the dataset directory and a readable pickle per checkpoint;
it reports usable checkpoints, warns on stderr below 2 and still exits 0. Do not start a run whose dry run did not exit 0.
```bash
python scripts/mechanism_check.py --data-root /data/vd4rl --cache-root /cache --run-dir /workspace/runs/g2/ours-s0 --override actor_es_patience=4 --override agent_steps=100000 --override eval_episodes=30 --dry-run
python scripts/mechanism_check.py --data-root /data/vd4rl --cache-root /cache --run-dir /workspace/runs/g2/ours-s0 --override actor_es_patience=4 --override agent_steps=100000 --override eval_episodes=30 --csv /workspace/mech/g2.csv --summary-json /workspace/mech/g2.json
python scripts/mechanism_check.py --data-root /data/vd4rl --cache-root /cache --run-dir /workspace/runs/g3/g3a-ours-es0 --override actor_es_patience=0 --override agent_steps=100000 --override eval_episodes=30 --dry-run
python scripts/mechanism_check.py --data-root /data/vd4rl --cache-root /cache --run-dir /workspace/runs/g3/g3a-ours-es0 --override actor_es_patience=0 --override agent_steps=100000 --override eval_episodes=30 --csv /workspace/mech/g3a.csv --summary-json /workspace/mech/g3a.json
python scripts/mechanism_check.py --combine /workspace/mech/g2.json /workspace/mech/g3a.json
```

Only if the preflight shows g3a's checkpoints missing, R16's fallback replaces the g3a lines and the two-run
combine. It must be asked for explicitly (copied from `scripts/mechanism_check.py:23`):

```bash
python scripts/mechanism_check.py --combine /workspace/mech/g2.json --fallback
```

> 2026-12-20: if steps 1 to 3 of "Regeneration prerequisite" are done and step 4 is not, the preflight shows g3a's
> checkpoints missing. R16's fallback was written for g3a's original checkpoints found missing by a listing of the old
> volume, not for a g3a run deliberately not regenerated; so that does not trigger it, and reading Phase B on g2's policy
> alone would need a new ruling (R18; amendment (a), proposed, not adopted).

Exit 0 = done, whatever the verdict; 2 = missing artifacts, checkpoints or `mean_len`, a stamp or identity error,
or a refused `--combine`. `--combine` prints `VERDICT: pass|mixed|fail`. Per R16: pass goes on to Phase A, fail
stops, mixed is the author's decision, and Phase A is never started automatically.

**Outputs** go to `/workspace/mech/` on the volume, so they survive the Pod stopping. Still copy the CSV and JSON
files down; this runbook gives no command for that.

**Cost.** The RTX 4090 rate recorded in the Results table under "5. Record the hardware, the price and the spend":
$0.89/h as billed on that session (Secure Cloud catalog price). The runtime is **unmeasured**.

## Running the pilot

**Not yet executed.** The code (`bcwm/pipeline/pilot.py`, `scripts/pilot.py`) is tested on the laptop with mocked
runs and fake metrics only. This section is Steps 6-7 of Task 15 and is the project's kill point: the verdict
decides which sweeps (Step 8) are launched. It costs real money. Do it only after Steps 1-5 above are done (image built,
tests pass, camera check PASS, benchmark PASS, ledger holds the benchmark row).

The pilot is `cheetah_run / medium`, arms `ours`, `ensemble`, `base`, seeds 0-2: **9 runs, but only 6
world-model trainings** (`ensemble` reuses the cached Phases 0-1 of `ours`, which is why `ours` runs first). Each
run writes `runs/pilot/<arm>/s<seed>/metrics.jsonl`. The `bcwm` helper is the one defined in Step 1; the image
copies the source at build time, so **rebuild it first** if you pulled the Task 15 commit after building:

```bash
git pull && docker build -f docker/Dockerfile -t bcwm:cloud .
```

### 6. Launch (GPU box): one run first, inspect it, then fan out

**The pilot runs on Plan 2 code, and everything cached earlier is rebuilt.** Plan 2 changed what the pilot
measures:

- The teacher sees 3 stacked frames (`frame_stack=3`, in the `teacher` hash group). The teacher key changed, so the
  teacher and every artifact built on it (world models, support indexes, ensembles, agents) miss the cache and are
  rebuilt; anything under `/cache` from an earlier run is simply never hit.
- The `fixed` arm is length-matched, and matched arms re-match their threshold every `rematch_every=10_000` steps.
- Phase 3 latents stay on the GPU when they fit (rows log `agent_device_latents`).
- Rows log `oracle_td_residual` and `deploy_td_residual`, and there is a new `no_rank` arm (ablation only; the
  pilot's arms are unchanged).

**Stale pilot runs.** Every metrics row now carries a `config_stamp` (the `agent` and `eval` config hashes plus the
`ARTIFACT_VERSION` digest), and a *complete* run (last row at `agent_steps`) is only reused when its stamp equals the
current one. A complete run with another stamp, or with none (runs written before Plan 2), is **stale**:
`scripts/pilot.py launch` and `scripts/sweep.py launch` list the stale runs, launch **nothing** and exit **2**;
`sweep.py plan` shows them as `stale`. Nothing is overwritten or deleted. If `runs/pilot` holds runs from before
Plan 2, move it aside (your call; nothing here removes it for you) and rerun the pilot on Plan 2 code before
launching any sweep. The reports do not drop stale runs, they warn (Step 8c).

Do not launch all nine runs blind. Launch `ours` seed 0 alone, check that its gate opens and that its
support check responds to the action, and only then launch the rest.

**6a. Launch `ours` seed 0 only.**

```bash
set -o pipefail
bcwm python scripts/pilot.py launch --data-root /data/vd4rl --cache-root /cache \
    --out-root runs/pilot --ledger runs/ledger.csv --arms ours --seeds 0 2>&1 | tee -a runs/pilot-launch.log
echo "exit code: $?"
```

(Paths are inside the container: `runs/` is the mounted directory, so the metrics, the ledger and the log all
land in `./runs` on the host.)

**6b. Inspect its metrics.** Every checkpoint row of `runs/pilot/ours/s0/metrics.jsonl` carries the
imagined-rollout statistics and every scalar of the agent's training metrics as `agent_*`:

```bash
# on the host (install jq if missing); one line per checkpoint
jq -c '{step, score, gap, mean_len, zero_len_frac, threshold, agent_err_threshold, v_scale,
        deploy_pred_err, agent_critic_loss, nonfinite, warnings}' runs/pilot/ours/s0/metrics.jsonl
```

- `mean_len` / `zero_len_frac` (after the warm-up checkpoint, i.e. once `threshold` is not null): the gate is
  **shut** if `zero_len_frac` stays above 0.9 (the report's `GATE_SHUT`), i.e. almost every imagined rollout
  is cut at step 1 and the arm is effectively real-data only.
- `agent_err_threshold` is the Bellman-error threshold (`err_threshold_rel` x `v_scale`); compare it with
  `deploy_pred_err`, the mean calibrated upper bound along imagined rollouts. If `deploy_pred_err` is far
  above `agent_err_threshold`, the threshold is what shuts the gate. If it is not, the support check is the
  cause: look at 6c before touching any threshold.
- `nonfinite` should be empty apart from fields that are legitimately null; the agent losses must be finite
  (training raises `FloatingPointError` otherwise).
- The Phase 0 / 1 training logs sit next to the cached artifacts:
  `ls /cache/*/*.log.jsonl`; each line is `{phase, step, <losses>}` every 1000 steps. A run that diverged
  stopped with `FloatingPointError` and its last log line shows which value went non-finite.
- Each checkpoint also wrote `runs/pilot/ours/s0/ckpt_<step>.pkl` (agent params, Bellman head, calibrator,
  threshold), so a later analysis does not need to rerun the agent.

**6c. Check that the support index responds to the action** (needs the Phase 0-2 artifacts 6a cached):

```bash
bcwm python scripts/check_support.py --task cheetah_run --dataset medium --seed 0 \
    --data-root /data/vd4rl --cache-root /cache
```

It prints the in-support rate of the logged actions, Gaussian perturbations (sigma = 0.3) and uniform-random
actions on held-out latents. **Expected:** the last line starts with `PASS` (uniform-random more than 10
points below logged). On `FAIL` the support check is not gating actions; stop and report the three rates
rather than fanning out (`support_action_weight` in `Config.default()` is the knob, and changing it changes
the support hash).

**6d. Fan out.** Run the same command as 6a without `--arms` / `--seeds`. `ours/s0` is already complete and
is skipped; the other eight run in the order ours, ensemble, base.

```bash
bcwm python scripts/pilot.py launch --data-root /data/vd4rl --cache-root /cache \
    --out-root runs/pilot --ledger runs/ledger.csv 2>&1 | tee -a runs/pilot-launch.log
echo "exit code: $?"
```

**If the gate was shut in 6b** (and 6b points at the threshold, not the support): retune
`err_threshold_rel` **once, globally**, in `Config.default()` (`bcwm/config.py`; e.g. 0.1 to 0.3), record
it in the "Config changes" table above, then redo 6a-6b before fanning out. Only the `calibration` hash
changes (and with it the `agent` hash), so the cached teacher, world models and support indexes are reused;
the dynamics ensembles (one per seed) are retrained, because their cache key folds in the whole
`calibration` hash (for `head_hidden`). **Move the old run aside first**, otherwise the launcher sees a finished `ours/s0` and
skips it: `mkdir -p runs/pilot-pre-retune && mv runs/pilot/ours/s0 runs/pilot-pre-retune/ours-s0`. Retune
at most once; if the gate is still shut, stop and report.

Notes for every launch:

- Before **each** run it calls `check_can_launch` with the per-run cap (`max_gpu_hours_per_run` = 8 h at
  `gpu_usd_per_hour`), which is conservative: most runs cost less. If the ledger plus that estimate would pass
  `budget - reserve` ($350) it stops, prints `skipped runs (N): ...`, and exits **1**. It never touches the $150
  reserve unless you pass `--allow-reserve`; do not, for the pilot.
- **Resume.** A run whose `metrics.jsonl` already ends with its final checkpoint (`step == agent_steps`) and
  carries the current `config_stamp` is skipped. If any complete run in the plan has another stamp (or none) the
  launch refuses before starting anything: it prints those runs, exits **2**, and leaves every file as it was.
  After a crash or a spot-instance loss just rerun the same command. An interrupted run restarts its
  Phase 3 from scratch (`run_arm` truncates its metrics file), but the cached Phase 0-2 artifacts under `/cache`
  are reused. The cost of the lost attempt is already in the ledger.
- Pass the same `--out-root` and `--cache-root` on a resume. Do not change `Config.default()` between
  launch and resume (the single `err_threshold_rel` retune above is the one exception, done before fanning
  out and with the old run moved aside): the cache keys include the config hash, and mixed configs make the
  pilot meaningless.
- A cached artifact that fails to unpickle (e.g. a truncated copy) is logged as a warning, deleted and
  rebuilt. After a code change that alters what a phase builds, bump that group in `ARTIFACT_VERSION`
  (`bcwm/pipeline/run.py`); the group and everything built on it are rebuilt.
- The rented box keeps billing while it idles. When the command ends, stop the instance unless you are going on
  to the report right away (the report needs no GPU and can run on the laptop after copying `runs/pilot` and
  `runs/ledger.csv` over).

**Expected:** exit code 0, `ls runs/pilot/*/s*/metrics.jsonl | wc -l` prints 9, each file ends with a line whose
`step` equals `agent_steps` (250000), and
`python -c "from bcwm.pipeline.costlog import CostLedger; print(CostLedger('runs/ledger.csv').total_usd())"`
prints a number below $350.

### 7. Report and commit

```bash
bcwm python scripts/pilot.py report --data-root /data/vd4rl --cache-root /cache \
    --out-root runs/pilot --ledger runs/ledger.csv --results runs/pilot.md
mkdir -p results && cp runs/pilot.md results/pilot.md
cat results/pilot.md
```

The last lines printed by `report` are `Verdict: CONTINUE|MIXED|PIVOT` and `wrote runs/pilot.md`. It prints a one-line
`error: ...` and exits 1, naming the run, if any of the nine metrics files is missing, empty, torn, **incomplete**
(last `step` != `agent_steps`, i.e. a run still going or crashed) or has a null final score; no verdict is issued
from partial runs.
(Launched without `bcwm`, on the laptop: `.venv/bin/python scripts/pilot.py report ...` with the host paths and
no `--results` override writes `results/pilot.md` directly.)

Read `results/pilot.md` before believing the verdict:

- *Final scores*: ours, ensemble and base (mean ± sample std over 3 seeds) beside every published baseline and
  the best (53.0).
- *Imagined rollouts*: mean imagined length and `zero_len_frac` per arm. The **Watch** section at the end flags
  any arm with mean `zero_len_frac` > 0.9: the gate is shut and that arm is effectively real-data only, so its
  score says little about the idea.
- *Diagnostic*: Spearman rho of each metric against `gap` over the pooled checkpoint rows of all 9 runs, with
  90% bootstrap CIs and a count of rows dropped for nulls. The rows `oracle_bellman_err / v_scale` and
  `deploy_bellman_err / v_scale` divide the Bellman error by the checkpoint's `v_scale` (std of the real
  1-step targets under its value function): if the raw rho is high but the normalized one is not, the
  correlation is mostly the value scale growing over training. They are informational; the verdict uses
  the raw statistic. `insufficient data` means fewer than 3 usable rows. The
  rows are not independent (checkpoints of one run are correlated, and arms share seeds), so the CIs are
  optimistic; treat a borderline diag result with that in mind.
- *Verdict*: `returns_win` = mean(ours) − mean(ensemble) > sample std of the six final scores of the two arms;
  `diag_win` = rho(`oracle_bellman_err`, gap) − rho(`oracle_latent_err`, gap) > 0.2 with the CI's lower end > 0.
  If the decision statistic could not be computed the report says so and uses `diag_win = False`.

Commit the result:

```bash
git add results/pilot.md
git commit -m "docs(pilot): pilot report and verdict"
```

Then:

- **CONTINUE or MIXED:** run the sweeps (Step 8). For MIXED, the losing criterion goes first on the risk list.
- **PIVOT:** run the `pivot` sweep (Step 8). It adds one more setting (walker_walk / medium_expert) with the same
  three arms and 3 seeds, paid for from the $150 reserve (that needs `--allow-reserve`).

### 8. Sweeps (GPU box)

Only after the pilot verdict (Step 7), and only if `runs/pilot` holds Plan 2 runs (see the stale-runs note in
Step 6). `scripts/sweep.py` has three sweeps: `main` (6 settings x `ours`, `base` x 3 seeds, 36 runs), `ablation`
(cheetah_run / medium x `ours`, `ensemble`, `pixel`, `fixed`, `no_support`, `no_calib`, `no_rank` x 3 seeds, 21
runs) and `pivot` (walker_walk / medium_expert x `ours`, `ensemble`, `base` x 3 seeds, 9 runs). Defaults:
`--out-root runs/sweeps`, `--ledger runs/ledger.csv`, `--pilot-root runs/pilot`, `--results-dir results`.

**8a. Plan first.** `plan` only reads. It prints one row per run (`done` / `todo` / `stale`), the estimated dollars,
and the cumulative total against `budget_usd - reserve_usd`. A `stale` row is a complete run of another config or
code version (see the stale-runs note in Step 6); it is costed like a run to redo, and `launch` refuses until it is
moved aside.

```bash
bcwm python scripts/sweep.py plan --sweep main
```

Check the projected cost against the remaining budget before launching. Until three runs are in the ledger the
estimate is the per-run cap (8 h); after that it is 1.25 x the largest measured run, so re-plan after the first runs
land. If any row is marked OVER, `launch` will stop before finishing and exit 1 (the guard checks real spend plus one
estimate before each run).

How to read the plan:

- The estimate is never above the per-run cap (`max_gpu_hours_per_run`).
- `plan` always compares against `budget - reserve`. `plan --sweep pivot` may therefore show OVER although
  `launch --sweep pivot --allow-reserve` would pass.
- The estimate counts every run in the ledger, failed ones included, so it errs on the high side.
- `medium_expert` runs may exceed early estimates (larger N); the guard re-checks real spend before each run.

**8b. Launch, per the verdict.** `launch` checks the budget before every run, skips runs that already finished
(rerun the same command after an interruption), and reuses complete pilot runs in place: cheetah_run / medium x
`ours`, `ensemble`, `base` are neither repeated nor charged twice. It exits 1 if the budget guard stopped it, and
exits **2**, having launched nothing, if a complete run (in `runs/sweeps` or `runs/pilot`) carries another
`config_stamp` or none: move those directories aside (or rerun with the config that made them) and launch again.

- **CONTINUE:** `main`, then `ablation`.

```bash
bcwm python scripts/sweep.py launch --sweep main --data-root /data/vd4rl --cache-root /cache
```

```bash
bcwm python scripts/sweep.py launch --sweep ablation --data-root /data/vd4rl --cache-root /cache
```

- **PIVOT:** `pivot` only, from the reserve.

```bash
bcwm python scripts/sweep.py launch --sweep pivot --data-root /data/vd4rl --cache-root /cache --allow-reserve
```

Pass the same `--out-root`, `--ledger` and `--cache-root` on every launch and resume. `--tiny` is for smoke tests
only (it uses `Config.tiny()` and skips the episode-length check); `launch --tiny` refuses to run without explicit
`--out-root` and `--ledger`, so it cannot write into the real sweep paths. Do not use it on the GPU box.

**8c. Report.** `report` only reads the metrics files and writes `main.md`, `ablation.md`, `diagnostic.md` and
`diagnostic_rows.csv` into `results/`. A run counts only if its last row is at `agent_steps`; incomplete runs are shown
as incomplete and never used as results. If the loaded runs do not all share one `config_stamp` (or any has none),
each report opens with a `**Warning:** runs from N different configs/code versions are mixed: <stamp: count, ...>`
line. Nothing is dropped; check that line before you quote a number, and rerun or move aside the odd runs.

```bash
bcwm python scripts/sweep.py report
```

Run `report` **without `--sweep`** (all three sweeps), or with `--sweep` naming every sweep you launched. Passing a
single `--sweep` still rewrites `results/main.md` and the other files, but from only that sweep's runs, so the tables
that need other sweeps are incomplete. It needs no GPU and runs on the laptop after copying `runs/sweeps`,
`runs/pilot` and `runs/ledger.csv` over (use `.venv/bin/python scripts/sweep.py report` there).

**Override runs stay out of sweeps.** Runs started with `run_arm.py --override` must go in their own output
directory (`--out`), outside `runs/sweeps` and `runs/pilot`. The sweep launcher and reports only read
`--out-root` and `--pilot-root`, so an override run kept elsewhere is excluded; one placed under either root
would be mistaken for a default-config result.

Commit the reports:

```bash
git add results/main.md results/ablation.md results/diagnostic.md results/diagnostic_rows.csv
git commit -m "docs(results): sweep reports"
```
