# Author run checklist: the paid steps

impl-1, 2026-12-06, for task T4. Written against `main` @ `12af5e8` (a post-rewrite hash).

**Only the author launches these steps. No agent creates pods or touches Runpod.** This page doesn't add any
commands of its own. Each command is copied verbatim from an existing runbook, with the `file:line` it came from.
Where no runbook has an exact command or cost for a step, the page says so rather than writing one. Costs are the
runbooks' own figures, cited, not new estimates. Line numbers into `docs/cloud.md` are against the `docs/cloud.md` in
the same tree as this page, last re-pointed 2026-12-20; citations into other files are as first written. Commit hashes
are labelled pre- or post-rewrite;
`docs/commit-map.md` maps the two.

Order: 0 (the mechanism check, added 2026-12-07) runs first and gates Phase A. Of the rest, 1 (the re-score) is
cheapest and needs no renderer. 3 (coverage) was written to run on a run that existed (before the volume was deleted)
and is read before the run it informs. 2 (the powered run) is the expensive one. The numbering follows the task's
list. The suggested order to run them was 0 → 1 → 3 → 2; with the volume gone (deleted around 2026-12-06, recorded
2026-12-20), 0, 1 and 3 wait for the regeneration.

**Volume `hxahiqo0cn` was deleted (notice, 2026-12-20).** The author reports that the Runpod network volume
`hxahiqo0cn` was deleted around 2026-12-06; this repo cannot confirm that, so it is recorded on the author's word.
Lost with it: the g2, g3a and g3b checkpoints; the cached world model, teacher, support index and ensemble; the run A
/ G1 `zz_sigma*.npz` traces; the cheetah_run/medium data copy; the code bundle. What survives is the records under
`runs/` (`bc_g1`, `bc_noise`, `g2`, `g3`): CSVs, `metrics.jsonl`, flip reports, summaries and logs. Text below that
names the volume or reads its contents was written while the volume was assumed to exist; 2026-12-20 pointers mark
those places. On 2026-12-20 the author chose to regenerate in cheetah_run/medium; see `docs/cloud.md` "Regeneration
prerequisite" (`docs/cloud.md:315`) and ruling R18 (`2026-10-23-bcwm-plan2-rulings.md`, end of file). Proposed, not
adopted, ways to shrink or move that regeneration:
`docs/superpowers/specs/2026-12-20-phase-b-regeneration-amendments.md`.

**Correction to the suggested order above, 2026-12-20: steps 0, 1 and 3 cannot run until the regeneration is done.**
Step 2 is not blocked by lost checkpoints, but its Inputs and Out-root text assume the old volume (see there).

---

## 0. Mechanism check (Phase B): `scripts/mechanism_check.py`, on a GPU pod

**Status: blocked: the volume was deleted around 2026-12-06 (recorded 2026-12-20).** It runs before steps 1-3. The
script trains nothing, but the artifacts it reads have to be rebuilt first.

**Blocked (2026-12-20):** the g2 and g3a checkpoints, the cached world model, support index and ensemble, and the
cheetah_run/medium data copy (read at `scripts/mechanism_check.py:350`) were on the deleted volume `hxahiqo0cn`.
Neither the preflight nor the commands below can run until the regeneration section (`docs/cloud.md:315`) steps 1 to 4
are done (steps 1 and 2 are enough for coverage only). New runs are not the lost runs: read R16 on their own
checkpoints and `mean_len`, and keep them apart from the surviving `runs/g2` and `runs/g3` records.

**Prerequisites.**
- Bundle `main` again after the script's merge and use that on the Pod; the bundle already on the volume predates
  the script (`docs/cloud.md:92-93`). Not the commit that produced the runs.
- A GPU Pod with EGL rendering and the regenerated inputs (`scripts/mechanism_check.py:9-10`, `:72-73`).
- Run the read-only preflight first (`docs/cloud.md:808-815`; now only against storage that has been regenerated, not
  the old volume):

```bash
# On a CPU Pod with the volume attached (see "CPU Pod setup" above: volume hxahiqo0cn at /workspace,
# verified 2026-11-13 with a cpu3c Pod in EU-RO-1, read-write; `--wait` timed out on create, so read the
# mapped SSH ip:port with `pod get` rather than relying on `--wait`). Read-only, measures nothing.
ls -la /workspace/runs/g2/ours-s0/            # expect ckpt_*.pkl and metrics.jsonl
ls -la /workspace/runs/g3/g3a-ours-es0/       # expect ckpt_*.pkl and metrics.jsonl
ls -la /workspace/cache/world_model/ /workspace/cache/support/ /workspace/cache/ensemble/
```

**The commands**, from the repo root (`scripts/mechanism_check.py:15-19`; also `docs/cloud.md:847-851`). Each
`--dry-run` goes first and measures nothing (what it checks: `scripts/mechanism_check.py:63-68`,
`docs/cloud.md:843-845`):

```bash
python scripts/mechanism_check.py --data-root /data/vd4rl --cache-root /cache --run-dir /workspace/runs/g2/ours-s0 --override actor_es_patience=4 --override agent_steps=100000 --override eval_episodes=30 --dry-run
python scripts/mechanism_check.py --data-root /data/vd4rl --cache-root /cache --run-dir /workspace/runs/g2/ours-s0 --override actor_es_patience=4 --override agent_steps=100000 --override eval_episodes=30 --csv /workspace/mech/g2.csv --summary-json /workspace/mech/g2.json
python scripts/mechanism_check.py --data-root /data/vd4rl --cache-root /cache --run-dir /workspace/runs/g3/g3a-ours-es0 --override actor_es_patience=0 --override agent_steps=100000 --override eval_episodes=30 --dry-run
python scripts/mechanism_check.py --data-root /data/vd4rl --cache-root /cache --run-dir /workspace/runs/g3/g3a-ours-es0 --override actor_es_patience=0 --override agent_steps=100000 --override eval_episodes=30 --csv /workspace/mech/g3a.csv --summary-json /workspace/mech/g3a.json
python scripts/mechanism_check.py --combine /workspace/mech/g2.json /workspace/mech/g3a.json
```

**Only if the preflight shows g3a's checkpoints missing** (`scripts/mechanism_check.py:23`; `docs/cloud.md:858`):

```bash
python scripts/mechanism_check.py --combine /workspace/mech/g2.json --fallback
```

> 2026-12-20: with steps 1 to 3 of the regeneration done and step 4 not, the preflight shows g3a's checkpoints
> missing. R16's fallback was written for g3a's original checkpoints found missing by a listing of the old volume, not
> for a g3a run deliberately not regenerated; so that does not trigger it, and reading Phase B on g2's policy alone
> would need a new ruling (R18; amendment (a), proposed, not adopted).

**Outputs** land in `/workspace/mech/` on the volume, so they survive the Pod stopping. Still copy the CSV and JSON
files down; no runbook gives a command for that.

**Cost.** RTX 4090 at the runbook's rate, $0.89/h (`docs/cloud.md:278`). The runtime is **unmeasured**.

**What it is read against: ruling R16**, fixed before any data exists
(`2026-10-23-bcwm-plan2-rulings.md:125`; pass rule from `:151`, fallback from `:179`, Phase A win rule from `:185`). Pass goes on
to Phase A, fail stops, mixed is the author's decision, and Phase A is never started automatically. It is a
mechanism measurement, not a result about returns, and its windows are open-loop (`scripts/mechanism_check.py:70-72`).

---

## 1. Re-score run A and G1 on the shared flip rule, on a CPU pod

**Status: blocked: the volume was deleted around 2026-12-06 (recorded 2026-12-20). `scripts/rescore_traces.py` is the
script for this step; `scripts/rescore_flips.py` cannot do it.**

**Blocked (2026-12-20):** the 17 `zz_sigma*.npz` traces (12 run A, 5 G1) were on the deleted volume `hxahiqo0cn`, and
the listing below can no longer be repeated. They can only be re-created by re-running the GPU steps that wrote them,
which need the regenerated world model first (the regeneration section (`docs/cloud.md:315`)). The author decided
on 2026-12-20 not to (ruling R21); the evidence that was laid out follows.

**Decided 2026-12-20 (R21): the run A / G1 traces are not re-created; this step stays blocked.** The evidence was:
- What re-creating needs. `scripts/bc_frozen_latents.py` wrote the traces (`--save-dir`), and it loads the cached
  `ours` world model and never builds one (`scripts/bc_frozen_latents.py:15`, `:345-350`). So it needs the regenerated
  world model (step 2 in the regeneration section (`docs/cloud.md:315`)) plus the two re-run GPU steps. Run A's
  recorded command is at `findings/2026-11-12-cheetah-flips.md:71`; G1's is run A's with other flags (`:132`), not a
  full command line. Recorded costs, each with its own caveat: run A ~$0.40 with the world model already cached
  (`:81`); G1 ~$0.13, as reported and not checkable locally (`:132`). No runbook figure for the pair with the world
  model rebuilt.
- What does not need them. Phase B (`scripts/mechanism_check.py`), the coverage check and R16 read no traces (the B
  spec's inputs, §4.3, list none:
  `docs/superpowers/specs/2026-12-07-mechanism-check-then-mixed-pilot-design.md:110-114`).
- A fresh run needs no re-score. Today's `bc_frozen_latents.py` already scores flips on the shared `bcwm.eval.flips`
  rule (`scripts/bc_frozen_latents.py:28-32`; a docstring claim, not run here).
- A fresh run gives new traces, not the old ones. `rescore_traces.py --old-csv` refuses traces unless each
  checkpoint's mean score matches the old CSV to 1e-6 (`scripts/rescore_traces.py:149-151`), and whether a rerun
  reproduces the old scores is unknown. Without `--old-csv` the check is not made.
- If nothing is re-created, the old run A / G1 flip rates stay on §6's old rule, and the note below still holds: do
  not plot old and new `flip_rate` on one axis.

**Why the named script does not fit.** `rescore_flips.py` reads only `metrics.jsonl` rows, never `.npz` traces
(`scripts/rescore_flips.py:1-3` "from `metrics.jsonl` alone"; flags at `:174-187`, with no trace input). It does
not re-apply the rule. It *enforces* it: a row whose `flip_rule` is not `bcwm.eval.flips.FLIP_RULE` exits 2
(`scripts/rescore_flips.py:15-20`; `docs/cloud.md:635-639`). `docs/cloud.md:674-676` says it outright: "the rows
alone cannot do it (`rescore_flips.py` enforces the rule and refuses them, exit 2), so the re-score needs the
`.npz` traces". Run A and G1 were scored on §6's old rule, median zz < 0.5 over the last 50
(`docs/superpowers/findings/2026-11-12-cheetah-flips.md:136`), so their rows would be refused. They are also
`bc_frozen_latents.py` CSV outputs, not `run_arm` `metrics.jsonl`.

**What the runbooks do give** is the read-only preflight that confirms the inputs. It was run once already, on
2026-11-27 (`docs/cloud.md:710-718`). The volume is gone, so this block has nothing to list and is a dated record, not
a step to run:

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

**Inputs** (verified on the volume 2026-11-27, before it was deleted; `docs/cloud.md:691-696`,
`docs/superpowers/plans/2026-11-27-powered-run-spec.md:59-64`):

| run | path | traces | sweep |
|---|---|---|---|
| A | `/workspace/runs/bc_noise/s0` | 12 `zz_sigma*.npz` | σ ∈ {0, 0.1, 0.3} × steps {10k, 25k, 50k, 100k} |
| G1 | `/workspace/runs/bc_g1/s0` | 5 `zz_sigma0_*.npz` | σ = 0 × steps {1k, 2.5k, 5k, 10k, 20k} |

Each `.npz` holds `score` plus `ep0000`…`ep0029`, one float32 torso-zz trace per eval episode
(`docs/cloud.md:685-686`; written at `scripts/bc_frozen_latents.py:280`).

> **Path trap: G1 is `bc_g1/s0/`, not `bc_g1/`.** The parent holds `s0/` (the traces) beside `s0.csv`,
> `s0.curve.csv`, `s0.log` and `s0.scales.json`. A re-score pointed at the parent finds no `.npz` and looks
> exactly like "the traces are gone" (`docs/cloud.md:698-703`; `powered-run-spec.md:73-76`).

> **The volume mounts read-write.** Point any output away from `/workspace/runs` on purpose
> (`docs/cloud.md:669-672`).

**Prerequisites** (`scripts/rescore_traces.py:47-49`):
- Check out `main` at or after the script's merge, not the commit that produced the runs. The Pod setup clones the
  code from a bundle on the volume (`docs/cloud.md:92-93`), and the bundle already there predates this script, so
  bundle `main` again after the merge.
- Use the same Python environment `bc_frozen_latents.py` needs (jax, optax, bcwm installed). CPU Pod setup:
  `docs/cloud.md:442-445`.

**The command**, from the repo root, one line per run (`scripts/rescore_traces.py:4-5`; also
`docs/cloud.md:783-784`):

```bash
python scripts/rescore_traces.py --traces /workspace/runs/bc_noise/s0 --out /root/rescore-A.csv --old-csv runs/bc_noise/s0.csv
python scripts/rescore_traces.py --traces /workspace/runs/bc_g1/s0 --out /root/rescore-G1.csv --old-csv runs/bc_g1/s0.csv
```

The old CSVs are the in-repo copies; only G1's is confirmed on the volume (`scripts/rescore_traces.py:7`). Exit 0 =
rows written; 2 = a refused `--out`, no traces, or a bad trace file; 3 = `--old-csv` checkpoint mismatch; nothing is
written on 2 or 3 (`scripts/rescore_traces.py:51-52`).

**Getting the results off the Pod is the author's step.** Both CSVs are written to `/root`, on the container disk,
which is wiped when the Pod stops (`docs/cloud.md:88-89`). `docs/cloud.md` gives no command for copying files off a
Pod, so this page gives none.

**Cost.** For the listing: "minutes of a $0.06/h CPU Pod" (`docs/cloud.md:681`). That is the listing's cost, not the
re-score's. The re-score's own runtime is **unmeasured**.

**What it is read against.** It is not pre-registered. The flip views are post-hoc and exploratory
(`bcwm/pipeline/flip_report.py:7`; `docs/cloud.md:425-426` uses the same wording for coverage). Its purpose is
comparability: old and new `flip_rate` "are incomparable … in no guaranteed direction … Do not plot old and new
`flip_rate` on one axis until they are re-scored" (`powered-run-spec.md:43-47`). The shared rule it must be
scored on is `bcwm.eval.flips.FLIP_RULE` (`bcwm/eval/flips.py:40`).

---

## 2. The powered diagnostic run: `ours` and `ensemble` × 3 seeds

> **Name clash.** The spec calls this run "g3" (`powered-run-spec.md:1`). An earlier, different run already
> uses that name: `runs/g3/` in this tree and `/workspace/runs/g3` on the volume (see "Out-root" below). Give
> the new run a distinct name and a fresh out-root, for example `g4` / `/workspace/runs/g4`. That choice is the
> author's; this is only a suggestion.

**Status: the spec fixes the run's shape and its reading rule, but gives no launch command
(`docs/superpowers/plans/2026-11-27-powered-run-spec.md`, whole file).** The nearest exact commands in the
runbooks are the pilot launch with `--arms`/`--seeds` and the inline flips report. They are copied below, and
what differs is stated after them. Nothing here is composed.

**Pilot launch, one run first** (`docs/cloud.md:919-922`, step 6a):

```bash
set -o pipefail
bcwm python scripts/pilot.py launch --data-root /data/vd4rl --cache-root /cache \
    --out-root runs/pilot --ledger runs/ledger.csv --arms ours --seeds 0 2>&1 | tee -a runs/pilot-launch.log
echo "exit code: $?"
```

**The inline flip report from the rows** (`docs/cloud.md:604-611`, written for one `ours/s0` run on a fresh
out-root):

```bash
bcwm python scripts/pilot.py launch --data-root /data/vd4rl --cache-root /cache \
    --out-root /workspace/runs/pilot-r14 --ledger /workspace/runs/ledger.csv --arms ours --seeds 0
cat /workspace/runs/pilot-r14/ours/s0/flips.md                       # the answer, all rows
# the "excluding 25k" variant, CPU only, from the run's rows:
bcwm python scripts/diag_flips.py --out-root /workspace/runs/pilot-r14 --from-rows --arms ours --seeds 0 \
    --exclude-steps 25000 --report /workspace/runs/flips-no25k.md --summary-json /workspace/runs/flips-no25k.json
```

**Where these differ from what the spec asks. Each is the author's call; none is resolved here:**

- **Arms and seeds.** The spec wants `ours` and `ensemble` × seeds 0-2 (`powered-run-spec.md:27-28`). Both runbook
  commands pass `--arms ours --seeds 0`. `scripts/pilot.py:41-44` accepts several arms and seeds (choices
  `pilot.ARMS` = ours, ensemble, base; `pilot.SEEDS` = 0, 1, 2), and `scripts/diag_flips.py:83-84` defaults to
  `--arms ours ensemble` and seeds 0-2. No runbook line writes that 6-run invocation out.
- **The pilot's own report cannot read a 6-run out-root.** `pilot.py report` (`docs/cloud.md:1013-1017`) loads
  "all nine runs" and raises if any is missing (`bcwm/pipeline/pilot.py:193-210`, which loops over all of `ARMS`,
  including `base`). Without `base` it exits 1 and issues no verdict (`docs/cloud.md:1020-1023`). The `diag_flips.py`
  report path above has no such requirement.
- **`--save-dir`.** The spec's row "`--save-dir` passed, and the traces copied down" (`powered-run-spec.md:32`)
  is about `bc_frozen_latents.py`'s flag. `scripts/pilot.py` and `scripts/run_arm.py` have no `--save-dir`
  (grep, `12af5e8`), and "`run_arm` does not save per-episode zz traces"
  (`findings/2026-11-12-cheetah-flips.md:212`). As specified, a pilot launch cannot satisfy that row.
- **Actor not frozen across the compared rows** (`powered-run-spec.md:31`). A default launch already meets this
  row. The default `actor_es_patience` is 0 (`bcwm/config.py:117`), which never freezes the actor (ruling R15,
  `2026-10-23-bcwm-plan2-rulings.md:85`). Passing `--override actor_es_patience=4`, as g2 did
  (`findings/2026-11-12-cheetah-flips.md:181`), would recreate g2's frozen-actor rows, so **do not pass it**.
  `scripts/pilot.py` has no `--override` anyway; among the training launchers, only `run_arm.py` does.
  `docs/cloud.md:1130-1133` requires override
  runs to stay outside `runs/pilot` and `runs/sweeps`.
- **`gap` decorrelated from `step`, and some rows at `flip_rate` = 0** (`powered-run-spec.md:29-30`). The spec
  states these as requirements but names no flag or setting that achieves them.
- **Out-root.** A stale complete run with another `config_stamp` makes `launch` exit 2 and launch nothing
  (`docs/cloud.md:905-911`, `:601-602` "Use a fresh out-root"). The volume already holds `/workspace/runs/g3`,
  dated Nov 16 03:56 (`powered-run-spec.md:78-79`, `docs/cloud.md:727-728`). Its results are in this tree as
  `runs/g3/` (9 files, added in `78d31d2`, post-rewrite). `g3.log` opens "setup start 2026-11-16T02:53:18Z" at commit `4737e04`
  (pre-rewrite; post-rewrite `8913f5e`).
  It holds two runs, each with `metrics.jsonl`, `flips.json`, `flips.md` and a `.summary.json`:
  - `g3a-ours-es0`: 4 rows, steps 25k-100k, `agent_actor_frozen_at` -1.0 (never froze).
  - `g3b-ensemble-es4`: 4 rows, steps 25k-100k, `agent_actor_frozen_at` 15000.0.
  
  That earlier run is not this spec's run (see the name clash note above), so use a fresh out-root.

  2026-12-20: the volume copy of `/workspace/runs/g3` is gone, and a regeneration may re-create runs under that name
  (the regeneration section (`docs/cloud.md:315`), steps 3 and 4). Out-root choice is therefore still the author's,
  and the `g3` name clash is now a clash with the regenerated runs, not only with the lost ones.

**Inputs.** `/data/vd4rl` (cheetah_run / medium) and `/cache` on volume `hxahiqo0cn` (2026-12-20: that volume was
deleted; the data copy has to be fetched again, and the cache entries come from the regeneration runs or from a pilot
launch's own Phases 0-1; see the regeneration section (`docs/cloud.md:315`), steps 0 and 1; the data-copy choice there
is open). `ensemble` reuses the cached
Phases 0-1 of `ours`, which is why `ours` runs first (`docs/cloud.md:883-885`; `bcwm/pipeline/pilot.py:41`). The
pre-flight before any pilot launch is Steps 1-5 of `docs/cloud.md` (`:880-881`), and 6b/6c inspect `ours/s0`
before fanning out (`docs/cloud.md:913-964`).

**Cost (runbook figures only).**
- Per run: "one `ours/s0` run, ~4.2 GPU-h (~$2.4 at ~$0.57/h; ~$3.7 at the $0.89/h billed for the Secure Cloud
  Pod on 2026-11-07)" (`docs/cloud.md:613-614`).
- Benchmark projection, RTX 4090: `ours` 2.19 h / `ensemble` 2.25 h per run (`docs/cloud.md:284`). That
  benchmark was measured at commit `813aa7f` (pre-rewrite; post-rewrite `7537a20`), the Plan 2
  merge, before R13-R15 and `agent_feat`
  (`docs/cloud.md:279`). The runbook says to rerun the timing benchmark on Plan 2 code before trusting its
  projection (`docs/cloud.md:268-269`).
- 3 seeds of one TD3+BC arm: "~$7" (`findings/2026-11-12-cheetah-flips.md:72`).
- The guard: before each run, `check_can_launch` reserves the per-run cap of 8 GPU-h at `gpu_usd_per_hour`
  (`docs/cloud.md:985-988`; `bcwm/config.py:124-125`: $0.55/h, 8.0 h). It stops at `budget - reserve` ($350).
- Observed comparable run: g2, one `ours` run at 100k agent steps on an A100 at $2.19/h, ~54 min, ~$1.98
  (`findings/2026-11-12-cheetah-flips.md:177`).
- **No runbook gives a total for 6 runs.** It isn't composed here.

**What it is read against: Gate 0, decided by the author on 2026-11-27, and fixed before the run**
(`powered-run-spec.md:9-21`; also `2026-11-27-powered-diagnostic-run.md:149-161`):
- **Verdict (pre-registered):** `diag_win` on the **row** bootstrap. `diff > DIAG_DIFF_MIN` (0.2) with the CI's
  lower end > 0, where `diff` is ρ(oracle_bellman_err, gap) − ρ(oracle_latent_err, gap) from `rho_diff_ci`
  (`bcwm/pipeline/pilot.py:47`, `:71-73`). The statistic is fixed as pre-registered in
  `2026-10-23-bcwm-plan2-rulings.md:75`, and the diagnostic is design spec §5.4 and the kill point §5.5
  (`docs/superpowers/specs/2026-10-20-bellman-calibrated-world-models-design.md:237-286`).
- **Declared secondary, never a gate:** the run-clustered interval (`rho_diff_ci_clustered`), reported beside the
  verdict.
- **Forbidden during or after the run:** promoting the clustered interval into `diag_win`, or changing
  `DIAG_DIFF_MIN` (`powered-run-spec.md:20-21`).
- The Gate 0 ruling is recorded in the ledger as R17 (`2026-10-23-bcwm-plan2-rulings.md:192`).

---

## 3. Coverage of the calibrated bound, on a CPU pod

**Status: the runbook has exact commands, but they have nothing to run on: the volume was deleted around 2026-12-06
(recorded 2026-12-20).** It describes the step as "Post-hoc and exploratory … not
pre-registered" (`docs/cloud.md:425-426`).

**Blocked (2026-12-20):** the g2 checkpoints, the cached world model and the data copy this step reads were on the
deleted volume `hxahiqo0cn`. It cannot run until the regeneration section (`docs/cloud.md:315`) steps 1 and 2 are
done, and then it reads the regenerated run, not the lost one. The `--pool-from 25000` reasoning below rests on g2's
recorded frozen actor; a regenerated g2-type run has to show its own `agent_actor_frozen_at` and flipped-episode
counts before that is assumed; pooling a still-training actor mixes policies.

**Inputs.** (2026-12-20: these were on the deleted volume `hxahiqo0cn`; see the Blocked line above.) The arm's cached
world model under `/cache`, the run's `ckpt_*.pkl` and its `metrics.jsonl`, checked
out at the commit that produced the run (`docs/cloud.md:428-430`). CPU Pod setup: Secure Cloud, volume
`hxahiqo0cn` at `/workspace`, `jax==0.10.2` without CUDA, `JAX_PLATFORMS=cpu MUJOCO_GL=osmesa`
(`docs/cloud.md:442-448`). Pick a CPU Pod with ≥ 8 GB RAM (`docs/cloud.md:578-579`). The `base` arm has nothing
to measure (`docs/cloud.md:539-540`).

**a. Preflight. It measures nothing** (`docs/cloud.md:740-742`):

```bash
python scripts/coverage_cpu_pod.py --dry-run --cache-root <ROOT>   # measures nothing; prints the exact command
```

**b. g2 via the launcher: the held-out control first, then the policy sets** (`docs/cloud.md:499-507`):

```bash
# g2: the checkpoints are at /workspace/runs/g2/ours-s0 (only metrics.jsonl / flips.* came down)
python scripts/coverage_cpu_pod.py --dry-run                      # inputs and the exact command, measures nothing
python scripts/coverage_cpu_pod.py                                # -> /workspace/runs/g2/coverage/ours-s0.{csv,txt}

# the policy sets too (slow on a CPU Pod; read the control first)
export MUJOCO_GL=osmesa
python scripts/coverage_cpu_pod.py --with-policy --pool-from 25000 --eval-episodes 30 --name ours-s0-policy
```

- For g2 the value `--pool-from 25000` is required, not optional. It pools exactly 10 flipped episodes, which is
  `MIN_EPISODES_CI` (`docs/cloud.md:509-514`, `:529-532`, `:744-752`).
- Pooling is valid only because g2's actor is frozen at 15k. On a still-training actor it mixes policies
  (`docs/cloud.md:516-527`).

**c. Pilot-layout runs, via `check_coverage.py` directly** (`docs/cloud.md:459-466`):

```bash
mkdir -p /workspace/runs/coverage
for arm in ours ensemble; do for s in 0 1 2; do
  python scripts/check_coverage.py --data-root /data/vd4rl --cache-root /cache \
      --run-dir /workspace/runs/pilot/$arm/s$s --eval-episodes 30 \
      --csv /workspace/runs/coverage/$arm-s$s.csv 2>&1 | tee /workspace/runs/coverage/$arm-s$s.txt
done; done
```

As of 2026-11-13, `/workspace/runs/pilot` held only the stale pre-R13 `ours/s0`. The script refuses it
(exit 2), so "the loop below has nothing to run on today" (`docs/cloud.md:453-457`). The loop applies to step 2's
runs once they exist. Their out-root differs from `runs/pilot`, so `--run-dir` would have to match. No runbook
line writes that path.

**Untested path.** "Rendering on a CPU Pod has not been exercised anywhere in this project". `--with-policy` needs
`MUJOCO_GL=osmesa` exported first, and a GPU Pod with EGL is the exercised path (`docs/cloud.md:758-761`). The
held-out control needs no renderer.

**Cost (runbook figures).**
- Measured on an M2 laptop: ~95 s per checkpoint, ~16 min per 10-checkpoint run, ~1.6 h for 6 pilot runs.
- "A 2-vCPU CPU Pod is slower than the laptop (estimate 2-3x, not measured), so ~3-5 h at ~$0.06/h: well under
  $0.50" (`docs/cloud.md:574-579`).
- For g2 alone (4 checkpoints), the runbook gives no separate figure.

**What it is read against.** No pre-registered rule. It "enters neither `decide_pilot` nor the rho(bellman, gap) -
rho(latent, gap) statistic" (`docs/cloud.md:425-426`). The reading the runbook gives:
- `heldout` is expected near 1 - alpha = 0.90. If it is already low, the bound is stale (`docs/cloud.md:544-546`).
- `policy` well below `heldout` is the exchangeability failure (`docs/cloud.md:547-548`).
- Exit 0 means done "whatever the coverage: this is a diagnostic, not a gate" (`docs/cloud.md:571-572`).

---

## Open items this checklist surfaces (not decided here)

1. Was CLOSED as first written (step 1 runnable with `scripts/rescore_traces.py`, see §1); superseded: blocked,
   because the traces were lost with the volume (deleted around 2026-12-06, recorded 2026-12-20).
2. Step 2 has no 6-run launch line. Three of the spec's requirements have no named mechanism: decorrelating `gap`
   from `step`, getting rows at `flip_rate` = 0, and `--save-dir` for a pilot launch. `pilot.py report` cannot run
   on an out-root without `base`.
3. CLOSED: Gate 0 is in the rulings ledger as R17 (`2026-10-23-bcwm-plan2-rulings.md:192`).
4. DECIDED (author, 2026-12-20, ruling R21): the run A / G1 traces are not re-created, so the trace re-score stays
   blocked. Evidence both ways is in §1.
5. DECIDED (author, 2026-12-20, ruling R20): the regeneration uses the Hugging Face mirror, 100 episodes (the
   regeneration section (`docs/cloud.md:315`), step 1). Dataset content is in no cache key, so never mix copies under
   one cache root.
6. DECIDED (author, 2026-12-20, ruling R19): run regeneration steps 1, 2, 3, 4 in that order, as written. The three
   proposals in `docs/superpowers/specs/2026-12-20-phase-b-regeneration-amendments.md` are not adopted; reviving one
   would need its own ruling.
