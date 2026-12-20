# What Phase B, the coverage check and the trace re-score read, and what regenerates it

2026-12-20, analyst, task T-0002. Read-only study at `253cd43` (branch `swarm/analyst`). Nothing was run except one
read-only call of `cache_keys()` and `run_stamp()` (reported where used). No pytest, no Runpod call, no code change.

Every claim carries a `file:line` that was opened. Inputs are derived from the code; the docs are cited only for
commands and costs. "Lost" means: on the volume `hxahiqo0cn` that the author reports deleted around 2026-12-06 (author's
word, not verified here).

## Inputs read by mechanism_check.py

All paths are `scripts/mechanism_check.py` unless stated. The `--combine` mode reads only the summary JSONs
(`:217-248`); everything below is the measuring mode.

| # | Input | Where it is read | Notes |
|---|---|---|---|
| 1 | Run directory `--run-dir` must exist | `:285-287` | exit 2 if not |
| 2 | `<run-dir>/metrics.jsonl`: identity rows (`task`, `dataset`, `seed`, `arm`) | `:288-291` via `resolve_identity` (`scripts/check_coverage.py:131-168`, rows read at `:134-150`) | `arm` defaults to `ours` only when no row records it (`check_coverage.py:157`, `:165`) |
| 3 | `<run-dir>/metrics.jsonl`: every row's `config_stamp` | `:292-302` via `run_dir_stamps` (`check_coverage.py:114-128`) | must be exactly one stamp equal to `run_stamp(cfg)` (`:299`); no stamps only warns (`:293-295`) |
| 4 | Cache `world_model/<key>.pkl` | `:306` | `_load` (`check_coverage.py:92-98`) raises `FileNotFoundError` if absent, exit 2 (`:310-312`) |
| 5 | Cache `support/<key>.pkl` | `:307` | same |
| 6 | Cache `ensemble/<key>.pkl` | `:308` | same. Used as `StopSignal(kind="ensemble", ens=ens)` at `:347` |
| 7 | `<run-dir>/ckpt_*.pkl`, all of them or `--steps` | `:309` via `checkpoint_paths` (`check_coverage.py:101-111`, name regex `:89`) | none found: exit 2 (`:313-315`) |
| 8 | `<run-dir>/metrics.jsonl`: one row per checkpoint with `step == ckpt step` and non-null `mean_len` | `:316-320` via `logged_mean_len` (`:109-124`) | the step is parsed from the file name (`:317`). Missing: exit 2 naming the step. Used as the matched-length target at `:369` |
| 9 | Dataset directory `resolve_dir(data_root, task, dataset)`, every `*.npz`, with the episode-length check | `:330-331` (after the dry run returns at `:321-324`) | `load_episodes` globs `*.npz` (`bcwm/data/vd4rl.py:37`) and enforces `1000 // action_repeat` unless `--tiny` (`:35-36`, `:51-53`). Then `split_episodes(eps, heldout_frac, seed)` (`:332`): the held-out windows are a deterministic function of the data and the seed |
| 10 | Inside each `ckpt_*.pkl`: `step`, `head`, `calib`, `agent` | `:338-349`, `:350` | a checkpoint whose `head` or `calib` is `None` is excluded, writes no rows (`:342-345`) |
| 11 | A simulator and a renderer, only for the `policy` sets | `:352-354` (`evaluate(... env_factory)`, default `make_env` at `:251`) | `--no-policy` skips it (`:352`) but then `threshold_source` is `heldout`, and `--combine` refuses that (`:225-229`) |

Cache key shape (`bcwm/pipeline/run.py:174-192`, file path `bcwm/pipeline/artifacts.py:25-26`, i.e. `root/<group>/<key>.pkl`):

- `world_model`: `{task}-{dataset}-s{seed}-{wm hash}-{support hash if ranked}-{version tag}` (`run.py:186-189`)
- `support`: `{base}-{wm_id}-{support hash}-{version tag of support, agent_feat}` (`run.py:190`)
- `ensemble`: `{base}-{wm_id}-{ensemble hash}-{calibration hash}-{version tag of ensemble, agent_feat}` (`run.py:191-192`)

Not read: the teacher cache entry. `grep -n teacher` over the three scripts returns no line. `mechanism_check.py` also never
writes the cache ("Nothing in the cache is written", docstring `:70-71`).

**The known-so-far list is confirmed:** world_model, support, ensemble (`:306-308`); the run's `ckpt_*.pkl`; one `mean_len`
row per checkpoint; the dataset for held-out windows (`:330`). Two additions it did not state: the run's
`config_stamp` and identity rows (rows 2-3), and a renderer for the `policy` sets (row 11).

**Which key the three cache entries take for the g2 / g3a overrides.** I called `cache_keys()` and `run_stamp()` on the
current tree (read-only, `PYTHONPATH` at this worktree) for cheetah_run / medium / seed 0:

- `world_model`: `cheetah_run-medium-s0-28acc9e2d3-0688a586ef-v35913f`. It is identical for `ours` and `ensemble` and
  with or without the g2 / g3a overrides.
- `support`: `…-28acc9e2d3-0688a586ef-v35913f-0688a586ef-va5613b`, identical across the same four cases.
- `ensemble`: `…-28acc9e2d3-0688a586ef-v35913f-d9eb3fc7b1-d3350a35bd-v040c42`, identical across the same four cases.
- `run_stamp`: g2 overrides (`actor_es_patience=4 agent_steps=100000 eval_episodes=30`) give `7213a3d0eb-068c0e291b-vf9e297`;
  g3a overrides (`actor_es_patience=0 …`) give `b2b0161b8b-068c0e291b-vf9e297`.

Why: the overridden fields are in the `agent` and `eval` groups (`bcwm/config.py:27-30`), and `cache_keys` uses neither
(`run.py:186-192`). The stamps equal the stamps in the surviving rows of `runs/g2/ours-s0/metrics.jsonl` and
`runs/g3/g3a-ours-es0/metrics.jsonl` (read with `jq`). The world-model key also equals the one recorded for run A
(`runs/bc_noise/s0.log:2`; `docs/superpowers/findings/2026-11-12-cheetah-flips.md:81`).

**Consequence for the docs lane.** A regenerated g2-type run will carry the same `config_stamp` as the lost one, so
`mechanism_check.py:299` cannot tell a regenerated checkpoint set from the surviving `metrics.jsonl`. Nothing in the code
catches the mix; the docs must say it.

## Inputs read by check_coverage.py

All paths are `scripts/check_coverage.py`.

| # | Input | Where | Notes |
|---|---|---|---|
| 1 | Run dir exists | `:237-239` | |
| 2 | `metrics.jsonl` identity rows | `:240-243`, `:134-168` | |
| 3 | `metrics.jsonl` `config_stamp`s | `:244-254`, `:114-128` | same rule as mechanism_check |
| 4 | Cache `world_model/<key>.pkl` **only** | `:255-257` | `FileNotFoundError` to exit 2 (`:259-261`) |
| 5 | `ckpt_*.pkl` | `:258`, `:262-264` | uses `step`, `head`, `calib`, `threshold`, `agent` (`:313-319`, `:321`, `:326`); no head or calibrator: skipped (`:316-318`) |
| 6 | Dataset `*.npz` | `:270-272` | read **even with `--no-policy`**: the held-out episodes come from it (`:272`, used at `:321`) |
| 7 | Simulator and renderer | `:326-327` | only without `--no-policy` (`:324-325`) |

Not read: support, ensemble, teacher, and `mean_len`. `metrics.jsonl` is used only for identity and stamps. Confirmed:
`check_coverage.py` loads only `world_model` from the cache (`:256-257`).

There is no `--dry-run` in this script (`:211-232`; the plan's Task 3 adds one). The CPU-Pod launcher
`scripts/coverage_cpu_pod.py` has one (`:226`, `:282`); I did not study that file beyond its docstring (`:3`, `:18`), which says it preflights run dir,
checkpoints, dataset and the world-model cache key.

## Inputs read by rescore_traces.py

All paths are `scripts/rescore_traces.py`.

| # | Input | Where | Notes |
|---|---|---|---|
| 1 | A directory of `zz_sigma{sigma}_{step}.npz` | `rescore_dir` `:111-122`, name regex `:68`, `:84-85` | each file needs a `score` array and keys exactly `ep0000`..`ep{n-1}` (`:91-98`); each trace finite and non-empty (`:100-104`); no file: exit 2, with a hint to `d/s0` (`:119-121`) |
| 2 | Optional `--old-csv` (the run's old `bc_frozen_latents` CSV) | `:163`, `:172-173`, `join_old` `:125-156` | in-repo copies exist: `runs/bc_noise/s0.csv`, `runs/bc_g1/s0.csv` (`ls`). Joined one-to-one on `(feat_noise, step)`; a mean-score difference above `tol` = 1e-6 is a `CheckpointMismatch`, exit 3 (`:149-151`, `:174-176`) |
| 3 | Code only: `bc_frozen_latents.episode_flags` and `summarize`, `bcwm.eval.flips.FLIP_RULE` | `:64`, `:66`, `:105-106` | no data |

It reads no cache entry, no checkpoint, no `metrics.jsonl`, no dataset and no simulator (docstring `:48-49`: "No rendering
is needed … and no GPU"). `--out` inside `--traces` is refused (`:165-168`).

The `.npz` files come from `scripts/bc_frozen_latents.py` run with `--save-dir`: it writes `bc_sigma*.pkl` and
`zz_sigma{sigma:g}_{step:07d}.npz` (`bc_frozen_latents.py:276-281`, flag at `:322-323`). That script **loads the cached
`ours` world model and never builds one** (`:15`, `:345-350`) and loads the dataset (`:352`). So regenerating the
traces needs the world model, support not required.

## What produces each input

Producers by input. "Verbatim" means copied character for character from the cited line(s).

**1. Dataset `cheetah_run/medium` 64px.** `docs/cloud.md:106`:

    bcwm bash scripts/fetch_vd4rl.sh cheetah_run medium

Expected output and size: `docs/cloud.md:109-111` ("200 episodes of 500 transitions … about 100K transitions"; "about 200 MB"
at `:30-31`). Caveats at `:128-149`: Drive rate limits, the 100-of-200 Hugging Face mirror ("not for the pilot or the main
runs", `:144-148`), fetch on a cheap box not the GPU box (`:98-103`). Not read by the code: dataset content is not in any
cache key (`run.py:186-192`).

**2. Teacher, world model, support (the cache entries) and 3. the `ours` run's checkpoints and `metrics.jsonl`.** One `run_arm`
call builds the first three and writes the last two:

- teacher built only when the world model is ranked (`run.py:316-319`): `wm_cfg.w_rank > 0`, default `w_rank = 1.0`
  (`bcwm/config.py:75`) and the `ours` and `ensemble` arms are ranked (`bcwm/agent/td3bc.py:281-282`; only `base` and
  `no_rank` are not, `:280`, `:287`, `run.py:183`)
- world model: `run.py:325-326`; support: `run.py:332-333`
- `ckpt_{step:07d}.pkl` per checkpoint: `run.py:208-214`, `:340`; `metrics.jsonl` row per checkpoint: `run.py:343-345`
- checkpoint cadence: every `ckpt_every` steps (default 25,000, `config.py:120`) and at the last step (`td3bc.py:511`), so
  `agent_steps=100000` gives the four steps 25000, 50000, 75000, 100000

The only verbatim command for the g2 run is `docs/superpowers/findings/2026-11-12-cheetah-flips.md:179-181`:

    scripts/run_arm.py --arm ours --task cheetah_run --dataset medium --seed 0 --data-root /data/vd4rl \
        --cache-root /cache --out /workspace/runs/g2/ours-s0 --ledger /workspace/runs/ledger.csv \
        --override actor_es_patience=4 --override agent_steps=100000 --override eval_episodes=30

Its overrides match `runs/g2/g2.log:22`. The generic single-arm form is `docs/cloud.md:294-295`:

    bcwm python scripts/run_arm.py --arm ours --task cheetah_run --dataset medium --seed 0 \
        --data-root /data/vd4rl --cache-root /cache --out runs/ours-s0 --ledger runs/ledger.csv

The g3a run (`g3a-ours-es0`, `actor_es_patience=0`): **no command survives in the repo.** `runG3.sh` was on the volume
(`docs/cloud.md:587-588`). What the repo has: the override warning `runs/g3/g3.log:24` (`actor_es_patience=0 agent_steps=100000
eval_episodes=30`), start and done lines `g3.log:23`, `:37`, and `out_dir` `/workspace/runs/g3/g3a-ours-es0`
(`runs/g3/g3a-ours-es0.summary.json`). Anything more is reconstruction by analogy with g2, not a quote.

**4. The ensemble cache entry (the question the brief asked me to settle).**
`run_arm` builds the ensemble **only when `arm == "ensemble"`**: `ens = None` at `run.py:334`, then `if arm == "ensemble":
ens = cache.get_or_build("ensemble", …, train_dyn_ensemble(…))` at `run.py:335-337`. For `ours` the value stays `None` and is
passed to `train_agent` as `ens` (`run.py:349`); the `ours` path never trains the ensemble and never looks it up. (The
ensemble is only *looked up* by the post-hoc scripts: `mechanism_check.py:308`, `scripts/diag_flips.py:55-56`.) The only
other caller of `train_dyn_ensemble` is `scripts/bench_timing.py:254`, which times it and does not write the cache (read
by grep, not studied). So:

- **An ensemble-arm run IS required to regenerate the ensemble cache entry.** An `ours`-only regeneration leaves
  `ensemble/<key>.pkl` absent, and `mechanism_check.py:308` then raises, exit 2 (`:310-312`).
- The entry is arm-independent: the computed `ensemble` key is the same for `ours` and `ensemble` (above), because the key
  uses `wm_id` and the `ensemble` / `calibration` hashes, not the arm (`run.py:183-192`). That is what the B spec says
  (`docs/superpowers/specs/2026-12-07-mechanism-check-then-mixed-pilot-design.md:105-108`).
- Evidence from the logs that g3b is what built it: `runs/g3/g3.log:22` ("ensemble cache: none") before g3a ran, g3b's run
  id `cheetah_run-medium-s0-ensemble-7213a3d0eb` (`g3.log:52`), and the B spec's list "The ensemble trained for g3b"
  (spec `:111`). The ensemble is trained before Phase 3 starts (`run.py:335-337` precedes `:349`), so the entry exists even
  if the agent phase is cut short.
- Not read by B: g3b's own `ckpt_*.pkl` and `metrics.jsonl`. B uses only its cache entry.
- No verbatim runbook command for an ensemble-arm `run_arm` call exists. `scripts/run_arm.py:31` accepts `--arm ensemble`
  (`choices=sorted(ARMS)`), and the pilot launcher runs it after `ours` because it "reuses the cached Phases 0-1 of
  `ours`" (`docs/cloud.md:718-720`; launcher form `:755-756`, `:804-805`). g3b's overrides are `actor_es_patience=4
  agent_steps=100000 eval_episodes=30` (`runs/g3/g3.log:39`).

**Teacher: read by none of the three scripts.** It is needed only to build a ranked world model (`run.py:316-322`), so it is
a prerequisite of regeneration, not of B or coverage. Skipping it would mean an unranked world model (`w_rank=0`), which has a different
key (`run.py:183`) and is a different model; that is not proposed here.

**5. Producers of the traces for `rescore_traces.py`.** `scripts/bc_frozen_latents.py` with `--save-dir`. The recorded run A
command is `docs/superpowers/findings/2026-11-12-cheetah-flips.md:71`:

    scripts/bc_frozen_latents.py --task cheetah_run --dataset medium --seed 0 --data-root /data/vd4rl --cache-root /cache --csv runs/bc_noise/s0.csv --feat-noise 0 0.1 0.3 --steps 10000 25000 50000 100000 --eval-episodes 30 --save-dir runs/bc_noise/s0 --ledger runs/ledger.csv

G1 used "run A's (§6) command with `--feat-noise 0 --steps 1000 2500 5000 10000 20000 --eval-episodes 30 --held-every 500`"
(findings `:132`, partly paraphrase, not a full command line; the docstring example is `bc_frozen_latents.py:8-9`). Both ran on the volume at
`/workspace/runs/bc_noise/s0` and `/workspace/runs/bc_g1/s0` (`docs/cloud.md:551-554`).

Two code facts that bear on whether to regenerate these (the decision is the author's, not mine):

- The current `bc_frozen_latents.py` scores flips on the shared `FLIP_RULE` itself ("It replaces this script's own earlier
  rule", `bc_frozen_latents.py:28-32`), so a fresh rerun's CSV already carries the new-rule rates and needs no re-score. (Docstring
  claim; I did not run it.)
- `rescore_traces.py --old-csv` against a rerun's traces would be refused unless each mean score matches the old CSV within
  1e-6 (`rescore_traces.py:149-151`) and the `(feat_noise, step)` sets are equal (`:146-155`). Whether a rerun reproduces
  the old scores is unknown (see Open questions).

## Runbook cost figures

Every figure the runbook or the findings file states for the commands above, with its source. Where none exists: "no
runbook figure". Nothing below is computed or estimated by me. Hourly rates first, because most figures depend on them.

**Rates.**
- RTX 4090, Secure Cloud: $0.89/h as billed 2026-11-07 (`docs/cloud.md:267`, also `:708-709`).
- A100 SXM 80 GB, Secure Cloud: $2.19/h (findings `:177`).
- $0.57/h is used for estimates in `findings:69`, `:72`, `docs/cloud.md:476`; the config default `gpu_usd_per_hour` is $0.55
  (`bcwm/config.py:124`), `max_gpu_hours_per_run` 8.0 (`:125`).
- CPU Pod: $0.06/h (`docs/cloud.md:444`, `:548`).

**Per command.**

| Command | Runbook figure | Source |
|---|---|---|
| `fetch_vd4rl.sh cheetah_run medium` | no runbook figure for time or price. Size only: about 200 MB; "slow, rate-limited and of unknown size" | `docs/cloud.md:30-31`, `:98-99` |
| Teacher (phase 0) | projected 0.20 GPU-h (`ours` and `ensemble`), RTX 4090 | `docs/cloud.md:272` |
| World model (phase 1) | projected 1.40 GPU-h; "If the world model is gone, add ~$2.4 to retrain it" | `docs/cloud.md:272`; `findings:69` |
| Support (phase 2) | projected 0.00 GPU-h (timed on half the data, 1.0 s measured) | `docs/cloud.md:272`, `:276` |
| Ensemble (phase 2, `ensemble` arm only) | projected +0.03 GPU-h | `docs/cloud.md:272`, `:274` |
| Phase 3 projected, 250k agent steps | `ours` 0.59, `ensemble` 0.63 GPU-h. Totals 2.19 / 2.25 GPU-h | `docs/cloud.md:272-273` |
| One `ours/s0` pilot run, all phases, 250k steps | ~4.2 GPU-h (~$2.4 at ~$0.57/h; ~$3.7 at $0.89/h) | `docs/cloud.md:476-477` |
| g2-type `ours` run, 100k steps, patience 4, world model already cached | ~54 min, ~$1.98 at $2.19/h on an A100, "as reported by the lead; not checkable locally" | `findings:177` |
| g3a-type `ours` run, 100k steps, patience 0 | no runbook figure | |
| Ensemble-arm run (g3b-type), 100k steps | no runbook figure | |
| Ensemble-arm run cut short (any `agent_steps` below 100k) | no runbook figure | |
| Mechanism check (`mechanism_check.py`), each run | "The runtime is **unmeasured**" ($0.89/h given) | `docs/cloud.md:708-709` |
| Coverage, one run of 10 checkpoints at 30 episodes | measured on an M2 laptop ~95 s per checkpoint, ~16 min per run. CPU Pod: "estimate 2-3x, not measured", "~3-5 h at ~$0.06/h" for the 6 pilot runs, "well under $0.50" | `docs/cloud.md:441-446` |
| Coverage for g2 alone (4 checkpoints) | no runbook figure | checklist `…author-run-checklist.md:305` says the same |
| Run A (`bc_frozen_latents`) | estimate "under 1 GPU-hour, about $0.6 at $0.57/h"; actual: script 0.217 h, pod ~27 min incl. setup, ~$0.40 | `findings:69`, `:81` |
| G1 (`bc_frozen_latents`) | pod ~9 min, ~$0.13 (as reported, not checkable locally) | `findings:132` |
| `rescore_traces.py` | "The re-score's runtime is unmeasured" | `docs/cloud.md:648-649` |
| Volume listing (CPU Pod) | "minutes of a $0.06/h CPU Pod" | `docs/cloud.md:541` |

**Caveats that travel with the projected hours** (the docs lane should carry them): the benchmark was measured at `813aa7f`,
on a 100-episode half-size dataset, before R13-R15 and the teacher's `frame_stack` change (`docs/cloud.md:268`, `:270`, `:276`,
`:729-734`), and the runbook itself says to "rerun the Step 4 timing benchmark on Plan 2 code before trusting its projection"
(`:257-258`). The Phase 3 projection is for 250k steps; I do not rescale it to 100k.

**Log records, not runbook figures** (listed so nobody has to open them; do not present as estimates):
`gpu_hours_by_phase` in `runs/g2/summary.json` (phase3_agent 0.8446437855994898, phase2_support 0.004813077805253366, phase1
2.7530065530704126e-05), `runs/g3/g3a-ours-es0.summary.json` (phase3_agent 0.9048862216243935, phase2_support
0.011272252259206854) and `runs/g3/g3b-ensemble-es4.summary.json` (phase3_agent 0.8644937123156463, phase2_support
0.05257560523847739). Wall clock from `runs/g3/g3.log:23`, `:37`, `:38`, `:53`: g3a 2026-11-16T03:00:56Z to 03:56:11Z, g3b to
04:51:27Z. g2 and both g3 runs loaded a cached world model (phase1 near 0 h), so none of these includes teacher or world-model
build time.

**Commands with no runbook figure:** `fetch_vd4rl.sh` time and price; the g3a-type run; the ensemble-arm run at any step
count; `mechanism_check.py` runtime; `rescore_traces.py` runtime; coverage for g2 alone; and the whole regeneration as one
number (the runbook gives no total).

## Smallest set R16 can be read on

**R16's rule, as written** (`docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md`):

- statistic, per run: "for each of the run's 4 checkpoints, at that checkpoint's matched L, take d = (ensemble's kept-step
  mean realised error) − (ours'). Pool d across the 4 checkpoints as their mean." (`:153-155`)
- "B **passes** if that CI lies above 0 for **both** runs' policies (g2's alone if the §4.3 fallback applies)." (`:158`)
- "A run with fewer than 2 usable checkpoints does not pass." (`:162-163`)

**Smallest artifact set on which the statistic and pass rule are defined as written** (two runs, four checkpoints each):

1. The dataset `cheetah_run/medium` 64px, all episodes (`mechanism_check.py:330-332`; the length check `vd4rl.py:35-36`).
2. Cache entries `world_model`, `support` and `ensemble` for seed 0, plus `teacher` as a build prerequisite only.
   Obtained as a by-product of the three runs below; the keys are the ones above.
3. Two `ours` runs, each with 4 `ckpt_*.pkl` and its own 4 `mean_len` rows: g2-type (`actor_es_patience=4`) and g3a-type
   (`actor_es_patience=0`), both `agent_steps=100000 eval_episodes=30` (`runs/g2/g2.log:22`, `runs/g3/g3.log:24`).
4. One ensemble-arm run, used only for the `ensemble` cache entry (`run.py:335-337`); its own checkpoints are not read.

The coverage check needs a subset of that: `world_model`, one run's checkpoints, the dataset (`check_coverage.py:255-272`). It
adds no artifact beyond what B needs, so the same set serves it. `rescore_traces.py` is a separate branch: it needs only the 17
trace files (12 + 5, `docs/cloud.md:553-554`), which come from re-running `bc_frozen_latents.py` and need the world model and dataset
but not support, ensemble or checkpoints.

**What R16's g2-only fallback would save.** Per the lines above: the g3a-type `ours` run (item 3, second run), and
`mechanism_check.py`'s g3a lines plus the two-run `--combine` (`mechanism_check.py:16-18`, replaced by `:22`). It does **not**
save the dataset, the teacher, world model or support, the ensemble-arm run, or the g2-type run, because g2's checkpoints
and the ensemble are what the fallback still reads. The price of the saved run is a runbook figure only for g2-type, not g3a (table above: "no runbook
figure" for g3a; the closest are g2's ~54 min / ~$1.98 at $2.19/h, `findings:177`, and the logged
`phase3_agent` 0.9048862216243935 h in `runs/g3/g3a-ours-es0.summary.json`, which is a log record).

**Is deliberately not regenerating g3a the fallback's trigger?** The fallback's text, quoted:

- `plans/2026-10-23-bcwm-plan2-rulings.md:179-183`: "### R16: the g3a-missing fallback (spec §4.3, fixed before the volume listing) / If
  g3a's checkpoints are missing, B falls back to g2's policy alone, and the pass rule's "both policies" clause becomes
  "g2's policy". That fallback is written into the §3 ruling now, not chosen after the listing."
- B spec §4.3, `…mechanism-check-then-mixed-pilot-design.md:101-103`: "If g3a's checkpoints are missing, B falls back to g2's
  policy alone … That fallback is written into the §3 ruling now, not chosen after the listing."

Plainly: **no, this is a new decision for the author.** The trigger is a fact found by a read-only listing ("If g3a's checkpoints
are missing"), and the ruling is headed "fixed before the volume listing" so that the choice is not made after seeing what
survives. It assumes g2's checkpoints exist and g3a's do not. Neither text mentions regeneration, cost, or a choice not to
produce g3a. In the situation now, both g2's and g3a's checkpoints are gone, so "g3a's checkpoints are missing" is literally true,
but so is the premise failing (g2's are also missing). The state in which the fallback would fire, g2 present and g3a absent,
is not the state the author is in. If the author regenerates g2 and chooses not to regenerate g3a, the pass clause "both runs'
policies" is replaced by a choice, not by the ruling's trigger. No B data exists on regenerated runs, so there is no result
the choice could be fitted to; the exposure is only that the rule would be changed by cost, which the author should decide
and record. I do not propose any change to the §4.4 pass rule; this section is a reading of the ruling's text, not an amendment.

## Open questions

1. **Reduced-step ensemble-arm run.** The ensemble entry is written (`run.py:336`) before Phase 3 (`run.py:349`), and the
   `ensemble` key does not contain `agent_steps` or `eval_episodes` (agent / eval groups, `config.py:27-30`; keys `run.py:191-192`;
   confirmed by the computed keys). So an ensemble-arm run with a smaller `agent_steps` and `eval_episodes` should write the
   same entry and cost less. I did not verify that a reduced `agent_steps` passes `Config`, warm-up and calibration preconditions
   (`calibration` group has `warmup_steps`, `refit_every`, `config.py:24-25`), and no test may be run in this task. A last
   checkpoint is logged at `done == agent_steps` (`td3bc.py:511`), so `run.py:357-358` would not raise. No runbook figure prices
   it. Decision and a verification run belong to the orchestrator and the author.
2. **Same dataset as R14?** Dataset content is not in any cache key (`run.py:186-192`), and the 100-episode Hugging Face
   subset is a different dataset under the same task and dataset name (`docs/cloud.md:144-148`). Run A's world model was
   built on "80,000 train / 9,000 held-out transitions" (`findings:81`, `runs/bc_noise/s0.log:2`), which is not the 100K the runbook
   expects for the full set (`docs/cloud.md:110`, `:126`). I did not resolve why. Which copy the regeneration uses is the
   author's call; the docs lane should record it.
3. **g3 command lines are not in the repo.** `runG3.sh` was on the volume (`docs/cloud.md:587-588`). Only overrides (`g3.log:24`,
   `:39`), run ids and out dirs survive. The g3a and ensemble-arm commands cannot be quoted, only reconstructed.
4. **The "$2.4" figure is ambiguous.** `findings:69` ("If the world model is gone, add ~$2.4 to retrain it") and `findings:72`
   ("one TD3+BC `ensemble` arm … ~$2.4 (≈ 4.2 h at $0.57/h)") give the same number for different things; `docs/cloud.md:476`
   gives it for a whole `ours/s0` run. It is not a safe price for "retrain the world model" alone. Both predate the Plan 2
   code and the teacher change (`docs/cloud.md:729-734`).
5. **Do regenerated runs reproduce the lost ones?** Not claimed. The stamps and cache keys are the same under current code
   (computed), but scores, `mean_len` and flip patterns will differ (design §8). Whether run A / G1 reruns reproduce the old
   mean scores to within 1e-6, which `rescore_traces.py --old-csv` needs (`:149-151`), is unknown; a rerun on current code
   scores flips on the shared rule directly (`bc_frozen_latents.py:28-32`), so the re-score is moot after a rerun. Whether the
   re-score is still worth doing is left as the author's decision (not decided here).
6. **Surviving `metrics.jsonl` next to regenerated checkpoints.** Same `config_stamp`, so `mechanism_check.py:299` accepts the
   mix. The surviving `mean_len` rows (g2: 4.470, 4.500, 3.312, 2.519; `runs/g2/ours-s0/metrics.jsonl`) belong to the lost run. No
   code catches this.
7. **`mechanism_check.py --dry-run` returns at `:321-324`, before the dataset (`:330`) and before any pickle is opened (`:339`).**
   So a missing dataset, an empty dataset directory or a corrupt `ckpt_*.pkl` is not seen by the dry run. This is the
   preflight lane's job (plan Task 3); stated because it is a finding about what the dry run does not check.
8. **`coverage_cpu_pod.py` not studied.** I read only its docstring and flag lines. Whether it reads anything the brief's list of
   three scripts does not is unknown.
9. **Config drift since the lost runs.** The runs were at `4737e04` (`runs/g2/g2.log`, `runs/g3/g3.log:2`). Current code produces the same
   world-model key and the same stamps, so `ARTIFACT_VERSION` and the hash groups are unchanged for these fields. I did not
   diff the code of the training phases between `4737e04` and `253cd43`; a code change that alters what a phase builds without a
   version bump would not show in the keys.
