# Plan 2: rulings made during execution

These are decisions the controller made on the author's behalf while running Plan 2 subagent-driven. They are copied from the SDD ledger, in order, and each says what it costs if wrong. The scope calls written into the plan itself (verdict-independent work only; frame stacking before the pilot; `PIVOT_SETTING`; the win-bar rule) are in `2026-10-23-bcwm-plan2.md`.

## Pre-flight
- **R1.** Task 3's `_match` derives the horizon arm's `u_match` (and its start states) from its own `key`, so `_refit` and the re-match share one len_fn without an extra parameter. Why: the plan's signature predated Task 2's horizon details. Cost if wrong: one extra parameter later.
- **R2.** Task 9 does not move helpers. `report.py` imports `bcwm.pipeline.pilot` and uses `_ok`, `_complete_rows`, `_f`, `_ci` and `returns_win` in place. Why: moving them would make pilot ↔ report a circular import. Cost if wrong: private-name imports a reviewer may flag; renaming later is cosmetic.
- **R3.** Task 1 may edit any test that feeds 3-channel images to the teacher (`tests/test_pipeline.py` was not in its file list). Why: the suite must stay green. Cost if wrong: none.
- **R4.** In Task 1, the implementer designs `test_rank_loss_ignores_states_without_full_history`, as long as it proves that states with `full=False` contribute zero valid pairs. Why: the plan's setup sentence was loose. Cost if wrong: none.
- **R5.** The worktree lives at `.worktrees/plan2`, excluded through `.git/info/exclude` (local, uncommitted) rather than a `.gitignore` commit on `main`. Why: no commit lands on `main`, and the author's WIP stays out of the branch. Cost if wrong: the exclude line must be re-added on another clone.
- **Trailers.** Commit trailers name the implementer's actual model (Sonnet 5.5), following Plan 1's trailer ruling. Cost if wrong: cosmetic trailer edits.

## During tasks
- **R6.** A target mean length of exactly 0 or `H_max` is reachable, so `matched_threshold` returns that endpoint with `warning=None`. Only out-of-range targets fall back with a warning. Why: hitting an endpoint within tolerance is a successful match, and Review Focus 3 required only "no crash". Cost if wrong: a one-line warning at the endpoints.
- **Task 4.** The device-latents path was verified on CPU only, by forcing `device_put`. Real-GPU behavior is left to the author's Step 5 benchmark rerun. Cost if wrong: a GPU-only failure, which surfaces in the benchmark.
- **Task 10.** MIXED is grouped with CONTINUE in the runbook's Step 7 → Step 8 mapping, following spec §5.5. Cost if wrong: none.

## Final review and fix wave
- **R7 (I3).** Every metrics row carries `config_stamp = f"{cfg.hash('agent')}-{cfg.hash('eval')}-{_version_tag(*ARTIFACT_VERSION)}"`.
  - `sweep.locate` reuses a pilot run only when the stamp matches.
  - `sweep.launch` and `pilot.launch` refuse with exit 2, touching nothing, when a complete run's stamp mismatches (including unstamped runs from earlier code).
  - Reports warn on mixed stamps.

  Why: provenance without changing any cache key, and refusing rather than overwriting, so paid runs are never destroyed. Cost if wrong: the author moves stale run directories aside by hand. Every run written before this branch counts as stale.
- **R8 (I1).** Stacked frames are folded into channels on the device inside `train_teacher`. The public `sample_transitions` / `all_transitions` keep returning host-folded arrays for other callers. Why: the smallest change that takes the host interleave out of the hot loop (k=3 sampling drops from 36.6 ms to 3.2 ms per batch). Cost if wrong: a second code path to keep consistent, which an equality test pins.
- **R9 (I2).** The per-episode `_teacher_keys` equality test is exact against a per-episode reference, and allclose (~1e-6) where the conv batch composition differs. The old code had the same dependence. Why: bit-exactness across batch sizes is not a property of the conv. Cost if wrong: none material.
- **R10.** `sweep.py plan` prices stale rows as runs to redo. Why: they must be rerun or moved aside before a launch, so pricing them is the conservative projection. Cost if wrong: an overstated projection.
- **R11.** `locate(stamp=None)`, used only by the report loader, loads stale runs, and the mixed-config warning flags them rather than dropping them. Why: R7 leaves the decision to the author, and a report never silently hides data. Cost if wrong: a reader who ignores the warning sees mixed results.
- **R12 (parked).** The pilot's own `report` path checks completeness but not the stamp. Left as is. Why: the runbook says to rerun the pilot on Plan 2 code, and `pilot.launch` already refuses stale runs. Cost if wrong: a pilot report over stale rows with no warning. The fix is one line: reuse `mixed_stamp_warning`.

## Pilot retune (2026-11-11)
- **R13.** `err_threshold_rel` goes from 0.1 to 0.5. This is the single global retune that the pilot rulings' PILOT WATCH (T11) allows.
  - **Evidence.** The 2026-11-11 `ours/s0` run (cheetah_run/medium, 178 episodes, RTX PRO 4000) had `zero_len_frac` 0.92-0.95 from 100k to 250k, scoring 13.3 against a published best of 53.0.
    - Replaying the 100k and 250k checkpoints with their own head and calibrator on 512 train start states reproduces the logged lengths (all 512 match `recalib.rollout_lengths`).
    - At step 1 the support check passes 94% of rollouts, but the calibrated Bellman bound passes only 6-8%.
    - The step-1 bound's median is 0.26-0.34 × `v_scale` (conformal `q` is 4.3-5.5), so a 0.1 × `v_scale` threshold almost never passes.
    - The early gate (`zero_len_frac` 0.44 up to 50k) was an artifact. The 10k refit calibrated against a young value function, and that bound then under-covered as values grew. The 60k refit shut the gate at once.
  - **Sweep (100k / 250k):** mean length and `zero_len_frac`, with support.

    | `err_threshold_rel` | 100k | 250k |
    |---|---|---|
    | 0.1 | 0.09 / 0.92 | 0.06 / 0.94 |
    | 0.3 | 1.23 / 0.44 | 0.79 / 0.59 |
    | 0.5 | 2.70 / 0.19 | 2.00 / 0.31 |
    | 1.0 | 4.08 / 0.07 | 3.74 / 0.11 |
    | ∞ (support only) | 4.30 / 0.06 | 4.21 / 0.06 |

  - **Why 0.5.** It is the smallest value that still gives a substantive mean horizon (about 2 of `H_max` = 5) late in training. The bound drifts up as the policy trains: the median goes from 0.26 to 0.34 × `v_scale` between 100k and 250k. At 0.5 the Bellman gate still truncates (the support-only ceiling is about 4.2), so the signal keeps doing work rather than being disabled. 0.3 would reproduce only the early, artifactual length (about 1).
  - **Cost if wrong.** Too loose: imagined targets with large model error enter the critic. The gap would show it, and the matched-length ablation arms still compare at equal length. Too tight: a shut gate again. Per the runbook there is no second retune; stop and report.
  - **Hashing and caches.** This changes the `calibration` hash, and with it the `agent` hash, the ensemble cache key and `config_stamp`. Cached teachers, world models and support indexes stay valid. Dynamics ensembles and every pilot run are stale. Move `runs/pilot/ours/s0` aside before relaunching, or `pilot.launch` exits 2. No `ARTIFACT_VERSION` bump, because no code changed meaning.

## Agent features (2026-11-11)
- **R14.** The agent and everything fit on its latents use `rssm.agent_feat` (deter + softmax of the logits) instead of the world model's `feat` (deter + the sampled one-hot code).
  - **Symptom.** The R13 rerun (`ours/s0`, `err_threshold_rel` 0.5) opened the gate as predicted (mean length 2.2-2.35 after the 60k refit) but still scored 11-17 against BC's 51.6. In the sim the cheetah flips onto its back within about 100 steps and never recovers.
  - **Evidence.** The 250k checkpoint and the cached world model were replayed locally.
    - Ruled out:
      - rendering: sim and dataset frames match in channel statistics and by eye;
      - a train/eval latent mismatch: `obs_step` and `observe` share `_filter_step`;
      - the action pairing: V-D4RL has `action[0] = 0`, so the Dreamer convention holds;
      - the Q term: the actor loss of -2.496 implies a BC error of about 0.004, so the actor is effectively BC.
    - The actor tracks the logged actions on its training latents (BC error about 0.004), but through the eval filter its error is 0.060 on train episodes and 0.073 on held-out ones. Changing only the posterior-sampling key moves its actions by 0.056.
    - Averaging the action over 32 samples does not help (12.8 vs 10.1): the actor has memorised one fixed draw per frame.
    - Pure BC with the same net and optimiser, on the same frozen latents:

      | Features | 10k | 50k |
      |---|---|---|
      | sampled `feat` | 10.3 | 16.1 |
      | deter only | 18.3 | 15.0 |
      | deter + probabilities | 47.5 | 40.7 |

      Mean of 3 episodes each.
  - **Scope.**
    - The world model and its own heads (decoder, reward, ranking Q) keep `feat`, so the world-model cache stays valid.
    - These move to `agent_feat`: the actor and critic, the `LatentData` features (and so the latent kNN support), the rollout's policy, value, signal and support, the error head's inputs and value function, the dynamics ensemble, and evaluation.
    - The diagnostic `latent_err` stays on `feat`. It is the pre-registered baseline of the pilot's decision statistic, ρ(bellman, gap) − ρ(latent, gap), and redefining it is a separate call. On sampled codes it is dominated by sampling noise (about 6.9 on both populations), which favours the Bellman error.
  - **Hashing and caches.** A new `ARTIFACT_VERSION["agent_feat"] = 1` is folded into the support and ensemble keys only. Teacher and world-model keys are unchanged, so those caches are reused. Support indexes, ensembles and every pilot run (including the R13 rerun) are stale, and `config_stamp` changes.
  - **Cost if wrong.** If `agent_feat` underperforms in the full TD3+BC agent, the 50k BC drop (47.5 to 40.7) hints at overfitting with longer training. That would be a separate fix, not a reason to return to sampled codes.

## Actor early stopping (2026-11-15)
- **R15.** The TD3+BC actor stops early on held-out BC error (option B, fix 2 of `docs/superpowers/findings/2026-11-12-cheetah-flips.md`). Approved 2026-11-15. Plan: `docs/superpowers/plans/2026-11-15-actor-early-stop.md`.
  - **Rule.** Every `actor_es_every` agent steps, `train_agent` computes the actor's BC mse on `held_lat`, the held-out latents it already holds. This uses offline data only and no simulator, so the import boundary is untouched. A copy of the best actor so far is kept. After `actor_es_patience` consecutive checks without a relative improvement of at least 1% over that best, the actor freezes.
    - **Why.** At σ = 0, run A's held-out BC mse rose 0.048 → 0.072 from 10k to 100k BC updates while the flip rate rose 0.07 → 0.23 and the score fell 50.0 → 42.2 (findings §6). Held-out mse is the overfitting signal that run A measured, and it is available offline in every setting.
    - **Why not option A** (freeze at a fixed step). The step would be picked from cheetah eval returns and then carried over to the other five (task, dataset) settings. That tunes on the evaluation simulator and assumes a stop step that transfers. Option B adapts per setting from offline data.
    - **Cost if wrong.** Within σ = 0, held-out mse only tracks flips. It does not predict them across σ: noise lowered mse while raising flips (findings §6). If it is also a poor proxy inside TD3+BC, the freeze lands at an arbitrary step. The return then moves either way, and `actor_frozen_at` shows when the freeze happened.
  - **Defaults.** `actor_es_every` = 2_500 agent steps; `actor_es_patience` = 4 checks; a 1% minimum relative improvement, as a module constant `ACTOR_ES_MIN_GAIN = 0.01` to be added in `bcwm/agent/td3bc.py`, not a `Config` field (precedents: `LAMBDA_FLOOR` there, `recalib.HI_MARGIN`). The `Config` default is `actor_es_patience` = 0, meaning off, so existing behaviour is unchanged unless a run opts in.
    - **Trade-off of the constant.** It is in no hash, and `agent` has no `ARTIFACT_VERSION` entry, so changing it later would not restamp runs. Old and new runs would then share a `config_stamp`. Changing it therefore needs its own ruling and a stamp bump (e.g. a new `ARTIFACT_VERSION["agent"]` entry).
    - **Not a retune (R13).** These defaults are set a priori from run A's step mapping, not tuned. Enabling early stopping by default (patience > 0) is the author's decision and a method change, not a second R13-style retune. G1 judges from offline, held-out signals together with the flip metric. Any default change judged on eval returns must be recorded as such.
    - **Why.** The step mapping: one BC update in run A ≈ one actor update. TD3+BC updates the actor every `policy_delay` = 2 agent steps, so run A's best cell (10k BC updates) ≈ 20k agent steps, against `agent_steps` = 250k. A check every 2_500 agent steps (1_250 actor updates) resolves that scale. Patience 4 means 10k agent steps without gain before a freeze. The earliest possible freeze is at 12.5k agent steps (a best at 2.5k, then 4 failing checks), and it restores the 2.5k actor. The 1% floor stops noise-level improvements from resetting the patience counter indefinitely.
    - **Cost if wrong.** Too eager: the actor freezes before it reaches BC quality, which shows as a low `actor_es_best` and an early `actor_frozen_at`. Too lax: it freezes late or never, and the result is today's behaviour. 10k BC updates was only the earliest cell run A measured, so the true optimum may be earlier than 20k agent steps (G1 in the plan measures 1k-20k).
  - **On freeze.** Restore the best actor, set `actor_targ` to it, and stop all updates to the actor, `actor_targ` and the actor's Adam state. The critic and its target keep training.
    - **Why.** The critic's TD target uses `actor_targ`, so syncing it means the critic goes on to evaluate the policy that is actually deployed, not a stale target or a discarded later actor. Stopping Adam as well keeps the frozen state exact and bit-checkable.
    - **Cost if wrong.** The critic then keeps fitting a fixed policy for the remaining steps. That is harmless for evaluation, which acts with the actor only, but recalibration and the gate keep using the trained `target_value`. If restore-best were wrong (the latest actor better than the best-mse one), the cost is a few thousand steps of actor training, bounded by the patience window.
  - **Hashing and caches.** Both `actor_es_every` and `actor_es_patience` go in the `agent` group. That changes `cfg.hash('agent')`, and with it `config_stamp` (`run_stamp`) and `run_id`, which embeds the agent hash (`pipeline/run.py`). So new runs get new directories, and every existing agent run becomes stale for `pilot.launch`'s stale check. This holds even at patience 0, because adding a field changes the hash. `cache_keys()` uses only the teacher, world-model, support, ensemble and calibration hashes (no group `DEPENDS_ON` the agent), never the agent hash. So the teacher, world-model, support and ensemble caches stay valid. No `ARTIFACT_VERSION` bump, because no cached artifact's code changes meaning.
    - **Cost if wrong.** If a later change made a cached artifact depend on the agent group, these fields would have to enter that key. Today none does, which this ruling checked against `cache_keys()` at `gpu-run-2` @ `cff2753`.
  - **`Config.tiny()`.** Shrinks `actor_es_every` only (a step count, so that it fires within tiny's 20 `agent_steps`). `actor_es_patience` and the 1% floor keep their values.
    - **Why.** CLAUDE.md: tiny shrinks sizes and step counts, never algorithmic choices. Patience is a decision rule, not a step count.
    - **Cost if wrong.** If tiny changed patience, the CPU tests would test a different stopping rule from the one GPU runs use.
  - **Research risk.** R14 measured the actor as already effectively BC (BC error about 0.004). A frozen near-BC actor can therefore mask differences between arms: if every arm deploys roughly the same early BC policy, the arms differ only through the critic and gate, which the actor no longer follows. So `actor_frozen_at` (-1 while live), `actor_es_best` and `actor_held_bc_mse` are reported per arm at every checkpoint. They go into `ctx.metrics` and reach the checkpoint row through `_agent_columns`, so the columns arrive `agent_`-prefixed. The held-out metric is named `actor_held_bc_mse`, not `held_bc_mse`, so it cannot be confused with `scripts/bc_frozen_latents.py`'s `held_bc_mse` column, which is measured differently. The final row column names are pinned in Step 2.
    - **Open, undecided by the author.** Whether "all arms freeze at about the same step" counts as a valid result or as a sign that early stopping has erased the comparison.
    - **Cost if wrong.** A headline result that reflects early stopping rather than the Bellman-calibrated signal. The per-arm freeze steps make this visible rather than silent.
  - **Evidence strength.** The case for early stopping is one trend at one seed: at σ = 0 the flip rate rose 2/30 → 7/30 (10k vs 100k), Fisher p ≈ 0.15, with 95% CIs of 1-22% and 10-42%. It is supportive, not established. This is why the `Config` default stays off and the plan validates on GPU (G1, G2) before any default changes.
  - **Implementation decisions** (Phase 1, `bcwm/agent/td3bc.py`; not covered above, approved in review).
    - **Best vs patience reference (min_delta semantics).** Two quantities are tracked. The best actor and its mse follow *any* lower mse, and that actor is the one restored. A separate patience reference moves only on a gain of at least `ACTOR_ES_MIN_GAIN` over the reference, and that gain resets the count of failing checks.
      - **Why.** If the 1% target moved with every sub-1% gain, a steady 0.9%-per-check creep would freeze an actor that is still improving. With a fixed reference, cumulative gains count. Restoring the true best keeps the lowest-mse actor even when its own gain was under 1%.
      - **Cost if wrong.** A slow creep delays the freeze, because each 1% of cumulative gain resets the count. The restored actor can be a later one than the one at the last reset.
    - **Checks run at patience 0.** They act as a diagnostic: the mse is logged, nothing freezes, and no RNG is drawn.
      - **Why.** Every run then logs the held-out BC curve, at the cost of one batched forward pass per `actor_es_every` steps. Pinned inert: a patience-0 run with checks equals a run with none, apart from the diagnostic keys.
      - **Cost if wrong.** The negligible compute. "Off" means "never freezes", not "never measures".
    - **Checkpoint mse source.** It reuses the check from the same step if one ran. Once frozen it is `actor_es_best`, because the frozen actor is the best one. Otherwise it is computed fresh.
      - **Why.** No duplicate forward pass, and a deterministic value once frozen.
      - **Cost if wrong.** None to training. Only the reported value's provenance changes.
    - **`actor_es_best` is NaN before the first check.** It appears in a row as null, listed in `nonfinite`.
      - **Why.** No check means no best. A sentinel number would read as a measurement.
      - **Cost if wrong.** A null column. It does not occur at the default or tiny settings, where `ckpt_every` is a multiple of `actor_es_every`.
    - **`held_lat` device copy.** `held_lat.feat` and `.action` are copied to the device once, about |held| × feat_dim × 4 B (~55 MB at full size). The copy is outside `device_bytes` and happens even when that is None.
      - **Why.** It avoids a host-to-device transfer of the held-out set at every check.
      - **Cost if wrong.** The extra device memory, which would matter only on a GPU already at its `device_budget()` limit.
    - **`ValueError` on bad settings.** Raised for `actor_es_every` ≤ 0 or `actor_es_patience` < 0.
      - **Why.** A modulo by zero, or a negative patience, would otherwise fail obscurely or silently mean "off".
      - **Cost if wrong.** None. Loud failure before any training.
    - **Actor Adam state kept at freeze.** It is not reset, and the actor is never unfrozen.
      - **Why.** A frozen actor never reads its optimiser state again, so keeping it is the smallest change and stays bit-checkable.
      - **Cost if wrong.** Unfreezing (not implemented) would resume with stale moments, and would need its own ruling.

## Mechanism check (2026-12-07)
- **R16. Kill-point amendment and Phase B rule.** The project continues past the design's §5.5 kill point, with two new rules fixed before their data is seen: a mechanism check (Phase B) and, only after it, a pilot in a mixed-data setting (Phase A). Spec: `docs/superpowers/specs/2026-12-07-mechanism-check-then-mixed-pilot-design.md` (§3).
  - **Deviation.** The spec records that the design's §5.5 rule says the R14 outcome means **pivot**, and that the author chose to continue.
  - **Why.** The pilot setting had no headroom and the mechanism was untested.
  - **R14 stands.** The R14 pilot outcome stands as recorded. Neither rule below re-reads it.
  - **Cost if wrong.** A reader may judge a post-hoc continuation as a forking path. The defence is that both new rules
    are fixed before their data is seen.

The rule text below is copied verbatim from the spec. Section numbers inside it are the spec's.

### R16: Phase B support gate and matched length (spec §4.1)

Support gate **(call)**: the real rollout also cuts a step outside dataset support (`rollout.py:56-58`), and the logged
`mean_len` includes those cuts. B therefore applies the cached kNN support check to every signal identically. The
overlap (§4.4) is computed only over in-support steps, so the shared support cut cannot inflate it.

Matched length **(call)**: for each checkpoint, the target is the `mean_len` that checkpoint's `metrics.jsonl` row
logged (g2 runs 4.47 → 2.52 over its checkpoints, g3a 4.46 → 3.20), **capped**: L = min(logged `mean_len`,
0.8 × L_support), where L_support is the mean kept length with the support gate alone (no signal cuts). Without the
cap, a target at or above L_support would make every signal keep exactly the support-allowed steps (overlap 1), and
B would fail for a mechanical reason, not a mechanistic one. Capping at 80% forces every signal to make a real
choice. Capped checkpoints are flagged. For each signal, `recalib.matched_threshold` finds, **once per checkpoint**,
on that checkpoint's `policy` windows, the threshold giving mean kept length L. Thresholds are not
re-fitted inside bootstrap resamples. A sweep L ∈ {1, 2, 3, 4, H_max/2} is reported too, but it is **report-only**
and does not enter the pass rule.

### R16: Phase B statistic and pass rule (spec §4.4)

The statistic, per run (g2, g3a) **(call)**: for each of the run's 4 checkpoints, at that checkpoint's matched L, take
d = (ensemble's kept-step mean realised error) − (ours'). Pool d across the 4 checkpoints as their mean. The 95% CI is a
percentile bootstrap (2000 draws) that resamples `policy` episodes **within each checkpoint**, with thresholds held
fixed (§4.1).

B **passes** if that CI lies above 0 for **both** runs' policies (g2's alone if the §4.3 fallback applies).

Usable checkpoints **(call)**: a checkpoint is excluded from its run's statistic if it has no Bellman head or
calibrator yet, or if `matched_threshold` falls back (returns a warning) for ours or ensemble. A run with fewer than
2 usable checkpoints does not pass. A bootstrap draw in which a signal keeps no step gives a NaN d and is dropped. If
more than 5% of draws are NaN, the run is "insufficient data" and does not pass.

A run **passes** if its CI lies above 0 and its overlap is < 0.9. Overall **(call; this resolves the conflict with the
"Mixed" outcome below)**: B **passes** if every run passes, is **mixed** if some but not all runs pass, and
**fails** if:
- no run's CI lies above 0; **or**
- the kept-set overlap (Jaccard over in-support (window, k) steps, at the matched L, pooled over the run's
  checkpoints) is ≥ 0.9 for either run. The rules then make the same choices, so no setting can separate them on
  returns.

Separately, if `horizon` matches both learned signals (its CI overlaps ours'), that is reported prominently. It means
the stopping signals carry little information beyond rollout length.

Outcomes: **pass → A**. **Fail → stop**, and the author decides between the negative-result write-up and revising
the signal. **Mixed** (pass on one policy only) → the author decides before A. A is never started automatically.

### R16: the g3a-missing fallback (spec §4.3, fixed before the volume listing)

If g3a's checkpoints are missing, B falls back to g2's policy alone, and the pass rule's
"both policies" clause becomes "g2's policy". That fallback is written into the §3 ruling now, not chosen after the
listing.

### R16: Phase A win rule (spec §5.3)

Ours beats ensemble if the mean normalized return over checkpoints from 50% of training onward exceeds ensemble's by
more than one across-seed standard deviation. This is the R14 §5.5 returns criterion, unchanged except that it is
read on the late-checkpoint mean, as recorded in the ruling. The diagnostic statistic is reported alongside, as before.

### Gate 0 (2026-11-27)
- **R17. Gate 0.** Copied verbatim from `docs/superpowers/plans/2026-11-27-powered-run-spec.md`, "The rule this run will be read against". This closes item 2 of that file's "Pending" list.

**Gate 0 ruling, decided by the author 2026-11-27.** `diag_win` stays on the **row** bootstrap
(`bcwm/pipeline/pilot.py:71-73`, `DIAG_DIFF_MIN = 0.2`) and remains the **pre-registered verdict**, unchanged.
The **run-clustered** interval is reported **beside** it as a **declared secondary**, never as a gate.

- **Why.** `2026-10-23-bcwm-plan2-rulings.md:75` fixes ρ(bellman, gap) − ρ(latent, gap) as the pre-registered
  statistic and records that redefining it is a separate call. Changing the gate after seeing g2 is precisely what
  pre-registration exists to forbid. Reporting the honest interval alongside costs nothing and hides nothing.
- **Cost if wrong.** Two numbers to explain, and a reader who mistakes the secondary for the gate. Both are
  presentation risks, not inference risks: no run becomes a pass that was not one.
- **What this forbids.** Promoting the clustered interval into `diag_win`, or altering `DIAG_DIFF_MIN`, at any
  point during or after this run. The more statistically honest gate was considered and explicitly not chosen.

### Regenerated runs (2026-12-17)
- **R18. Phase B is read on regenerated runs.** The runs R16 names were lost with the volume, so Phase B is read on one regeneration of each, decided before any of them starts.
  - **What was lost.** The author deleted volume `hxahiqo0cn` (about 2026-12-06; last billed in the 2026-12-05 bucket; author-reported, not verified here). With it went the g2 (`/workspace/runs/g2/ours-s0`) and g3a (`/workspace/runs/g3/g3a-ours-es0`) checkpoints, the cached s0 world model, teacher, support index and dynamics ensemble, and the run A / G1 traces. The `runs/` files tracked in the repo survive.
  - **Decision.** Wherever R16 names g2 or g3a, it now means these regenerated runs. Each is arm `ours`, seed 0, cheetah_run/medium, on the code at `origin/main` @ `253cd43` (the `59dad76` tree minus 18 README lines; the author rewrote history, so `59dad76` is no longer on main), plus any later commit that leaves `bcwm/` and `scripts/run_arm.py` unchanged.
    - **g2:** `actor_es_patience=4`, `agent_steps=100000`, `eval_episodes=30` (`runs/g2/g2.log:22`).
    - **g3a:** `actor_es_patience=0`, `agent_steps=100000`, `eval_episodes=30` (`runs/g3/g3.log:24`).
    - **Ensemble.** Same cache key, so the same artifact, as g3b's: its key carries no arm, agent or eval field (`bcwm/pipeline/run.py:191-192`, `bcwm/config.py:27-30`). It is trained by `run_arm --arm ensemble` at g3b's overrides (`actor_es_patience=4`, `agent_steps=100000`, `eval_episodes=30`; `runs/g3/g3.log:39`), because `run_arm` builds the ensemble only when the arm is `ensemble` (`bcwm/pipeline/run.py:334-337`).
  - **Where (amended 2026-12-18, before any regenerated run started).** A rented GPU Pod, launched by the author, on the same data: V-D4RL cheetah_run/medium/64px from Drive folder `1HGyl7qixUn6K2-_A6M8f8F0puytP100t` (`scripts/fetch_vd4rl.sh:35`), all 200 episodes. Outputs, caches and data go to a durable network volume, written here as the placeholders `<OUT_DIR>`, `<CACHE_DIR>` and `<DATA_DIR>`. The 2026-12-17 version of this ruling named the author's Apple M2 (8 GB, JAX on CPU). `scripts/bench_timing.py` on that machine measured 2.27 s/step for the teacher, 41.75 s/step for the world model and 0.83 s/step for the ensemble (`runs-local/bench_m2.log`, not tracked), about 50 days of CPU before any agent training, and the run was stopped for low memory before the agent phase was timed. `docs/superpowers/2026-12-17-local-m2-runbook.md` is kept as the record of that plan; it is not the runbook for these runs.
  - **R16 otherwise unchanged.** The pass / mixed / fail rule, the 0.8 cap on L, the usable-checkpoint rules and the g3a-missing fallback all stand verbatim. The fallback's trigger for regenerated runs is fixed in the crash decision below.
  - **One regeneration, no retry rule.** Each run is regenerated once, before any result is seen. Nothing here lets a rerun replace a result.
  - **Crashed or failed regeneration (author decision, 2026-12-17).** A crash, sleep or kill **resumes** the same run: the cached teacher, world model, support and ensemble are reused, and the agent phase restarts from step 0 with the same seed and config.
    - **Source.** That is `run_arm`'s own behaviour. A finished artifact is reused from the cache, and an interrupted build restarts because only a complete artifact is ever written (`bcwm/pipeline/artifacts.py:32-47`, `:50-59`). `metrics.jsonl` is truncated at the start of every run, and nothing resumes an agent from a checkpoint (`bcwm/pipeline/run.py:301`).
    - **Final.** A run that completes is final. It is never rerun for another result.
    - **Fallback.** R16's g2-only fallback applies only if the g3a regeneration cannot be completed.
  - **Why.** The only other options are to give up Phase B or to wait for a new volume and GPU spend. The rule is fixed before any regenerated data exists.
  - **Cost if wrong.** The regenerated runs differ from the lost ones in three ways:
    - data size: the author reports the lost runs trained on 178 of the 200 episodes. The repo has no direct record for g2 or g3. Indirect evidence only: `runs/bc_noise/s0.log:2` and `runs/bc_g1/s0.log:22` (Nov 15) record 80000 train / 9000 held-out transitions on the s0 world model, which is 178 episodes at 500 transitions each (`docs/cloud.md:110`). Those are runs A and G1, not g2 or g3;
    - hardware numerics: a different GPU and driver stack than the lost runs' Pod may give different floating-point results;
    - code version: `253cd43`, not `4737e04`.

    So the logged `mean_len` and every statistic can differ from g2's and g3a's recorded ones, and a pass or fail then says nothing about the lost runs. A reader may also suspect a rerun-until-it-passes; the defence is the single regeneration and the absence of any retry rule. A verdict on regenerated runs does not transfer to the lost ones, and R16's open-loop limitation still applies.
  - **Hashing and caches.** Nothing changes. The g2 and g3a overrides are `agent` and `eval` fields (`bcwm/config.py:27-30`), and `cache_keys` (`bcwm/pipeline/run.py:183-192`) uses only the teacher, world_model, support, ensemble and calibration hashes. So the regenerated runs share every cache entry with each other and with the keys the lost runs used; only `config_stamp` differs. `bcwm/config.py`, `bcwm/pipeline/run.py` and the `world_model`, `support`, `stopping`, `teacher` and `data` packages are identical at `4737e04` (the lost runs' commit, pre-rewrite) and `253cd43` (`git diff --quiet` over those paths). The warning at `runs/g2/g2.log:22` is `scripts/run_arm.py:48-51`'s fixed message for any `--override`; it is not evidence of a new cache key. Everything is rebuilt in `<CACHE_DIR>`.

## Deferred minors left in place (from the final review's triage)
These are recorded so they are not lost. None blocks a correct pilot.
- **Benchmarking:** `scripts/bench_timing.py` doesn't model re-match cost (under 1% of the cap), and it re-encodes the held-out episodes for diagnostics because it doesn't pass `held_lat`. That overstates the cost, which is the conservative direction.
- **Validation:** `rematch_every` and `refit_every` values of 0 or less aren't validated (they fail loudly). Tuple-valued cluster labels get flattened (also loud).
- **Reports:**
  - `scripts/sweep.py report --sweep X` rewrites `main.md` from that sweep's runs only. This is documented in `docs/cloud.md` Step 8c.
  - The `report` subcommand accepts an unused `--ledger`.
  - `_read_run` doesn't catch `UnicodeDecodeError`.
- **Test strength:**
  - several assertions are weak but backed by stronger tests elsewhere (Tasks 2, 3, 4, 6, 9);
  - the cache-key regression test mirrors the key composition inline;
  - no test pins the cluster labels passed to the clustered CI.
- **Cosmetic:** a stale test name (Task 2), import order, a duplicated `wm_cfg` expression (pre-existing), ragged docstring wraps, and a long line in `diagnostic.py`.
