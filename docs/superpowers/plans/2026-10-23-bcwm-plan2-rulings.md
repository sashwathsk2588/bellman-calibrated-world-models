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
