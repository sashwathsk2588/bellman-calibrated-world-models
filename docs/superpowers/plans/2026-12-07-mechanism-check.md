# Mechanism Check (Phase B) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `scripts/mechanism_check.py`. On cached artifacts and one GPU Pod, it answers: at matched rollout
length, does the calibrated Bellman stop signal keep imagined steps with lower realised Bellman-target error than
ensemble disagreement? It also records the pre-registered rule it will be read against, before any data exists.

**Architecture:** Pure, NumPy-only statistics go in `bcwm/eval/diagnostic.py`: truncation, the length cap, kept-error
sums, the paired episode bootstrap and the verdict. They're unit-tested without the simulator. Threshold matching
reuses `bcwm.agent.recalib.matched_threshold`, which searches a finite range, tolerates +inf scores and warns on
fallback. The script mirrors `scripts/check_coverage.py`, importing its identity, stamp, checkpoint and cache helpers
as a sibling module. It scores each `recalib.segment_errors` window with every signal, applies the support gate, and
writes a CSV plus a per-run summary JSON. `--combine` turns the runs' JSONs into the overall verdict.

**Tech Stack:** Python ≥ 3.11, JAX/Flax (existing models), NumPy, SciPy (`spearmanr`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-07-mechanism-check-then-mixed-pilot-design.md` (§3, §4). Phase A is
out of scope for this plan.

## Global Constraints

- The rule is spec §4.1 + §4.4 **verbatim**, recorded in the ledger (Task 1) before any B data exists:
  - L = min(logged `mean_len`, 0.8 × L_support);
  - thresholds fitted once per checkpoint on its `policy` windows, with `recalib.matched_threshold`;
  - usable-checkpoint rules (no head/calibrator, or a matching fallback for ours or ensemble → excluded; a run with
    fewer than 2 usable checkpoints does not pass);
  - d = ensemble − ours kept-step mean realised error, pooled as the mean over usable checkpoints;
  - 95% percentile bootstrap, 2000 draws, resampling episodes within each checkpoint, paired across signals;
    a draw that keeps no step for a signal is NaN and dropped; more than 5% NaN → "insufficient data", the run
    does not pass;
  - a run passes iff CI lo > 0 and overlap < 0.9; overall `pass` / `mixed` / `fail`.
- Signals: `calibrated_bellman` (ours), `ensemble`, `raw_bellman` score via `StopSignal.score(inputs.feat_prev[:, k-1],
  inputs.action[:, k-1], k)` for k = 1..H_max, exactly as `bcwm/agent/rollout.py:56`. `horizon` does NOT go through
  `StopSignal.score`: it uses `horizon_scores` (Task 2), which is equivalent to `recalib.horizon_thresholds`.
- The value function for realised Bellman error is `target_value` with the checkpoint's `ck["agent"]`, as
  `diagnostic.coverage_samples` uses (`bcwm/eval/diagnostic.py:113-128`).
- The support gate is `support.in_support(support_key(f, a))` on the same pair, for every signal.
- No `Config` field, hash group, cache key or `ARTIFACT_VERSION` changes. The script loads artifacts and never
  builds them.
- `bcwm/eval` and `scripts/` are outside the import-boundary rule. Agents never launch Pods.
- Tests run as `cd <ws> && /Users/sashwathselvakumar/Documents/QRLWorld/.venv/bin/python -m pytest <files> -q`.
  Commits are conventional, with no AI attribution.

## Review Focus

1. **A target at or above the support-only length.** The cap gives L = 0.8 × L_support, flagged `capped`, and the
   signals still choose. Pinned by `test_cap_applies_when_target_exceeds_support` (Task 2).
2. **+inf calibrated scores** (the conformal upper can be inf, `bcwm/calib/estimator.py:105-114`). Matching still
   converges, because `matched_threshold` searches up to `HI_MARGIN × max finite`. Pinned by
   `test_infinite_scores_still_match` (Task 3).
3. **Too many empty bootstrap draws** → `paired_diff_ci` returns `insufficient=True`, and the run does not pass.
   Pinned by `test_paired_ci_insufficient_data` (Task 2).
4. **One match per signal per checkpoint, reused for every set and every bootstrap draw.** Pinned by
   `test_one_match_per_signal_per_checkpoint` (Task 3), which counts `matched_threshold` calls.
5. **The fallback is never inferred.** `--combine` with one JSON and no `--fallback` exits 2; with `--fallback` it
   prints `runs: 1 (fallback)`. Pinned by `test_combine_single_run_requires_fallback_flag` (Task 3).

---

### Task 1: Rulings and the volume preflight (docs)

**Files:**
- Modify: `docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md`. Insert a new section `## Mechanism check
  (2026-12-07)` **immediately before** `## Deferred minors left in place` (currently :125), holding **R16** and
  **R17**, in the format of R13–R15 (read them first).
- Modify: `docs/cloud.md` (a subsection immediately before `## Running the pilot`)

- [ ] **Step 1: R16, "Kill-point amendment and Phase B rule".** Cover: the deviation and its reason (spec §3); that R14
  stands as recorded; the B rule, copying spec §4.1's "Matched length" and "Support gate" paragraphs and all of §4.4
  verbatim; A's win rule (spec §5.3, verbatim); Cost if wrong (spec §3).
- [ ] **Step 2: R17, "Gate 0".** Take it from `docs/superpowers/plans/2026-11-27-powered-run-spec.md` ("The rule this
  run will be read against", and "Pending" item 2, which this closes).
- [ ] **Step 3:** In `docs/cloud.md`, add `### Preflight for the mechanism check: list its inputs`, with read-only
  commands in the style of `docs/cloud.md:570-578`: `ls -la /workspace/runs/g2/ours-s0 /workspace/runs/g3/g3a-ours-es0`
  (expect `ckpt_*.pkl` and `metrics.jsonl`) and `ls -la /workspace/cache/{world_model,support,ensemble}/ | head`.
  Reference the CPU Pod setup already in cloud.md; no new costs.
- [ ] **Step 4: Verify** each citation with `sed -n`, and that R16's copied text is byte-identical to the spec's
  (`grep -F` on each paragraph).
- [ ] **Step 5: Commit** `docs: R16 kill-point amendment and Phase B rule, R17 Gate 0, mechanism-check preflight`

### Task 2: The statistics, as pure functions in `bcwm/eval/diagnostic.py`

**Files:**
- Modify: `bcwm/eval/diagnostic.py` (a new section at the end, plus a module-docstring paragraph: "Mechanism check
  (post-hoc; read against ruling R16): …")
- Test: `tests/test_mechanism.py` (new; NumPy inputs only)

**Interfaces — Produces:**
- `MECH_OVERLAP_MAX = 0.9`, `MECH_CI_LEVEL = 0.95`, `MECH_N_BOOT = 2000`, `MECH_MAX_NAN_FRAC = 0.05`,
  `MECH_CAP_FRAC = 0.8`, `MECH_MIN_CKPTS = 2`
- `kept_lengths(scores: ndarray[M,K], support: ndarray[M,K] bool, threshold: float) -> ndarray[M] int`: the number
  of leading steps with `score <= threshold & support`. A +inf score never passes.
- `kept_mask(lengths: ndarray[M], K: int) -> ndarray[M,K] bool`: step k (1-based) kept iff k <= L.
- `horizon_scores(M: int, K: int, seed: int) -> ndarray[M,K]`: `k - u_i`, with `u_i ~ U[0,1)` fixed per window.
- `support_only_length(support: ndarray[M,K]) -> float`: mean of `kept_lengths(zeros, support, 0.0)`.
- `capped_target(logged_len: float, support_len: float, cap_frac: float = MECH_CAP_FRAC) -> tuple[float, bool]`:
  `(min(logged_len, cap_frac * support_len), capped)`.
- `episode_kept_sums(err, mask, episode_of_window: ndarray[M] int, n_episodes: int) -> tuple[ndarray[E], ndarray[E]]`
- `paired_diff_ci(ckpts: list[tuple[ndarray, ndarray, ndarray, ndarray]], n_boot: int, seed: int,
  level: float = MECH_CI_LEVEL) -> tuple[float, float, float, bool]`: (d, lo, hi, insufficient). Each tuple is
  (sums_a, counts_a, sums_b, counts_b) for one checkpoint, a = ensemble, b = ours. Point d = mean over checkpoints of
  (Σsums_a/Σcounts_a − Σsums_b/Σcounts_b). Each draw resamples episode indices within each checkpoint, with one index
  vector shared by a and b. NaN draws are dropped (`nanpercentile`). `insufficient` = NaN fraction >
  `MECH_MAX_NAN_FRAC`, in which case lo and hi are NaN.
- `jaccard(a, b) -> float`: |a∧b| / |a∨b|; NaN if the union is empty.
- `run_passes(lo: float, overlap: float, n_usable: int, insufficient: bool) -> bool`: `not insufficient and
  n_usable >= MECH_MIN_CKPTS and lo > 0 and overlap < MECH_OVERLAP_MAX`.
- `overall_verdict(passes: list[bool], overlaps: list[float]) -> str`: `"fail"` if any overlap ≥ `MECH_OVERLAP_MAX`
  or no run passes; `"pass"` if all pass; else `"mixed"`.

- [ ] **Step 1: Write the failing tests** (`tests/test_mechanism.py`):
  - `test_kept_lengths_stop_at_first_failure`: scores `[[0,0,5,0],[9,0,0,0]]`, support all True, thr 1 → `[2, 0]`;
    with `support[0,1] = False` → `[1, 0]`; with `scores[0,0] = inf` → `[0, 0]`.
  - `test_kept_mask_shape_and_cut`: lengths `[0,2]`, K 3 → `[[F,F,F],[T,T,F]]`.
  - `test_horizon_scores_mean_length_continuous`: M 1000, K 5, support all True; the mean of `kept_lengths` at
    thresholds 2.0 and 2.5 differs by 0.5 ± 0.06.
  - `test_support_only_length`: support `[[T,T,F],[T,T,T]]` → 2.5.
  - `test_cap_applies_when_target_exceeds_support`: `capped_target(4.47, 4.0)` → `(pytest.approx(3.2), True)`;
    `capped_target(2.5, 4.0)` → `(2.5, False)`.
  - `test_episode_kept_sums`: err `[[1,2],[3,4],[5,6]]`, mask `[[T,F],[T,T],[F,F]]`, episodes `[0,0,1]`, E 2 → sums
    `[8, 0]`, counts `[3, 0]`.
  - `test_paired_ci_brackets_a_clear_difference`: 2 checkpoints × 40 episodes, a's per-step error 1.0 and b's 0.5,
    with noise → d ≈ 0.5, lo > 0, insufficient False.
  - `test_paired_ci_zero_when_identical`: a ≡ b → d == 0 and lo <= 0 <= hi.
  - `test_paired_ci_insufficient_data`: one checkpoint where only 1 of 20 episodes has kept steps → insufficient True,
    lo and hi NaN.
  - `test_jaccard`: identical → 1.0; disjoint → 0.0; both empty → NaN.
  - `test_verdicts`:
    - `run_passes(0.01, 0.5, 4, False)` True;
    - `(0.0, 0.5, 4, False)` False; `(0.1, 0.9, 4, False)` False; `(0.1, 0.5, 1, False)` False;
      `(0.1, 0.5, 4, True)` False;
    - `overall_verdict([True, True], [0.5, 0.5]) == "pass"`, `([True, False], [0.5, 0.5]) == "mixed"`,
      `([False, False], [0.5, 0.5]) == "fail"`, `([True, True], [0.5, 0.95]) == "fail"`, `([True], [0.5]) == "pass"`.
- [ ] **Step 2: Run, expect RED** (`ImportError`: names missing from `bcwm.eval.diagnostic`; accepted for a new seam).
- [ ] **Step 3: Implement** the Interfaces, plus the docstring paragraph (what is measured, ruling R16, the cap, the
  NaN rule, usable checkpoints).
- [ ] **Step 4: Run, expect GREEN** on `tests/test_mechanism.py tests/test_import_boundaries.py`.
- [ ] **Step 5: Commit** `feat(diagnostic): mechanism-check statistics: truncation, length cap, paired episode bootstrap, verdict`

### Task 3: `scripts/mechanism_check.py`

**Files:**
- Create: `scripts/mechanism_check.py`
- Test: `tests/test_mechanism_check.py`: fast tests, plus `@pytest.mark.slow` end-to-end tests. The slow tests use a
  module fixture modelled on `tests/test_check_coverage.py:79-100` that additionally trains a tiny ensemble with
  `train_dyn_ensemble` and stores it with `ArtifactCache` under `cache_keys(cfg, "ours", …)["ensemble"]`, because
  check_coverage's fixture caches none.

**Interfaces:**
- Consumes: Task 2's functions; `recalib.matched_threshold`, `recalib.sample_segments`, `recalib.segment_errors`
  (kind `"bellman"`, K = H_max, value `target_value` with `ck["agent"]`); from `scripts/check_coverage.py` (imported
  as a sibling, like `scripts/rescore_flips.py:62-63`): `resolve_identity`, `run_dir_stamps`, `checkpoint_paths`,
  `_load`, `METRICS_FILE`; `cache_keys`; `StopSignal`; `support_key`; `evaluate`; `bcwm.eval.flips.flip_labels`.
- Produces:
  - `logged_mean_len(run_dir: Path, step: int) -> float`: the `mean_len` of the `metrics.jsonl` row for that step;
    `ValueError` naming the step if it is missing.
  - `SIGNALS = ("calibrated_bellman", "ensemble", "raw_bellman", "horizon")`
  - `main(argv=None, env_factory=make_env, flip_fns=None) -> int`, the same signature as check_coverage's `main`.
  - CLI: `--data-root --cache-root --run-dir` (required unless `--combine`); `--task --dataset --seed --arm` (as
    check_coverage); `--steps`; `--eval-episodes` (default 30); `--windows-per-episode` (default 64); `--n-boot`
    (default `MECH_N_BOOT`); `--no-policy`; `--override` (repeatable); `--csv`; `--summary-json`; `--dry-run`;
    `--tiny`; `--combine JSON [JSON ...]`; `--fallback`.
  - Per usable checkpoint:
    - windows are drawn per episode, as in `check_coverage.episode_coverage`;
    - every signal is scored, with one shared support mask;
    - L comes from `capped_target(logged_mean_len, support_only_length(<threshold-source set's support>))`;
    - **report-only L sweep** (spec §4.1): for L ∈ {1, 2, 3, 4, H_max/2}, a second `matched_threshold` per signal.
      Rows are flagged `sweep=1`; they never enter the summary JSON or the verdict. Primary rows are `sweep=0`;
    - `matched_threshold` is called once per signal, on the **`policy`** windows (on `heldout` under `--no-policy`,
      flagged `threshold_source=heldout`), and reused for every set (`heldout`, `policy`, `policy_flipped`,
      `policy_unflipped`) and every bootstrap draw;
    - CSV row per (step, set, signal): `L`, `capped`, `threshold`, `threshold_source`, `match_warning`, `kept_err`,
      `n_kept`, `jaccard_vs_ours`, `spearman_score_err`.
  - `--summary-json` (the threshold-source set): `{"run_dir", "arm", "threshold_source", "d", "lo", "hi",
    "insufficient", "overlap", "n_usable", "excluded_steps", "capped_steps", "passes", "horizon_d", "horizon_lo",
    "horizon_hi"}`. Overlap is `jaccard` of ours vs ensemble masks pooled over the usable checkpoints. `horizon_*` is
    `paired_diff_ci` with a = horizon, b = ours (spec §4.4's horizon report; report-only, not in `passes`).
  - `--combine`: refuses (exit 2) any JSON whose `threshold_source` is not `policy`. Two or more JSONs → `runs: N`;
    exactly one requires `--fallback` (else exit 2) → `runs: 1 (fallback)`. Then each run's d/CI/overlap/passes and
    its horizon − ours CI, and `VERDICT: pass|mixed|fail` from `overall_verdict`. Exit 0.
  - `--dry-run`: identity, stamp check, load (don't use) the world model / support / ensemble entries, and every
    selected checkpoint has a `mean_len` row. Exit 0, or 2 naming what is missing. No windows, no environment.
  - Exit codes: 0 done (whatever the verdict); 2 missing artifacts or mean_len, or stamp/identity errors.
- [ ] **Step 1: Write the failing tests:**
  - fast: `test_logged_mean_len_reads_the_step`; `test_missing_mean_len_is_exit_2`;
    `test_dry_run_missing_ensemble_is_exit_2` (cache without the ensemble entry → 2, stderr names `ensemble`);
    `test_combine_two_runs_mixed` (two JSONs, passes True/False → `VERDICT: mixed`);
    `test_combine_single_run_requires_fallback_flag` (no flag → 2; with `--fallback` → `runs: 1 (fallback)`);
    `test_combine_refuses_heldout_json` (`threshold_source: heldout` → exit 2).
  - slow (tiny fixture with an ensemble, `--no-policy`):
    - `test_writes_rows_per_step_set_signal` (one row per (step, heldout, signal), 4 signals,
      `threshold_source == "heldout"`);
    - `test_ours_vs_ours_overlap_is_one` (monkeypatch the ensemble signal to score like ours →
      `jaccard_vs_ours == 1.0` and summary `passes` False);
    - `test_one_match_per_signal_per_checkpoint` (wrap `recalib.matched_threshold` with a counter that records the
      target → exactly 4 calls per checkpoint at the primary L; sweep calls are counted separately and are exactly
      4 × len(sweep));
    - `test_infinite_scores_still_match` (monkeypatch ours' scores to +inf on half the steps → exit 0; ours' primary
      rows carry a finite threshold or a non-empty `match_warning`; and a checkpoint with a warning appears in
      `excluded_steps`).
- [ ] **Step 2: Run, expect RED** (script missing; accepted).
- [ ] **Step 3: Implement.** The module docstring gives the purpose, ruling R16, and the exact author commands:
  - dry-run, then g2: `--run-dir /workspace/runs/g2/ours-s0 --override actor_es_patience=4 --override
    agent_steps=100000 --override eval_episodes=30` (source: `runs/g2/g2.log:22`);
  - g3a: `--run-dir /workspace/runs/g3/g3a-ours-es0 --override actor_es_patience=0 --override agent_steps=100000
    --override eval_episodes=30` (source: `runs/g3/g3.log:24`), each with `--summary-json`;
  - then `--combine g2.json g3a.json`, or `--combine g2.json --fallback` if the preflight shows g3a's checkpoints
    missing.

  Also state the GPU-Pod/EGL requirement for `policy` and the open-loop limitation (spec §8).
- [ ] **Step 4: Run, expect GREEN:** `tests/test_mechanism_check.py tests/test_mechanism.py
  tests/test_check_coverage.py tests/test_import_boundaries.py`.
- [ ] **Step 5: Commit** `feat(scripts): mechanism_check.py measures stop-signal selection quality at matched length`

### Task 4: Runbook entry

**Files:** Modify `docs/cloud.md` (a subsection after Task 1's preflight) and the checklist
`docs/superpowers/2026-12-06-author-run-checklist.md` (a new section "0. Mechanism check (Phase B)" at the top).

- [ ] **Step 1:** Copy the docstring's commands verbatim, with `file:line`. Cost: the runbook's RTX 4090 rate, runtime
  "unmeasured". Prerequisites: re-bundle `main` after the merge, run the Task 1 preflight first, and copy the CSV/JSON
  off before the Pod stops.
- [ ] **Step 2:** Verify the citations with `sed -n`; the commands are byte-identical to the docstring's.
- [ ] **Step 3: Commit** `docs: runbook and checklist entry for the mechanism check`

---

Out of scope: Phase A (its own spec after B); fixing the stale `cloud.md:322` citations in three older docs.
