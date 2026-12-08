# Mechanism Check (Phase B) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `scripts/mechanism_check.py`, which answers, on cached artifacts and one GPU Pod: at matched
rollout length, does the calibrated Bellman stop signal keep imagined steps with lower realised Bellman-target error
than ensemble disagreement? It also records the pre-registered rule it will be read against, before any data exists.

**Architecture:** Pure, NumPy-only statistics go in `bcwm/eval/diagnostic.py`: truncation, matching, kept-error
sums, the paired episode bootstrap and the verdict. They're unit-tested without JAX compilation or the simulator. The
script mirrors `scripts/check_coverage.py`, importing its identity, stamp, checkpoint and cache helpers as a sibling
module. It scores each `open_loop_errors` window with every `StopSignal`, applies the support gate, and writes a CSV
plus a per-run summary JSON. A `--combine` mode turns two runs' JSONs into the overall verdict.

**Tech Stack:** Python ≥ 3.11, JAX/Flax (existing models), NumPy, SciPy (`spearmanr`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-07-mechanism-check-then-mixed-pilot-design.md` (§3, §4). Phase A is
out of scope for this plan.

## Global Constraints

- The pass rule is fixed in the rulings ledger (Task 1) **before** any B data exists; code implements it verbatim:
  per-checkpoint L = that row's logged `mean_len`; thresholds fitted once per checkpoint; d = ensemble − ours
  kept-step mean realised error; d pooled as the mean over the run's checkpoints; 95% percentile bootstrap, 2000
  draws, resampling episodes within each checkpoint, paired across signals; a run passes iff CI lo > 0 and overlap
  < 0.9; overall `pass` / `mixed` / `fail` per spec §4.4.
- Signals: `calibrated_bellman` (ours), `ensemble`, `raw_bellman`, `horizon`. Scores are `StopSignal.score(
  inputs.feat_prev[:, k-1], inputs.action[:, k-1], k)` for k = 1..H_max, exactly as `bcwm/agent/rollout.py:56`.
- The support gate is `support.in_support(support_key(f, a))` on the same pair, applied to every signal.
- No `Config` field, hash group, cache key or `ARTIFACT_VERSION` changes. The script loads artifacts and never
  builds them.
- Training packages may not import the simulator (`tests/test_import_boundaries.py`). New code lives in `bcwm/eval`
  and `scripts/`, which are outside that rule.
- Agents never launch Pods. The author runs the preflight listing and the GPU run.
- Tests run as `cd <ws> && /Users/sashwathselvakumar/Documents/QRLWorld/.venv/bin/python -m pytest <files> -q`.
  Commits are conventional, with no AI attribution.

## Review Focus

1. **Target L unreachable.** The logged `mean_len` comes from closed-loop rollouts, so it can exceed what the
   support gate allows open-loop. Expected: clamp to the maximum reachable length (threshold = +inf), and flag it
   `clamped` in CSV and JSON. All signals then keep the same steps, overlap = 1, and the run fails. That is
   conservative and never silently favours ours. Pinned by `test_match_clamps_unreachable_target` (Task 2).
2. **A bootstrap draw where a signal keeps no step** (all episodes resampled have zero kept steps) → that draw's d
   is NaN and excluded (`nanpercentile`). If more than 5% of draws are NaN, raise `ValueError`: too little data to
   read. Pinned by `test_paired_ci_too_many_empty_draws_raises` (Task 2).
3. **Thresholds must be held fixed in the bootstrap** (spec §4.1). A rewrite that re-fits per draw would change the
   CI. Pinned by `test_paired_ci_uses_fixed_masks` (Task 2).
4. **A checkpoint whose `metrics.jsonl` has no `mean_len` row for its step** → exit 2 naming the step, never a
   default L. Pinned by `test_missing_mean_len_is_exit_2` (Task 3).
5. **`--combine` given one run** (the §4.3 g3a-missing fallback) → the verdict is computed over that one run; the
   output says `runs: 1 (fallback)`. Pinned by `test_combine_single_run_fallback` (Task 3).

---

### Task 1: Rulings and the volume preflight (docs, before any code is run)

**Files:**
- Modify: `docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md` (append two rulings at the end)
- Modify: `docs/cloud.md` (a subsection immediately before `## Running the pilot`)

**Interfaces:** Produces the ruling text Tasks 2–3 implement. Copy the spec's §3/§4.4/§5.3 rules **verbatim**.

- [ ] **Step 1:** Append ruling "Kill-point amendment (2026-12-07)", in the ledger's existing format (read the last
  two entries first): the deviation and its reason; that R14 stands as recorded; B's statistic and pass/mixed/fail
  rule (spec §4.4 verbatim, including the 0.9 overlap clause and the g2-only fallback); A's win rule (spec §5.3
  verbatim); Cost if wrong (spec §3).
- [ ] **Step 2:** Append ruling "Gate 0", taken from `docs/superpowers/plans/2026-11-27-powered-run-spec.md`
  ("The rule this run will be read against" and "Pending" item 2), so that pending item is closed.
- [ ] **Step 3:** In `docs/cloud.md`, add `### Preflight for the mechanism check: list its inputs`, with read-only
  commands in the style of the trace preflight (`docs/cloud.md:570-578`): `ls -la` of
  `/workspace/runs/g2/ours-s0` and `/workspace/runs/g3/g3a-ours-es0` (expect `ckpt_*.pkl` and `metrics.jsonl`), and
  `ls -la /workspace/cache/{world_model,support,ensemble}/ | head`. Copy the CPU Pod setup reference; no new costs.
- [ ] **Step 4: Verify** each citation with `sed -n`, and that both rulings' rule text is byte-identical to the
  spec's (`grep -F`).
- [ ] **Step 5: Commit** `docs: amend the kill point for the mechanism check, record Gate 0, add its volume preflight`

### Task 2: The statistics, as pure functions in `bcwm/eval/diagnostic.py`

**Files:**
- Modify: `bcwm/eval/diagnostic.py` (new section at the end, plus a module-docstring paragraph: "Mechanism check
  (post-hoc, pre-registered in the 2026-12-07 ruling): …")
- Test: `tests/test_mechanism.py` (new; NumPy inputs only, no world model)

**Interfaces — Produces:**
- `MECH_OVERLAP_MAX = 0.9`, `MECH_CI_LEVEL = 0.95`, `MECH_N_BOOT = 2000`, `MECH_MAX_NAN_FRAC = 0.05`
- `kept_lengths(scores: ndarray[M,K], support: ndarray[M,K] bool, threshold: float) -> ndarray[M] int`: the number
  of leading steps with `score <= threshold & support`.
- `kept_mask(lengths: ndarray[M], K: int) -> ndarray[M,K] bool`: step k (1-based) kept iff k <= L.
- `horizon_scores(M: int, K: int, seed: int) -> ndarray[M,K]`: `k - u_i`, with `u_i ~ U[0,1)` fixed per window. This is
  the fractional per-rollout horizon, so mean length is continuous in the threshold.
- `match_kept_threshold(scores, support, target_len: float, tol: float = 0.05) -> tuple[float, bool]`: (threshold,
  clamped). Uses `bcwm.stopping.match_threshold` on `lambda t: kept_lengths(scores, support, t)` over
  `[scores.min() - 1, scores.max() + 1]`. If the target exceeds the length at `+inf`, it returns `(inf, True)`.
- `episode_kept_sums(err, mask, episode_of_window: ndarray[M] int, n_episodes: int) -> tuple[ndarray[E], ndarray[E]]`:
  per-episode sum of `err[mask]` and count of kept steps.
- `paired_diff_ci(ckpts: list[tuple[ndarray, ndarray, ndarray, ndarray]], n_boot: int, seed: int,
  level: float = MECH_CI_LEVEL) -> tuple[float, float, float]`: each tuple is (sums_a, counts_a, sums_b, counts_b) for
  one checkpoint, a = ensemble, b = ours. Point d = mean over checkpoints of (Σsums_a/Σcounts_a − Σsums_b/Σcounts_b).
  Each draw resamples episode indices within each checkpoint (one index vector shared by a and b) and recomputes d.
  Percentile interval via `nanpercentile`; raise `ValueError` if the NaN fraction exceeds `MECH_MAX_NAN_FRAC`.
- `jaccard(a: ndarray bool, b: ndarray bool) -> float`: |a∧b| / |a∨b|, NaN if the union is empty.
- `run_passes(lo: float, overlap: float) -> bool`: `lo > 0 and overlap < MECH_OVERLAP_MAX`.
- `overall_verdict(passes: list[bool], overlaps: list[float]) -> str`: `"fail"` if any overlap ≥ `MECH_OVERLAP_MAX` or
  no run passes; `"pass"` if all pass; else `"mixed"`.

- [ ] **Step 1: Write the failing tests** (`tests/test_mechanism.py`):
  - `test_kept_lengths_stop_at_first_failure`: scores `[[0,0,5,0],[9,0,0,0]]`, support all True, thr 1 → `[2, 0]`;
    with `support[0,1] = False` → `[1, 0]`.
  - `test_kept_mask_shape_and_cut`: lengths `[0,2]`, K 3 → `[[F,F,F],[T,T,F]]`.
  - `test_horizon_scores_mean_length_continuous`: M 1000, K 5, support all True; the mean of `kept_lengths` at
    thresholds 2.0 and 2.5 differs by 0.5 ± 0.06.
  - `test_match_hits_target`: random scores M 2000, K 5 → `abs(mean(kept_lengths) - 2.7) <= 0.05`, clamped False.
  - `test_match_clamps_unreachable_target`: support True only for k ≤ 2, target 4 → `(inf, True)`.
  - `test_episode_kept_sums`: err `[[1,2],[3,4],[5,6]]`, mask `[[T,F],[T,T],[F,F]]`, episodes `[0,0,1]`, E 2 → sums
    `[8, 0]`, counts `[3, 0]`.
  - `test_paired_ci_brackets_a_clear_difference`: 2 checkpoints × 40 episodes, a's per-step error 1.0 and b's 0.5,
    with noise → d ≈ 0.5, lo > 0.
  - `test_paired_ci_zero_when_identical`: a ≡ b → d == 0 and lo <= 0 <= hi.
  - `test_paired_ci_uses_fixed_masks`: monkeypatch `match_kept_threshold` to raise; `paired_diff_ci` still runs. It
    takes only sums and counts, so it cannot re-fit.
  - `test_paired_ci_too_many_empty_draws_raises`: one checkpoint where only 1 of 20 episodes has kept steps →
    `ValueError`.
  - `test_jaccard`: identical masks → 1.0; disjoint → 0.0; both empty → NaN.
  - `test_verdicts`: `run_passes(0.01, 0.5)` True, `(0.0, 0.5)` False, `(0.1, 0.9)` False;
    `overall_verdict([True, True], [0.5, 0.5]) == "pass"`, `([True, False], [0.5, 0.5]) == "mixed"`,
    `([False, False], …) == "fail"`, `([True, True], [0.5, 0.95]) == "fail"`, `([True], [0.5]) == "pass"`.
- [ ] **Step 2: Run, expect RED** (`ImportError`: names missing from `bcwm.eval.diagnostic`; accepted for a new seam).
- [ ] **Step 3: Implement** the Interfaces above, NumPy only, plus the docstring paragraph (what is measured, that it
  is pre-registered in the 2026-12-07 ruling, and the clamp and NaN rules).
- [ ] **Step 4: Run, expect GREEN** on `tests/test_mechanism.py`, plus `tests/test_import_boundaries.py`.
- [ ] **Step 5: Commit** `feat(diagnostic): mechanism-check statistics: truncation, matching, paired episode bootstrap, verdict`

### Task 3: `scripts/mechanism_check.py`

**Files:**
- Create: `scripts/mechanism_check.py`
- Test: `tests/test_mechanism_check.py` (fast tests, plus `@pytest.mark.slow` end-to-end tests reusing the
  `run` fixture pattern of `tests/test_check_coverage.py:79-100`)

**Interfaces:**
- Consumes: Task 2's functions; from `scripts/check_coverage.py` (imported as a sibling, as
  `scripts/rescore_flips.py:62-63` does) `resolve_identity`, `run_dir_stamps`, `checkpoint_paths`, `_load`,
  `METRICS_FILE`; `cache_keys` (`bcwm.pipeline.run`); `recalib.sample_segments` / `recalib.segment_errors`
  (kind `"bellman"`, K = H_max); `StopSignal`; `support_key`; `evaluate`; `bcwm.eval.flips.flip_labels`.
- Produces:
  - `logged_mean_len(run_dir: Path, step: int) -> float`: the `mean_len` of the `metrics.jsonl` row whose `step`
    equals `step`. `ValueError` naming the step if it is missing.
  - `SIGNALS = ("calibrated_bellman", "ensemble", "raw_bellman", "horizon")`
  - CLI: `--data-root --cache-root --run-dir` (required), `--task --dataset --seed --arm` (as check_coverage),
    `--steps`, `--eval-episodes` (default 30), `--windows-per-episode` (default 64), `--n-boot` (default
    `MECH_N_BOOT`), `--no-policy`, `--override`, `--csv`, `--summary-json`, `--dry-run`, `--tiny`, and
    `--combine JSON [JSON ...]` (alone: prints the overall verdict and exits).
  - Per checkpoint and set (`heldout`, `policy`, `policy_flipped`, `policy_unflipped`; `policy` is primary): windows
    are drawn per episode (as `check_coverage.episode_coverage`); scores come from each signal (`horizon` via
    `horizon_scores`); the support mask is shared; L = `logged_mean_len`; thresholds come from
    `match_kept_threshold` per signal **on that checkpoint's `policy` windows**, and are reused for every set.
    CSV row per (step, set, signal): `L`, `clamped`, `threshold`, `kept_err`, `n_kept`, `jaccard_vs_ours`,
    `spearman_score_err`.
  - `--summary-json` (policy set): `{"run_dir", "arm", "d", "lo", "hi", "overlap", "passes", "clamped_steps"}`, where
    overlap is `jaccard` of ours vs ensemble masks pooled over the run's checkpoints.
  - `--combine`: reads the JSONs and prints `runs: N[ (fallback)]`, each run's d/CI/overlap/passes, and
    `VERDICT: pass|mixed|fail` from `overall_verdict`. Exit 0.
  - `--dry-run`: resolves identity, checks the config stamp, loads (and doesn't use) the world model, support and
    ensemble entries, and confirms every selected checkpoint has a `mean_len` row. Exit 0, or 2 naming what is
    missing. No windows, no environment.
  - Exit codes: 0 done (whatever the verdict); 2 missing artifacts or mean_len, or stamp/identity errors (as
    check_coverage).
- [ ] **Step 1: Write the failing tests:**
  - fast: `test_logged_mean_len_reads_the_step`; `test_missing_mean_len_is_exit_2`;
    `test_dry_run_missing_ensemble_is_exit_2` (artifact dir without the ensemble entry → 2, stderr names
    `ensemble`); `test_combine_two_runs_mixed` (two JSONs, passes True/False → stdout has `VERDICT: mixed`);
    `test_combine_single_run_fallback` (`runs: 1 (fallback)`).
  - slow: `test_writes_rows_per_step_set_signal` (tiny run, `--no-policy`: one row per (step, heldout, signal), 4
    signals); `test_ours_vs_ours_overlap_is_one` (monkeypatch the ensemble signal to score like ours →
    `jaccard_vs_ours == 1.0` and the summary `passes` is False).
- [ ] **Step 2: Run, expect RED** (script missing; accepted).
- [ ] **Step 3: Implement.** Module docstring: purpose and the ruling it is read against; the exact author command
  for each run (g2: `--run-dir /workspace/runs/g2/ours-s0` with g2's `--override` items as recorded in
  `runs/g2/ours-s0` / `docs/cloud.md`; g3a: `/workspace/runs/g3/g3a-ours-es0`); then
  `--combine g2.json g3a.json`; the GPU-Pod/EGL requirement for `policy`; and the open-loop limitation (spec §8).
- [ ] **Step 4: Run, expect GREEN:** `tests/test_mechanism_check.py tests/test_mechanism.py
  tests/test_check_coverage.py tests/test_import_boundaries.py`.
- [ ] **Step 5: Commit** `feat(scripts): mechanism_check.py measures stop-signal selection quality at matched length`

### Task 4: Runbook entry

**Files:** Modify `docs/cloud.md` (a subsection after Task 1's preflight); modify the checklist
`docs/superpowers/2026-12-06-author-run-checklist.md` (a new section "0. Mechanism check (Phase B)" at the top, since
it runs first).

- [ ] **Step 1:** Copy the docstring's commands verbatim, with `file:line`: dry-run, the two runs, combine. Cost: the
  runbook's RTX 4090 rate, with runtime "unmeasured". Prerequisites: re-bundle `main` after the merge (as R3 noted),
  and copy the CSV/JSON off before the Pod stops.
- [ ] **Step 2:** Verify the citations with `sed -n`; the commands are byte-identical to the docstring's.
- [ ] **Step 3: Commit** `docs: runbook and checklist entry for the mechanism check`

---

Out of scope: Phase A (its own spec after B); fixing the stale `cloud.md:322` citations in three older docs.
