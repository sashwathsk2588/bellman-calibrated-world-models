# Mechanism check, then a pilot where the stop rule can matter — Design

2026-12-07. Author's decisions are marked **(author)**; everything else is the designer's call, marked **(call)**.

## 1. Intent and why

**(author)** The goal is a *positive result* for Bellman-calibrated stopping: ours beating ensemble-disagreement
stopping. The R14 pilot on cheetah_run/medium did not show that (final mean 43.6 vs 48.7; late-checkpoint mean
48.0 vs 46.9, a tie).

First-principles reading of why (evidence in `bcwm/published.py`, `runs/g2`, `runs/g3`, the 2026-11-26 memo):

- **No headroom.** cheetah_run/medium: BC 51.6, best published 53.0. Every arm we ran lands in 43–54.
- **Imagination barely reaches the policy.** With actor early stopping the actor froze at 15k in both arms (g2,
  g3b); rollouts are short (mean length 2.5–4.5, zero-length 20–38%). Ours and ensemble differ only in *which*
  imagined transitions survive, and those barely matter here.
- **Eval noise exceeds any plausible effect.** Returns are bimodal (flips). A ~1e-5 actor perturbation moved the
  flip rate by 2/30 (G1).
- **The mechanism itself was never measured**: nobody has checked whether the two rules keep different transitions,
  or whether ours keeps the ones with lower true target error.

So the next step is two phases: **B** measures the mechanism cheaply on what already exists, and **A** reruns the
pilot in a setting with headroom. B gates A.

## 2. Goals, non-goals, anti-goals

Goals
- B: a decisive, cheap answer to "at matched rollout length, does the calibrated Bellman signal keep imagined steps
  with lower realised Bellman-target error than ensemble disagreement?"
- A (only if B passes): a 3-seed pilot in a mixed-data setting where ours can beat ensemble on returns.

Non-goals
- Tuning hyperparameters until ours wins in cheetah_run/medium (rejected option C).
- The full 6-setting benchmark. That comes after A.

Anti-goals (a failure even if it "works")
- A win obtained by changing the decision rule after seeing results. Every rule below is fixed **before** its
  data is looked at, and recorded in the rulings ledger.
- Reporting B as evidence on returns. B is a mechanism measurement, not an RL result.

## 3. The amendment to the pre-registered kill point (must land first)

The design's §5.5 rule says the R14 outcome means **pivot**. **(author)** chose to continue. Before any B or A
data is looked at, append a ruling to `docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md`. It records:

- the deviation and its reason (the pilot setting had no headroom and the mechanism was untested);
- that the R14 pilot outcome stands as recorded;
- B's pass rule (§4.4) and A's win rule (§5.3), verbatim;
- cost-if-wrong: a reader may judge a post-hoc continuation as a forking path. The defence is that both new rules
  are fixed before their data is seen.

The same commit appends the pending Gate 0 ruling (`powered-run-spec.md`, "Pending" item 2).

## 4. Phase B: mechanism check

### 4.1 What it measures

On **real** episodes, roll the world model open-loop under the episode's real actions for H_max steps from a
burn-in-filtered start state. This is exactly the `open_loop_errors_all` / `check_coverage` window, so the realised
k-step Bellman-target error is known for every step k = 1..H_max. For each window, score every step with each stop
signal (`StopSignal.score`), and truncate at the first step whose score exceeds that signal's threshold. That is
precisely how a rollout is cut. This works because `open_loop_errors_all` exposes, at each step k, the features of
imagined state k−1 and the real action applied there: the same `(f_{k-1}, a_{k-1}, k)` the rollout scores
(`bcwm/agent/rollout.py:56`).

Support gate **(call)**: the real rollout also cuts a step outside dataset support (`rollout.py:56-58`), and the logged
`mean_len` includes those cuts. B therefore applies the cached kNN support check to every signal identically. The
overlap (§4.4) is computed only over in-support steps, so the shared support cut cannot inflate it.

Signals compared **(call)**: `calibrated_bellman` (ours), `ensemble` (the baseline), `raw_bellman` (ablation:
does calibration matter?), `horizon` (control: a fixed cut at k, which carries no information about the state).

Matched length **(call)**: for each checkpoint, the target is the `mean_len` that checkpoint's `metrics.jsonl` row
logged (g2 runs 4.47 → 2.52 over its checkpoints, g3a 4.46 → 3.20), **capped**: L = min(logged `mean_len`,
0.8 × L_support), where L_support is the mean kept length with the support gate alone (no signal cuts). Without the
cap, a target at or above L_support would make every signal keep exactly the support-allowed steps (overlap 1), and
B would fail for a mechanical reason, not a mechanistic one. Capping at 80% forces every signal to make a real
choice. Capped checkpoints are flagged. For each signal, `recalib.matched_threshold` finds, **once per checkpoint**,
on that checkpoint's `policy` windows, the threshold giving mean kept length L. Thresholds are not
re-fitted inside bootstrap resamples. A sweep L ∈ {1, 2, 3, 4, H_max/2} is reported too, but it is **report-only**
and does not enter the pass rule.

Per signal and L, the primary measurement: the **mean realised Bellman-target error over kept steps**. Also report:
- the overlap (Jaccard) of the kept (window, k) sets, ours vs ensemble;
- the Spearman correlation between each signal's score and realised error, over all (window, k).

### 4.2 Populations

- `policy` **(primary)**: the checkpoint policy's own evaluation episodes in the simulator. These are the states the
  policy visits, where it matters. They need pixel rendering, so **(author)** this part runs on a **GPU Pod with
  EGL**, the project's tested rendering route. CPU/OSMesa rendering has never been exercised here.
- `heldout` (control): held-out dataset episodes at the logged actions.

Flipped and unflipped episodes are reported separately as well, via `bcwm.eval.flips`.

### 4.3 Inputs (inferred to be on volume `hxahiqo0cn`; nothing is trained)

**Preflight first (call).** None of these inputs has ever been listed on the volume. The docs infer them from
`run_arm`'s behaviour. The first step of the plan is therefore an author-run, read-only listing of
`/workspace/runs/g2/ours-s0`, `/workspace/runs/g3/g3a-ours-es0` and `/workspace/cache`, in the style of the trace
preflight in `docs/cloud.md`. If g3a's checkpoints are missing, B falls back to g2's policy alone, and the pass rule's
"both policies" clause becomes "g2's policy". That fallback is written into the §3 ruling now, not chosen after the
listing.

Reuse checked at 8193eb6: g2 and g3b share `config_stamp` `7213a3d0eb-068c0e291b-vf9e297`, and g3a differs only in
the agent hash. Both arms rank the world model, so all three runs share one world-model cache id. The ensemble's cache
key is arm-independent, so g3b's ensemble is what an `ours` checkpoint looks up. No key-affecting code has changed
since the runs' commit.

- The cached s0 world model and teacher for cheetah_run/medium, whose keys match R14.
- The ensemble trained for g3b.
- Checkpoints from `/workspace/runs/g2/ours-s0` (frozen actor) and `/workspace/runs/g3/g3a-ours-es0` (never froze).
  Using both gives two policies; using several checkpoints gives a spread of value functions.
- The estimator context (head, calibrator), rebuilt per checkpoint as `scripts/check_coverage.py` already does.

### 4.4 Pass rule (fixed now; recorded in the §3 ruling before data)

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

### 4.5 How it is built **(call)**

- One script, `scripts/mechanism_check.py`, modelled on `scripts/check_coverage.py`: same run-identity resolution,
  config-stamp check, artifact loading, `--dry-run` preflight and episode bootstrap.
- Shared pieces go in `bcwm/eval/diagnostic.py` as functions (window scoring, first-exceedance truncation, kept-error
  statistics). Unit tests on synthetic windows run on CPU without the simulator.
- It runs on a **GPU Pod with the volume attached** (EGL rendering for the `policy` episodes; `heldout` needs no
  rendering). The **author launches it**; agents write and unit-test it locally. Cost: the runbook's RTX 4090 rate
  ($0.89/h, `docs/cloud.md`). Runtime is unmeasured; the plan adds a `--dry-run` preflight like `check_coverage.py`'s,
  so a bad input costs seconds, not Pod-hours.
- No Config field, hash group or cache key changes.

## 5. Phase A: pilot in a setting with headroom (only after B passes)

**Scope (call): this spec's plan builds B only.** A is outlined here so its win rule can be fixed in the §3 ruling
now. A gets its own spec and plan once B passes, because it needs work that isn't on hand: the cheetah_run/mixed
data isn't on the volume or in the runbooks, and the Drive fetch has been rate-limited before.

### 5.1 Setting **(call; author may override)**

**cheetah_run/mixed.** BC 25.0, best published 61.6 (Offline DV2). Model-based methods dominate there, so imagined
data drives the policy, and the cached pipeline already targets cheetah. walker_walk/mixed (BC 16.5, best 56.5) is
the alternative if cheetah/mixed turns out to need data or env work.

### 5.2 Shape

- Arms: ours and ensemble × seeds 0–2 **(call)**, at matched mean rollout length (the existing pilot mechanism).
  `base` is optional. It isn't needed for the ours-vs-ensemble rule, but `pilot.py report` requires it (checklist
  §2), so either run it or report via `diag_flips.py` / a new report path. That choice is the author's.
- Eval: 30 episodes per checkpoint, not 10 **(call)**, so flips stop dominating the verdict.
- Actor early stopping off by default (`actor_es_patience` = 0) **(call)**. Freezing the actor at 15k is exactly what
  made both arms ≈ BC.
- Fresh out-root and a distinct run name (not `g3`/`g4`).

### 5.3 Win rule (fixed before A runs; in the §3 ruling)

Ours beats ensemble if the mean normalized return over checkpoints from 50% of training onward exceeds ensemble's by
more than one across-seed standard deviation. This is the R14 §5.5 returns criterion, unchanged except that it is
read on the late-checkpoint mean, as recorded in the ruling. The diagnostic statistic is reported alongside, as before.

### 5.4 Cost

The author's runbook figures apply: a new world model, teacher and ensemble for the setting, plus 6 runs. The plan
must quote the runbook's per-run cost and the account's current cap (`docs/cloud.md`). No estimate is invented here.

## 6. Approaches considered

| | Approach | Trade-off | |
|---|---|---|---|
| A | Move the pilot to a mixed setting | Real headroom; full pilot GPU cost; may reproduce the tie if the mechanism is absent | after B |
| **B** | **Measure the mechanism on cached artifacts first** | **Cheap (one GPU Pod for rendering, nothing trained); answers the question everything depends on** | **first (author)** |
| C | Re-tune cheetah/medium so imagination matters | ~1.5 points of headroom; forking-paths risk | rejected |
| — | More eval episodes / seeds alone | Necessary but not sufficient | folded into A |

**(author)** picked B, then A.

## 7. Left to the builder

- Exact window counts and bootstrap sizes (match `check_coverage.py`'s defaults unless too small).
- Output format: CSV rows plus a short markdown summary, in the style of `check_coverage.py`'s SUMMARY block.
- Whether `match_threshold`'s bisection range comes from score quantiles on the windows (recommended).
- Phase A's launch commands, following `scripts/pilot.py` and `docs/cloud.md`.

## 8. Known limits

- B uses **open-loop windows under real actions**, not closed-loop imagined rollouts. That is necessary because
  realised error needs real next frames. A signal could rank well open-loop and still be fooled by
  policy-on-model compounding. A is what tests the closed loop.
- B is measured in cheetah_run/medium (where the cached artifacts are). The mechanism is assumed to transfer to the
  mixed setting; A tests that.
