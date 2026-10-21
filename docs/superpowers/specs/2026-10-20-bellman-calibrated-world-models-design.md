# Bellman-Calibrated World Models for Offline Q-Learning — Design

Date: 2026-10-20
Status: draft for review
Target venue: NeurIPS 2027 (deadline ~mid-May 2027)

Items marked **(my call)** were proposed by Claude during brainstorming and accepted
without discussion, or settled after the conversation; check them while reading.
Everything else was decided by the author.

---

## 1. Intent and why

Lambert et al., *Objective Mismatch in Model-Based RL*, showed that a world model can
get better at its training objective (next-observation likelihood) while the policy
trained on it gets worse. In offline RL from pixels this matters most where the learned
policy drifts away from the dataset: imagined rollouts there produce bad Bellman targets,
and Q-learning chases them (overestimation, exploitation of model artifacts).

This project builds a **method** and is a **method paper first**:

1. Train a latent world model to preserve **rewards and the ranking of actions by value**,
   not just to reconstruct pixels.
2. Estimate, for each imagined transition, how wrong its **Bellman target** is likely to
   be, using **calibrated** uncertainty plus a **dataset support check**.
3. **Truncate** imagined rollouts at the first step that fails either check, so
   Q-learning only consumes imagined targets that are trustworthy.

The supporting research question, answered as evidence for the method rather than as a
separate headline:

> Does Bellman-target error predict policy failure under (offline) distribution shift
> better than ordinary next-state or pixel error?

### What success looks like

- Primary: the method clearly beats its own ablated base, and matches or beats the best
  published V-D4RL baseline in at least 4 of the 6 settings (§5.2).
- Supporting: the key ablation shows that stopping on calibrated Bellman-target error
  beats stopping on next-state ensemble disagreement, pixel error, or a fixed horizon.
- Supporting: across checkpoints, Bellman-target error rank-correlates more strongly
  with the value overestimation gap than pixel or latent next-state error does.

### Fallback (author's decision)

If the method does not beat baselines on returns, the project is still written up if the
diagnostic gives a clean answer **either way**. A careful negative result ("Bellman-target
error does not predict failure better") is acceptable, e.g. as a workshop paper.

---

## 2. Goals, non-goals, anti-goals

**Goals**
- A working JAX implementation of the method on V-D4RL from pixels.
- Main results table, ablation table, and a diagnostic correlation study.
- Total cloud spend under $500.

**Non-goals**
- Environment/dynamics shift at test time (changed physics, distractors). Shift here means
  only *learned policy vs. offline dataset*.
- State-based D4RL as a headline benchmark (only used for cheap local debugging).
- Re-running every published baseline.
- Humanoid tasks.

**Anti-goals** (would make the paper fail even if numbers look good)
- Per-dataset hyperparameter tuning. One hyperparameter set across all main settings
  (a small, declared exception list is acceptable only if justified in the paper).
- Any use of the simulator (oracle state resets, true dynamics) during **training**. The
  simulator is used only to *measure* outcomes (returns, overestimation gap).
- A Bellman-error claim that ignores Fujimoto et al. 2022 (see §5.4).

---

## 3. Constraints

- **Compute:** paid cloud credits, budget **under $500 for the whole project**: this
  includes debugging, failed runs, the pilot, diagnostic simulator rollouts (CPU), and the
  pivot reserve (§5.5). Rough estimate **(my call)**: spot RTX 4090 / A10-class GPUs at
  ~$0.40–0.70/hr ≈ 700–1,200 GPU-hours. **(my call)** The ~8 GPU-hour cap applies to
  Phases 0–3 combined for one (setting, seed); otherwise the plan does not fit.
  **(my call)** Hold back ~$150 until the kill point.
- **Local machine:** M2 MacBook, 8 GB RAM. Used for development and small debugging runs
  only (JAX on CPU; do not rely on jax-metal). Keep disk usage in check — do not
  download the full V-D4RL suite locally.
- **Framework:** **JAX** (author's preference).
- **Timeline:** ~7 months to NeurIPS 2027.
- **Repo:** `QRLWorld` is currently empty and not a git repository.

---

## 4. The method (decided parts)

### 4.0 Training phases **(my call)**

Training is split into phases so the expensive world model is trained once per
(setting, seed) and reused across all Q-learning ablations — this is the main budget
saver.

- **Phase 0 — Teacher critic.** Train a model-free critic on the real offline data only
  (IQL or CQL with a DrQ-style pixel encoder; builder picks). Freeze it.
- **Phase 1 — World model.** Train the latent world model (§4.1) using the frozen
  teacher for the ranking loss. Freeze it.
- **Phase 2 — Estimators.** Build the latent kNN support index (§4.3) and fit and
  calibrate the Bellman-error estimator (§4.2) on the frozen model.
- **Phase 3 — Q-learning.** Run offline Q-learning on real transitions mixed with
  truncated imagined rollouts (§4.4, §4.5).

Phases 2–3 are cheap relative to Phase 1 and are what the ablations vary.

### 4.1 World model

- A latent world model learned from 64×64 pixels, in the RSSM/Dreamer family
  **(my call)**.
- Losses: latent dynamics, reward prediction, and **a pairwise action-ranking loss**.
  Pixel reconstruction stays only as an auxiliary loss; it is not the main objective.
- **Ranking loss (author's decision: pairwise ranking against a real-data critic):**
  - A Q-head on the world-model latents, `Q_wm(z, a)`.
  - At dataset states, sample candidate actions. The frozen Phase-0 teacher critic scores
    them, and `Q_wm` has to order pairs the same way (pairwise logistic or margin loss).
  - **Support restriction (accepted note):** the loss only uses candidate actions that
    pass a support check, because the teacher critic itself extrapolates badly at
    unsupported actions. Phase 1 has no frozen world-model latents yet, so this check
    runs in the **frozen teacher encoder's feature space** (or an equivalent stable
    space; builder's choice). The always-included pair member is the logged dataset action.
  - **`Q_wm` is auxiliary only (my call).** It exists to shape the latents. The Phase 3
    critic is **not** initialized from `Q_wm` or regularized toward it. So ablation 2
    ("no ranking loss") is purely a latent-quality ablation.

### 4.2 Calibrated Bellman-target error estimator

- Quantity of interest, **per rollout step k = 1…H_max (author's decision: calibrate
  per horizon)**. Take a real dataset trajectory segment starting at latent `z_t`. Roll
  the model **open-loop with the logged actions** `a_t … a_{t+k−1}`, then compare the
  imagined k-step target with the real one:
  `err_k = | (Σ_{i<k} γ^i r̂_{t+i} + γ^k V(ẑ_{t+k})) − (Σ_{i<k} γ^i r_{t+i} + γ^k V(z_{t+k}^real)) |`.
  Here `ẑ` are model-predicted latents and `z^real` are encodings of the real observations.
  `V` is the current target critic of Phase 3. For k = 1 this reduces to the one-step
  Bellman-target error.
- A small head predicts `ê_k(z, a, k)` (or one head per k; builder's choice) from the
  current latent, the action, and the step index.
- **Calibration (author's decision: against held-out real targets):** calibrate each
  `ê_k` on a held-out split of dataset trajectory segments, where the real k-step target
  is known. The method could use split-conformal quantiles or temperature scaling; the
  builder picks one and justifies it. This lets the paper claim calibration over the
  **whole rollout horizon**, not only step 1.
- Caveat to state in the paper: calibration is measured along *logged* action sequences.
  At rollout time the actions come from the policy, and the support check (§4.3) is what
  keeps those `(ẑ, a)` pairs close enough to the data for the calibration to transfer.
- Because `V` changes during Phase 3, refit and recalibrate the estimator periodically
  **(my call; schedule left to the builder)**.
- Calibration only holds on-support. Off-support, the support check (§4.3) is
  responsible. **The paper's story is: calibrated error inside support, a hard boundary
  outside it.**

### 4.3 Dataset support check

- **Author's decision: latent kNN distance.** The distance from imagined `(z, a)` to its
  k nearest dataset `(z, a)` pairs in the frozen world model's latent space.
- Threshold = a quantile of the same distance computed on held-out dataset pairs.
- The index is built once per frozen world model (Phase 2).

### 4.4 Rollout truncation (author's decision)

- Imagined rollouts branch from dataset latents and run up to a maximum horizon `H_max`
  **(my call: small, MOPO/COMBO-scale, e.g. ≤5; builder tunes once globally)**.
- A rollout **stops at the first step k that fails either check**: the calibrated
  predicted k-step error `ê_k` is above threshold, *or* the step is outside support.
- The Q-target bootstraps from the last step that passed. In effect, every rollout gets
  its own adaptive horizon.

### 4.5 Q-learning **(my call)**

- Offline actor–critic with twin `Q(z, a)` critics on world-model latents, trained on a
  mix of real latent transitions and truncated imagined transitions (MBPO/COMBO-style
  mixing). Actor regularization (e.g. a BC term) is the builder's choice, but it must be
  identical between the method and its ablated base.

### 4.6 Positioning against close prior work

- **M2AC, MOPO-style adaptive horizons:** closest neighbors. The claimed difference is
  the **stopping signal**: calibrated *Bellman-target* error (+ support) instead of
  next-state ensemble disagreement.
- **Value-equivalence / VAML / MuZero:** this work keeps a predictive model and adds a
  ranking objective plus explicit gating; it doesn't replace the model with a
  value-equivalent one.
- **Offline DreamerV2 (V-D4RL), LOMPO, COMBO, MOPO, RAMBO:** baselines/related methods
  using uncertainty penalties.

---

## 5. Evaluation

### 5.1 Benchmark **(my call, accepted)**

- **V-D4RL**, DeepMind Control from 64×64 pixels.
- Tasks: `walker_walk`, `cheetah_run`.
- Datasets: `mixed`, `medium`, `medium_expert` (where offline shift matters most).
- 6 settings × 3 seeds = **18 main runs**.

### 5.2 Baselines

- **Published V-D4RL numbers** (not re-run): BC, DrQ+BC, CQL, LOMPO, Offline DreamerV2.
- **Re-run in our codebase:** the method's own base with **all new pieces off** (no
  ranking loss, no calibrated estimator, no support check, fixed horizon). This is the
  apples-to-apples comparison. **(my call)** Run it on all 6 settings × 3 seeds. It needs
  its own Phase 1 (no ranking loss), and that Phase 1 artifact is reused for ablation 2.
- **Win bar (author's decision):** clearly beat our own ablated base, **and** match or
  beat the best published V-D4RL baseline in **at least 4 of 6 settings**. Use V-D4RL's
  evaluation protocol (training-step budget, number of eval episodes, normalization) so
  the comparison with published numbers holds.
- Consequence for the builder: the base must be strong before the pilot. DrQ+BC trains
  its encoder end to end with augmentation and is strong on `medium_expert`. A Phase 3
  critic on frozen latents with no augmentation may start behind it. Closing that gap
  (augmentation in Phase 1, a fine-tunable encoder head, etc.) is the builder's call, but
  any such choice must be shared by the base and the method.

### 5.3 Ablations (one setting, 3 seeds each)

Ablations reuse the Phase-0/1 artifacts wherever only Phase 2–3 changes.

1. **Stopping signal** (the key ablation): calibrated Bellman error vs. next-state
   ensemble disagreement vs. pixel prediction error vs. fixed horizon.
   Fairness rules **(my call)**:
   - The ensemble arm uses an **ensemble of dynamics heads on the frozen Phase-1
     latents**, not an ensemble of full RSSMs, so Phase 1 is still trained once.
   - The support check stays **on** in every arm. Only the error signal changes.
   - Thresholds for every arm are set so that the **average imagined rollout length is
     matched**. Arms differ in *which* rollouts they cut, not in *how much* they cut.
2. No ranking loss (requires a Phase-1 retrain).
3. No support check.
4. No calibration (raw predicted error).

The ablation setting is the builder's call; pick one where the base clearly fails.

### 5.4 Diagnostic study

- **Outcome ("policy failure"), author's decision:** the **value overestimation gap** =
  mean `Q(z₀, π(z₀))` at start states − true Monte-Carlo return of `π` from those states,
  measured in the simulator.
- **Gap computation (my calls):**
  - `z₀` comes from the **environment's reset distribution**. V-D4RL stores pixels, not
    physics state, so the sim can't be reset to arbitrary dataset states. This belief is
    unverified; check it when loading the data.
  - `Q` is the min over the twin critics, the same one used for targets.
  - The MC return is discounted with the same γ over the full 1000-step episode.
  - Use ~10 episodes per checkpoint.
- **Population:** checkpoints saved during all main, base, and ablation runs, about 10
  per run **(my call)**. Checkpoint saving is built **from day one** so the pilot already
  produces diagnostic data. Training adds no compute for this, but the simulator
  rollouts do cost CPU time, which runs on cheap CPU instances and counts toward the
  $500.
- **Metrics per checkpoint**, each computed two ways **(my call)**:
  - *Oracle-access*: on real transitions collected by rolling the checkpoint's policy in
    the simulator (the true shifted distribution).
  - *Deployable*: using only the dataset and the model's own imagined rollouts (what a
    practitioner could compute).
  - Metrics: (i) pixel next-observation error, (ii) latent next-state error, (iii)
    Bellman-target error (measured), (iv) the method's own calibrated predicted error.
- **Analysis:** Spearman rank correlation of each metric with the overestimation gap,
  with bootstrap CIs, pooled and within each setting.
- **Fujimoto et al. 2022 section** (required): *Why Should I Trust You, Bellman?* argues
  that Bellman error is a poor proxy for value error. The paper must state precisely how
  our quantity differs. Ours is the *model-induced* target error with `V` held fixed, not
  the TD residual of `Q`. Then test whether their failure modes show up here.

### 5.5 Kill point (accepted)

After ~5 weeks, run a **pilot on one setting**. If the calibrated Bellman stopping signal
does not beat next-state disagreement there, switch to the negative-result write-up
(§1 Fallback) instead of spending the rest of the budget on full runs.

Concrete rule **(my call)**:
- **Pilot:** one setting, 3 seeds, three arms: the base, next-state-disagreement stopping
  (matched rollout length), and ours. Evaluate with the V-D4RL protocol.
- **Continue** if ours beats next-state disagreement on mean normalized return by more
  than one across-seed standard deviation, **or** if the pilot checkpoints show Bellman
  error rank-correlating clearly more strongly with the overestimation gap.
- **Mixed result** (ours wins on returns but not on the diagnostic, or the reverse):
  continue, and flag it as the first risk to recheck after the main runs.
- **Pivot** if neither holds. The negative-result paper's diagnostic then uses the pilot
  checkpoints plus one more setting (same three arms, 3 seeds), paid from the ~$150
  reserve.

---

## 6. Rough schedule **(my call)**

| When | What |
|------|------|
| Weeks 1–3 (late Oct–mid Nov) | JAX infra; V-D4RL loading; Phases 0–1 on one setting; reproduce a reasonable ablated-base number. Debug locally on tiny/state-based tasks first. |
| Weeks 4–5 (to ~late Nov) | Phases 2–3; pilot vs. next-state-disagreement stopping. **Kill point.** |
| Dec–Feb | 18 main runs + ablations; checkpoint saving for the diagnostic. |
| Mar | Diagnostic study; Fujimoto analysis. |
| Apr–mid May | Writing, figures, any rerun gaps. |

Track spend per run from the first cloud job; stop and re-scope if projected total
exceeds $500.

---

## 7. Left to the builder

- Choice of JAX libraries (Flax/Equinox, Optax, kNN implementation) and starting
  reference code (e.g. porting from V-D4RL's Offline DV2 or DreamerV3-JAX).
- Network sizes, loss weights, k for kNN, quantile thresholds, `H_max`, refit schedule.
  All of these are tuned once and shared across settings.
- Teacher critic algorithm (IQL vs. CQL) and the exact pairwise loss form.
- Candidate-action sampling scheme for the ranking loss.
- Calibration procedure (conformal vs. temperature scaling).
- Cloud provider and job orchestration.
- Seeds, logging, and checkpoint cadence (frequent enough to give the diagnostic a
  varied population).
