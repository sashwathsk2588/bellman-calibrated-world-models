# Cheetah flips in the R14 pilot (cheetah_run/medium): local findings

Context: R14 pilot (commit 63f3b10). In both arms, episodes are bimodal: unflipped ~50-52, flipped 4-20. Flip rate rises late: on the s0 re-eval from 125k, ensemble 21%, ours 13%. All work here was local: the HF mirror of the dataset plus the dm_control simulator. No GPU was used, and no pilot checkpoint survives, so nothing here replays the trained agent.

Reproducing: the scripts are in `2026-11-12-cheetah-flips/` next to this file. `dataset_rewards.py DIR` covers §1. `sim_absorbing.py DIR` covers §2 and uses seed 0, with dataset actions taken from the first 20 episodes. Both take a directory of the HF mirror's `main/cheetah_run/medium/64px` npz files. The local copy was deleted after the analysis, so it has to be re-downloaded (98 MB). Known caveat: the §2 numbers came from a `sim_absorbing.py` that drew each 250-step "data" slice from the 20 episodes' actions concatenated, so about half the slices crossed an episode boundary, where the actions jump at a reset. The script now draws each slice within one episode. That fix is in code only and has not been rerun, so the §2 table still reflects the old draw. The RNG stream also changed, so a rerun will not reproduce those exact numbers. At n = 10 this changes no stated conclusion.

## 1. Does the dataset contain flipped or stuck states? Almost none, and none that recover.

HF mirror `conglu/vd4rl`, `main/cheetah_run/medium/64px`: 100 of 200 episodes, 500 agent steps each.

- Returns: mean 524, sd 29; 5th percentile 491, max 578. A single episode is the outlier, at 325.
- The minimum 50-step mean reward per episode is ≥ 0.49 in **99 of 100** episodes.
- One episode (`20220108T052253-a5be129b…`) gets stuck. From step ~330 the cheetah rears up onto its hind end, torso near vertical, and stays there to step 500. Its reward per 50-step block falls 1.25 → 0.89 → 0.26 → 0.01 → 0.01 → 0.02, with no recovery.
- The rear-up is visible from step ~340, and 157 of its 20-step reward windows have a mean below 0.1. That makes ~160-170 stuck transitions out of 50,000 (~0.3%), all from one episode, and **the data never shows a recovery**. BC has nothing to learn recovery from.
- Scope: only the 100-episode HF half of the 200-episode dataset was inspected. The other half has not been seen.

## 2. Is a flip absorbing? Yes, under any data-like action.

dm_control `cheetah/run` with action repeat 2: 10 trials per cell, 250 agent steps each. "data" means a random contiguous slice of logged dataset actions replayed open-loop; "random" means uniform actions in [-1, 1]. "Upright at end" means the median torso `zz` over the last 50 steps is > 0.5.

| Start pose | Actions | Upright at end | Tail reward / step |
|---|---|---|---|
| upright | data | 80% | 0.42 |
| upright | random | 100% | 0.02 |
| rear-vertical (`rooty` = -1.5, zz ≈ 0.07) | data | 10% | 0.07 |
| rear-vertical | random | 0% | 0.02 |
| on back (`rooty` = π) | data | 0% | 0.05 |
| on back | random | 0% | 0.02 |

- On its back, the cheetah never recovers.
- The rear-vertical pose (the dataset's stuck pose) usually topples onto its back (tail zz -0.75).
- Starting upright, logged actions replayed open-loop (so out of phase with the state) left the cheetah not upright at the end in 2 of 10 trials (95% CI ~3-56%). Random actions did so in 0 of 10. The difference is not significant at n = 10 (Fisher exact p ≈ 0.47). "Not upright" also counts rear-vertical, not only on-back. This is suggestive, not established: coordinated gait actions at the wrong phase may be what topples the cheetah.

## 3. Reading

The behaviour policy got stuck in 1 of 100 episodes. The agent flips in 13-21% of late episodes, 13-21× the data rate. The problem is entering the flip, not failing to leave it: a flip is absorbing for any policy that imitates this data.

Section 2's open-loop result suggests an entry mechanism, though at n = 10 it is weak evidence: logged actions applied out of phase with the gait can topple the cheetah. This is the classic BC compounding-error picture. The actor's actions drift from the data on states its filter sees differently (R14: BC error 0.004 on training latents, 0.06-0.07 through the eval filter). That puts the gait out of phase, and the cheetah rears and flips. A late *rise* in flip rate in both arms fits growing actor overfitting: R14's pure BC on `agent_feat` went 47.5 → 40.7 from 10k to 50k steps. It does not fit a stopping-signal effect.

**Update 2026-11-15:** run A (§6) has since tested question 2 directly on the s0 world model. The flip rate rises with BC steps in the predicted direction, but not significantly at one seed and 30 episodes. The paragraph and the confidence line below are the pre-run state. The "medium" confidence on actor overfitting is unchanged by run A, whose evidence on it is in the right direction but not significant.

**Not verified.** Question 2 (late flips as OOD drift from actor overfitting) is **untested**. A faithful test needs `agent_feat` latents from a trained world model. The only surviving one is on the Runpod volume, and a CPU world model at `Config.tiny()` sizes would not stand in for it. The overfitting link rests on R14's 10k/50k BC numbers and on the flip mechanism above.

Confidence: **high** that flips are absorbing, and that recoveries are absent from the 100-episode half inspected (flips there are near-absent too). **Medium** that the late rise is actor overfitting / OOD drift.

## 4. Candidate fixes

1. **Feature-noise augmentation on the actor's input (implemented behind `Config.actor_feat_noise`, default 0.0 = off).** Train the actor on `agent_feat + N(0, σ²)`. The policy is then smooth over the latent neighbourhood the eval filter actually visits.
   - **Result (run A, §6):** isotropic σ ∈ {0.1, 0.3} in pure BC made flips far *more* frequent, so it is rejected at one seed. A per-block-scaled variant is untested.
   - As implemented (`bcwm/agent/td3bc.py`, `actor_input`), the noisy features feed the actor in the whole actor loss, both the BC and the Q term. The critic scores `Q_1(f, π(f + ε))` at the clean `f`. The critic loss, TD target, rollout, recalibration and evaluation all see clean features. σ = 0 is pinned bit-identical to the pre-flag step (`tests/test_td3bc.py`).
   - This is not a fresh posterior draw per batch. That variant would mean training on sampled one-hot codes again, which R14 measured as the worst option (10.3 / 16.1).
   - This targets R14's measured gap: train BC error 0.004 vs eval-filter error 0.06, and "the actor has memorised one fixed draw per frame".
   - It needs one new `Config` field in the `agent` group, e.g. `actor_feat_noise`. That changes only the `agent` hash, `config_stamp`, and `run_id`, which embeds the agent hash (`pipeline/run.py`), so new runs get new directories. `cache_keys()` never uses the agent hash, so teacher, world model, support, calibration and ensemble caches stay valid. Every existing agent run becomes stale.
   - `Config.tiny()` must keep the same value, since tiny may not change algorithmic choices.
2. **Actor early stop / regularisation.** Freeze the actor (or decay `agent_lr` to 0 for the actor only) after a fixed step count chosen from the BC-on-frozen-latents curve, or add weight decay.
   - Cheaper to reason about, but the stopping step is a tuned hyperparameter, so it needs its own ruling.
   - It is likewise an `agent`-group field, with the same cache impact as fix 1.
   - **Implemented as R15** (held-out BC mse with patience, not a fixed step). On the BC-only curve, its replay freezes at 7.5k BC updates and restores the 2.5k actor (§7).
   - **In the full agent (G2, §8):** `ours` froze at agent step 15k as predicted; that one fixed actor had 2-3/30 flips (rows' rule) and scores 50.6-53.2 at four eval seeds, but frozen that early, `ours` ≈ BC.
3. **Not a fix, but needed either way: an eval-side flip metric.** impl-b is adding it (`bcwm/eval/flips.py`, torso `zz`).
   - With a 10-episode final eval and an absorbing 13-21% failure mode, the final score is noise-dominated. Report the flip rate and the unflipped mean alongside the return.
   - Note that the dataset's stuck pose is near-vertical (zz ≈ 0.07 at `rooty` = -1.5), so a `zz < 0` rule can label a cheetah stuck on its haunches as unflipped.

## 5. Cost to validate (GPU)

- **Cheapest (recommended first): BC on frozen latents, the R14 experiment extended.**
  - Use the s0 world model from the Runpod volume (if it survived).
  - Cross {no noise, σ ∈ {0.1, 0.3}} × checkpoints {10k, 25k, 50k, 100k}, each with a 30-episode eval and the flip metric.
  - Estimate: under 1 GPU-hour, about $0.6 at $0.57/h. If the world model is gone, add ~$2.4 to retrain it.
  - This tests question 2 directly: does the flip rate rise with BC steps, and does noise flatten it?
  - Script: `scripts/bc_frozen_latents.py --task cheetah_run --dataset medium --seed 0 --data-root /data/vd4rl --cache-root /cache --csv runs/bc_noise/s0.csv --feat-noise 0 0.1 0.3 --steps 10000 25000 50000 100000 --eval-episodes 30 --save-dir runs/bc_noise/s0 --ledger runs/ledger.csv`. It loads the cached `ours` world model and never builds one.
- **Full confirmation:** one TD3+BC `ensemble` arm with the fix, 1 seed, at ~$2.4 (≈ 4.2 h at $0.57/h). 3 seeds for a real comparison cost ~$7.
- **Budget:** the billing read on 2026-11-12 (not live) showed $15.94 of the $20 limit spent, leaving ~$4.06. Network-volume storage takes ~$0.23 of that per day.
  - If the world model survived: cheapest + full ≈ $3.0, which fits.
  - If the world model has to be retrained: cheapest ($3.0) + full ($2.4) does not fit.
  - 3 seeds (~$7) does not fit either way.
  - Superseded: a live billing read on 2026-11-14 showed $22.87 already spent (the 11-12 read lagged). The user raised the cap to $25 for run A only. Run A then cost ~$0.40 (§6). The full-confirmation run is not budgeted.

## 6. Results: run A, BC on frozen latents (2026-11-15)

Run on Runpod pod `drh7yrlcrxbnyx` (RTX 4090, Secure Cloud, EU-RO-1, $0.89/h), code at `gpu-run-2` @ `4a6db1c`. The cached s0 `ours` world model was used (`cheetah_run-medium-s0-28acc9e2d3-0688a586ef-v35913f`): 80,000 train / 9,000 held-out transitions. The script's run time was 0.217 h. The pod ran ~27 min including setup, ~$0.40. The §5 command was used, with outputs written to the network volume. The CSV, feature scales and logs were copied to `runs/bc_noise/` (`s0.csv`, `s0.scales.json`, `s0.log`). The per-episode zz traces and checkpoints (88 MB) exist only on the volume, at `/workspace/runs/bc_noise/s0`.

A first attempt crashed at the first eval (`mujoco.FatalError`: no OpenGL context). The pod's `MUJOCO_GL=egl` env var does not reach SSH sessions, so the run script must export it. That attempt is the 0.005 h ledger row and `s0.fail1.log`.

The flip rule is the one the script used at the time: flipped = median torso zz < 0.5 over the last 50 steps. "On back" = tail median < 0. There are 30 eval episodes per cell, and 1 seed. The script has since been rewired onto the shared `bcwm.eval.flips` rule (median torso zz < 0.3 over the last 100 entries), so re-running it reports different flip columns on the same episodes: the rates in this section are the 0.5 / 50-step rule's. The scores and BC errors do not depend on the flip rule and are unaffected.

| σ | BC steps | Score | Flip rate | On back | Unflipped score (n) | Flipped score | Train BC mse | Held-out BC mse |
|---|---|---|---|---|---|---|---|---|
| 0 | 10k | 50.0 | 0.07 | 0.07 | 51.2 (28) | 34.0 | 0.0212 | 0.0482 |
| 0 | 25k | 47.0 | 0.17 | 0.17 | 51.2 (25) | 25.8 | 0.0111 | 0.0588 |
| 0 | 50k | 41.8 | 0.20 | 0.13 | 47.3 (24) | 20.0 | 0.0067 | 0.0660 |
| 0 | 100k | 42.2 | 0.23 | 0.13 | 48.2 (23) | 22.3 | 0.0041 | 0.0722 |
| 0.1 | 10k | 41.9 | 0.47 | 0.47 | 50.9 (16) | 31.7 | 0.0293 | 0.0414 |
| 0.1 | 25k | 39.1 | 0.53 | 0.47 | 49.4 (14) | 30.0 | 0.0217 | 0.0430 |
| 0.1 | 50k | 31.5 | 0.70 | 0.70 | 48.7 (9) | 24.1 | 0.0164 | 0.0460 |
| 0.1 | 100k | 30.0 | 0.63 | 0.60 | 44.1 (11) | 21.9 | 0.0123 | 0.0482 |
| 0.3 | 10k | 18.1 | 0.97 | 0.97 | 40.7 (1) | 17.3 | 0.0373 | 0.0424 |
| 0.3 | 25k | 16.0 | 0.87 | 0.87 | 33.2 (4) | 13.3 | 0.0339 | 0.0413 |
| 0.3 | 50k | 16.6 | 0.93 | 0.93 | 28.3 (2) | 15.8 | 0.0313 | 0.0411 |
| 0.3 | 100k | 19.4 | 1.00 | 1.00 | — (0) | 19.4 | 0.0283 | 0.0421 |

Reading:

- **Question 2 (does the flip rate rise with BC steps?): yes in direction, not significant.**
  - At σ = 0, the flip rate goes 0.07 → 0.17 → 0.20 → 0.23, while train mse falls 5× and held-out mse rises 1.5×, the overfitting signature.
  - The score falls 50.0 → 42.2. This reproduces R14's pure-BC drop (47.5 → 40.7, 10k → 50k).
  - But 2/30 vs 7/30 (10k vs 100k) gives Fisher p ≈ 0.15. The 95% CIs are 1-22% and 10-42%.
  - Supportive, one seed. Not established.
- **Unflipped episodes degrade a little too.** At σ = 0 they score ~51 through 25k, then 47-48. So late BC costs some gait quality beyond the flips. Most of the score drop is still flips (σ = 0, 100k: 7 flipped episodes at ~22 vs ~48).
- **Not every flip is onto the back.** At σ = 0, 50k and 100k, the on-back rate (0.13) is below the flip rate (0.20, 0.23). Some flips there are therefore the rear-vertical pose, which the zz < 0.5 rule is meant to catch and a zz < 0 rule would miss.
- **Isotropic feature noise makes flips much worse, at both sizes and every step count.**
  - At 10k, the flip rate is 0.07 (σ 0) vs 0.47 (σ 0.1), Fisher p ≈ 0.001. At σ 0.3 it is 0.87-1.00.
  - Noise lowers held-out BC mse (0.048 → 0.041 at 10k) while raising flips. So held-out BC mse on clean logged latents does not predict flips across σ. It only tracks them within σ = 0.
- **Why the noise likely backfired: it swamps the probability block.**
  - `actor_feat_noise` is one isotropic σ over both blocks of `agent_feat`. Per `s0.scales.json`, the per-column std is 0.294 for deter but 0.0223 for the class probabilities. The re-encode jitter RMS is 0.035 (deter) and 0.0146 (probs).
  - So σ = 0.1 is 0.34× the deter std but **4.5×** the probs std. σ = 0.3 is ~13.5× the probs std.
  - The trained actor therefore sees probabilities that are mostly noise. At eval it gets clean ones, a train/eval mismatch of the noise's own making.
  - The policy is still sound when the cheetah stays upright: at σ 0.1 the unflipped score stays 44-51. Its failure is entering flips.
  - This is an interpretation, not a tested mechanism.
- **Consequences for §4.**
  - Fix 1 as implemented (isotropic σ ∈ {0.1, 0.3}) is rejected at one seed. All 8 noisy cells are worse than σ = 0 at the same step.
  - Still open: a per-block-scaled σ (e.g. a multiple of each block's column std, or noise on deter only). That would need a `Config`/`actor_input` change and its own ruling. And σ well below 0.1 isotropic.
  - Fix 2 (actor early stop) is consistent with the σ = 0 curve. The best flip rate and score are at the earliest checkpoint, 10k. But 10k is only the earliest point measured; the true optimum may be earlier.
  - The full-confirmation TD3+BC run (§5) was conditioned on fix 1 helping, so it should not run as written.
- **Not done.** No second seed. Episodes were not re-scored on the `bcwm.eval.flips` rule, though the saved traces allow it without a rerun. The within-σ = 0 trend is the only overfitting evidence, and it is one seed.
- **Followed up in §7 (G1).** A held-out curve below 10k, plus the R15 early-stop replay on it.

## 7. Results: G1, held-out curve below 10k and the R15 replay (2026-11-15)

G1 of `docs/superpowers/plans/2026-11-15-actor-early-stop.md`. The question: does the held-out BC mse minimum line up with the flip rate below 10k BC updates, and where would R15's early-stop rule freeze on that curve?

**Setup and cost (as reported by the lead; not checkable locally).** Pod `danan94g4uz5db` (RTX 4090, Secure Cloud, EU-RO-1, $0.89/h), created 22:42:27Z and deleted 22:51:29Z (~9 min, ~$0.13). Code at `gpu-run-2` @ `4737e04` (bundle SHA-256 `bf97e20d…29a16d`). The command was run A's (§6), with `--feat-noise 0 --steps 1000 2500 5000 10000 20000 --eval-episodes 30 --held-every 500`. The billing read before launch put spend at $23.50, so ~$23.64 of the $25 cap.

The log (`runs/bc_g1/s0.log`) confirms commit `4737e049…`, jax 0.10.2 on a CUDA device, the same cached s0 `ours` world model as run A (`cheetah_run-medium-s0-28acc9e2d3-0688a586ef-v35913f`, 80,000 train / 9,000 held-out transitions), and a script wall clock of 0.092 h. The CSV, curve, feature scales and log were copied to `runs/bc_g1/` (`s0.csv`, `s0.curve.csv`, `s0.scales.json`, `s0.log`). The checkpoints and zz traces (38 MB) exist only on the volume, at `/workspace/runs/bc_g1/s0` (trace path verified by listing the volume from a CPU pod on 2026-11-27, which showed 5 `zz_sigma0_*.npz` at `bc_g1/s0` with mtimes Nov 15 22:46–22:50, not inferred from a script invocation; this line earlier gave the parent, `/workspace/runs/bc_g1`, which holds no `.npz`).

The flip rule is §6's: tail-median torso zz < 0.5 over the last 50 steps — the rule the script used at the time, since replaced by the shared `bcwm.eval.flips` rule (see §6). There are 30 eval episodes per cell, 1 seed, and σ = 0 only.

| BC steps | Score | Flip rate | On back | Unflipped score (n) | Flipped score | Train BC mse | Held-out BC mse |
|---|---|---|---|---|---|---|---|
| 1k | 39.8 | 0.43 (13/30) | 0.43 | 47.2 (17) | 30.2 | 0.0403 | 0.0453 |
| 2.5k | 49.4 | 0.03 (1/30) | 0.00 | 49.5 (29) | 47.9 | 0.0336 | 0.0432 |
| 5k | 50.4 | 0.00 | 0.00 | 50.4 (30) | — | 0.0286 | 0.0440 |
| 10k | 51.7 | 0.00 | 0.00 | 51.7 (30) | — | 0.0212 | 0.0482 |
| 20k | 49.5 | 0.07 (2/30) | 0.07 | 51.2 (28) | 25.6 | 0.0132 | 0.0560 |

**Held-out curve** (`s0.curve.csv`, 48 points every 500 updates plus the R15 check points). Train mse falls near-monotonically, 0.0444 → 0.0132, with small upticks at 3,750, 8,750, 12,000 and 18,000-19,000. Held-out mse falls to its minimum, **0.0428 at 2k**, stays flat to ~3k (0.0432 at 2.5k, 0.0432 at 3k), then rises roughly monotonically to **0.0560 at 20k**.

| BC steps | 500 | 1k | 2k | 3k | 4k | 6k | 8k | 10k | 12k | 15k | 20k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Held-out mse | 0.0477 | 0.0453 | **0.0428** | 0.0432 | 0.0443 | 0.0450 | 0.0469 | 0.0482 | 0.0514 | 0.0532 | 0.0560 |

**R15 replay.** One BC update ≈ one actor update = 2 agent steps (`policy_delay`), so R15's check every 2,500 agent steps is every 1,250 BC updates. The replay uses patience 4 and a 1% min gain, through `td3bc.actor_es_update`. The check points and their held-out mse:

| Check | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| BC step | 1,250 | 2,500 | 3,750 | 5,000 | 6,250 | 7,500 |
| Held-out mse | 0.04428 | 0.04320 | 0.04381 | 0.04405 | 0.04493 | 0.04677 |
| Rule | reference | −2.4% vs ref: reset, best | fail 1 | fail 2 | fail 3 | fail 4 → **freeze** |

It freezes at BC step 7,500 (~agent step 15,000, check 6) and restores the 2.5k actor (held-out mse 0.0432), matching the script's logged summary. The true curve minimum (2k, 0.0428) is not a check point. The restored 2.5k point is within 1.1% of it.

**Eval sensitivity: near-identical actors, same eval seed, different flip counts.** G1's 10k actor and run A's σ = 0 10k actor come from the same training by construction. `run_sigma` keys init and batches as `fold_in(PRNGKey(seed), 7919)` and `fold_in(k_loop, i)` in both `4a6db1c` (run A) and `4737e04` (G1). The BC step, the actor net and `init_train_state` did not change between the two commits, and both evaluate with the same paired eval seed (`seed * 1000 + 999`), so both start from the same initial states and use the same filter keys.

Their BC errors agree to 4-5 significant digits (train 0.021170 vs 0.021169, relative difference 3.6e-5; held-out 0.048222 vs 0.048230, 1.6e-4) but are not bit-identical. That is presumably GPU float nondeterminism across runs; the cause was not isolated. Yet G1's actor flipped 0/30 (score 51.7) and run A's 2/30 (50.0); Fisher exact p = 0.49 (0.4915). So a perturbation far below anything training controls moves the flip count by ~2/30, and flip-rate differences of that size are noise at 30 episodes. It is not "different eval randomness": the eval randomness was the same. Presumably the dynamics amplify tiny action differences into different episodes; that mechanism is untested.

Reading:

- **The low-flip window starts at the held-out minimum and extends past it.** Flips are frequent at 1k (13/30, underfit) and near zero from 2.5k to 10k (1, 0, 0 of 30). That window starts at the held-out minimum (2-3k) and extends well past it while held-out mse rises ~13% (0.0428 → 0.0482 at 10k). Flips reappear only by 20k (2/30), at ~30% above the minimum. So the curve does not show that the minimum marks where flips stop; on this curve, flips return only after a substantial rise. With run A's 25k-100k cells (§6: 5-7/30 flips as held-out mse reaches 0.059-0.072), that is one consistent within-σ = 0 picture: a held-out-mse valley with a low-flip window, at one seed.
- **R15 picks a point inside the good window and does not stop too early.** Its freeze at BC 7.5k is conservative: it restores an actor from the start of the window (2.5k), not from the window's end. It restores the 2.5k actor (1/30 flips, 49.4; that one flip is not on its back and scores 47.9). It does not keep the 1k actor (13/30). The best score here is 10k (51.7), which is past the restored point but differs from 2.5k by ~2 points at 0-1 flips, within the noise shown above.
- **Caveats.** This is BC only, not TD3+BC: the agent's actor also carries the Q term, so its held-out curve and freeze step will differ. As the plan says, the replayed freeze step is an estimate for choosing patience and the interval, not the agent's own freeze step. One seed; 30 episodes (and ±2/30 is noise, above); σ = 0 only. The flip rule is §6's, not `bcwm.eval.flips`'.
- **Followed up in §8 (G2).** The full `ours` agent with R15 early stopping on.

## 8. Results: G2, the `ours` arm with actor early stopping (2026-11-16)

G2 of `docs/superpowers/plans/2026-11-15-actor-early-stop.md`. The question: with R15 on (patience 4), does the TD3+BC `ours` agent freeze early, and does that remove the late flip rise?

**Setup and cost (as reported by the lead; not checkable locally).** Pod `y2ifobyoat0cuy`: A100 SXM 80 GB, Secure Cloud, EU-RO-1, $2.19/h. No RTX 4090 was available, and a retry loop got the A100 on its first try. Created 23:32:00Z, deleted 00:26:18Z (~54 min, ~$1.98). Total spend ~$25.6 of the $26 cap. Code `gpu-run-2` @ `4737e04` (bundle `bf97e20d…`). Command:

    scripts/run_arm.py --arm ours --task cheetah_run --dataset medium --seed 0 --data-root /data/vd4rl \
        --cache-root /cache --out /workspace/runs/g2/ours-s0 --ledger /workspace/runs/ledger.csv \
        --override actor_es_patience=4 --override agent_steps=100000 --override eval_episodes=30

The checkpoints (54 MB) exist only on the volume.

**Checked locally** (`runs/g2/`: `summary.json`, `g2.log`, `ours-s0/metrics.jsonl`, `flips.json`, `flips.md`):
- The log has commit `4737e049…` and jax 0.10.2 on a CUDA device.
- Every row's `config_stamp` starts with agent hash `7213a3d0eb`.
- `gpu_hours_by_phase`: world model 2.8e-5 h (~0.1 s), so the cached world model was loaded, not trained; support 0.0048 h (~17 s); agent 0.845 h.
- The launcher's override warning ("new cache keys, so this run is NOT comparable with default-size runs") is its generic message. The overridden fields are `agent`- and `eval`-group, which `cache_keys()` does not use (R15), so no cache key changed. Whether the support index was loaded or rebuilt in those 17 s is not logged.
- Eval: 30 episodes per checkpoint (`n_eval_episodes`). The flip rule is `bcwm.eval.flips`' (`flip_rule`: torso zz median < 0.3 over the last 100 steps; `flip_source` torso). That is **not** §6/§7's rule (< 0.5 over the last 50), so G2's flip counts are not directly comparable with run A or G1.

| Agent step | Score | Flips | Gap | `actor_frozen_at` | `actor_held_bc_mse` | `mean_len` | `zero_len_frac` |
|---|---|---|---|---|---|---|---|
| 25k | 52.4 | 2/30 | -23.07 | 15,000 | 0.04316 | 4.47 | 0.020 |
| 50k | 53.2 | 2/30 | -0.78 | 15,000 | 0.04316 | 4.50 | 0.018 |
| 75k | 52.4 | 3/30 | 0.47 | 15,000 | 0.04316 | 3.31 | 0.128 |
| 100k | 50.6 | 3/30 | -0.13 | 15,000 | 0.04316 | 2.52 | 0.200 |

**All four rows evaluate one fixed actor.** `actor_held_bc_mse` is bit-identical at every checkpoint (0.0431557260453701), and evaluation acts with the actor and the frozen world model only (`_filter_and_act`: the critic enters only the gap). So every row is the same 15k actor, under eval seeds `seed * 1000 + step // ckpt_every` = 1, 2, 3, 4. The 50.6-53.2 score spread and the 2 vs 3 flips are therefore eval-seed noise of one policy. That reinforces §7's point that ±2/30 is noise. The mean score is 52.2, and `final_score` is 50.63. The rows have no unflipped-score column, so the unflipped score is not available. The 25k gap (-23.1) is the young critic's. `ens_disagreement` is null in every row, as expected: `ours` has no ensemble.

**Verdict against the pre-registered criteria** (the author's, set before launch):

| Criterion | Threshold | G2 | Met? |
|---|---|---|---|
| works: freeze step | ≤ 50k agent steps | 15k | yes |
| works: flips of the frozen actor | ≤ 3/30 at every checkpoint | 2, 2, 3, 3 | yes (at the limit at 75k and 100k) |
| works: score | ≥ 48 | 52.4, 53.2, 52.4, 50.6 | yes |
| fails: no freeze | by 100k | froze at 15k | no |
| fails: flips once frozen | ≥ 5/30 | max 3/30 | no |
| masking: "ours ≈ BC" | freeze ≤ 25k | 15k | **holds** |

**Result: works under the rows' flip rule (at the 3/30 limit at 75k/100k; not re-scored on §6's rule), and the masking case holds.** The criteria do not name a flip rule. The counts above use the rows' `bcwm.eval.flips` rule (median zz < 0.3 over the last 100 steps). The flip criterion sits exactly at its 3/30 limit at 75k and 100k, so §6's rule (< 0.5 over the last 50), which also counts the rear-vertical pose, could change the verdict. `run_arm` does not save per-episode zz traces, so re-scoring would need a checkpoint replay (`scripts/diag_flips.py` against the checkpoints on the volume). That was not done.

**Pooled flip rate.** 10/120 = 8.3%, 95% Clopper-Pearson CI 4.1-14.8%. That is 120 episodes of one policy under 4 eval seeds; the CI does not cover training-seed or GPU variation. The R14 pilot's late figure (as recorded from the R14 pilot; raw rows lost) is ours 13% (ensemble 21%) on the s0 re-eval from 125k, at 30 episodes per checkpoint. Its exact counts are not recorded, and its flip rule predates `bcwm.eval.flips`, so the two are **not comparable precisely** and no p-value is given. In direction, G2's 8.3% is lower, but the R14 rate falls inside a CI this wide.

**Freeze step matches the G1 replay.** The log says "actor early stop at step 15000: restoring the best actor (held-out BC mse 0.04316)". G1's BC-only replay (§7) froze at BC 7.5k ≈ agent 15k and restored a held-out mse of 0.0432 (BC 2.5k). The two mse values differ by 0.1% (0.043156 vs 0.043204). The step of the restored actor itself is not logged, only `frozen_at` and the best mse. So the restored actor matching G1's 2.5k point is inferred from the mse, not shown. Taken together, this suggests the Q term barely moves the actor's held-out curve over the first 15k agent steps here: the TD3+BC actor's early held-out curve tracks pure BC's. One seed, one pair of runs.

**Rollouts shorten after the freeze.** `mean_len` stays at 4.5 through 50k, then falls to 3.3 (75k) and 2.5 (100k). `zero_len_frac` goes 0.02 → 0.13 → 0.20. The critic and the recalibration keep running while the actor is fixed, so the gate is refit on a critic still fitting a fixed policy. The gate threshold actually *rose* at the refit between 50k and 75k (`agent_err_threshold` 1.97 → 2.81), yet rollouts got shorter, so the calibrated bound grew faster than the threshold. Why it grew (e.g. the Bellman error of a critic moving under a fixed actor) is not diagnosed here.

**`diag_win` is uninformative.** `flips.md` reports `diag_win` False and ρ diff 0.80 (row-bootstrap CI [0.00, 2.00]), from 4 rows of 1 run. The run-clustered CI is undefined with one run. Four rows of one fixed policy (only the critic-side columns move) cannot test the pre-registered statistic either way.

Reading:

- **The frozen 15k actor flips at 8.3% (4.1-14.8%), scoring 50.6-53.2 (mean 52.2).** No same-seed, same-GPU unfrozen control was run, so this does not show that early stopping removed a late flip rise in this agent. For reference (as recorded from the R14 pilot; raw rows lost): `ours` scored 44.4 final on s0 (48.5 / 38.0 on s1 / s2). The late mean over 125k-250k checkpoints was 48.0 for `ours`, pooled over the 3 seeds with 10-episode evals. Those figures come from different evals, runs and possibly flip rules, so they are context, not a measured improvement.
- **But it makes `ours` ≈ BC.** The actor froze at 15k on a near-BC actor (R14: the actor is effectively BC), so for 85% of training the deployed policy is a fixed early BC policy. The critic, gate and rollouts no longer shape the actor. This run therefore says **nothing about the method's own contribution**. It shows only that a frozen early-BC actor does not flip much.
- **Next step:** a per-arm comparison under the same early stop (e.g. `base`, `ensemble`, `ours`, at matched seeds), reporting `actor_frozen_at` per arm. Whether "all arms freeze at about the same step" is a valid result is still the author's call (R15).
- **Caveats.** One seed. An A100, not the 4090 of run A and G1, so GPU nondeterminism differs (§7 shows ~2/30 flip-count sensitivity to tiny actor differences). 100k agent steps, not 250k: that limits only the critic, gate and rollout observations. For the policy, a 250k run would evaluate the same frozen actor. 30 eval episodes per checkpoint. The flip rule is `bcwm.eval.flips`', not §6/§7's.
