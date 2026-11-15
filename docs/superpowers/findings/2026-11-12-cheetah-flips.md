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

The flip rule is the script's, not `bcwm.eval.flips`': flipped = median torso zz < 0.5 over the last 50 steps. "On back" = tail median < 0. There are 30 eval episodes per cell, and 1 seed.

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
