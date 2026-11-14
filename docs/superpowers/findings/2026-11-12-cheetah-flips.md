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

**Not verified.** Question 2 (late flips as OOD drift from actor overfitting) is **untested**. A faithful test needs `agent_feat` latents from a trained world model. The only surviving one is on the Runpod volume, and a CPU world model at `Config.tiny()` sizes would not stand in for it. The overfitting link rests on R14's 10k/50k BC numbers and on the flip mechanism above.

Confidence: **high** that flips are absorbing, and that recoveries are absent from the 100-episode half inspected (flips there are near-absent too). **Medium** that the late rise is actor overfitting / OOD drift.

## 4. Candidate fixes

1. **Feature-noise augmentation on the actor's input (implemented behind `Config.actor_feat_noise`, default 0.0 = off; not yet run on GPU).** Train the actor on `agent_feat + N(0, σ²)`. The policy is then smooth over the latent neighbourhood the eval filter actually visits.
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
