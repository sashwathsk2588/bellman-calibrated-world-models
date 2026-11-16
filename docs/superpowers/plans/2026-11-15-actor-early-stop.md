# Plan: actor early stopping (fix 2 of the cheetah-flips findings)

Source: `docs/superpowers/findings/2026-11-12-cheetah-flips.md` §4 fix 2 and §6 (run A). Approved 2026-11-15: option B (held-out BC mse with patience), proposed defaults accepted.

Evidence: at σ = 0, run A's flip rate rose 0.07 → 0.23 from 10k to 100k BC updates while held-out BC mse rose 0.048 → 0.072. That is the right direction but not significant (Fisher p ≈ 0.15, 1 seed). The best cell was the earliest measured (10k). One BC update in run A ≈ one actor update. TD3+BC updates the actor every `policy_delay` = 2 agent steps, so 10k BC updates ≈ 20k agent steps, against `agent_steps` = 250k.

Rule (option B): every `actor_es_every` agent steps, compute the actor's BC mse on the held-out latents `train_agent` already holds (offline data only, no simulator). Keep a copy of the best actor. After `actor_es_patience` consecutive checks with no relative improvement of at least 1%, freeze the actor:
- restore the best actor;
- set `actor_targ` to it;
- stop all actor and actor-target updates.

The critic keeps training. A fixed stop step (option A) was rejected because it would tune on cheetah eval returns and transfer that to the other five settings.

Open (not blocking Phase 0):
- whether "all arms freeze at about the same step" counts as a valid result;
- whether G1 runs within the remaining ~$1.7 of the $25 cap.

## Step 1. Record ruling R15 (Phase 0, docs only)

Add R15 under a new section "Actor early stopping (2026-11-15)" in `docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md`, after R14 and before "Deferred minors". Match the R13/R14 style. R15 records:
- the rule above (option B) and why option A was rejected;
- the defaults: `actor_es_every` = 2_500 agent steps, `actor_es_patience` = 4 checks (0 = off, the `Config` default), a 1% minimum relative improvement;
- restore-best on freeze, plus `actor_targ` set to the restored actor, so that the critic evaluates the frozen policy;
- that both fields are `agent`-group. They change the agent hash, `config_stamp` and `run_id`, making every existing agent run stale. `cache_keys()` never uses the agent hash, so the teacher, world-model, support and ensemble caches stay valid, and no `ARTIFACT_VERSION` bump is needed;
- `Config.tiny()` shrinks `actor_es_every` only (a step count) and keeps the patience;
- the research risk that a frozen near-BC actor can mask differences between arms, so `actor_frozen_at` is reported per arm;
- the cost if wrong, for each decision.

Out of scope: any code, Config or test change; GPU work.

## Step 2. Implement early stopping (Phase 1)

On a new branch `actor-es` from `gpu-run-2`.

`bcwm/config.py`:
- add `actor_es_every: int = 2_500` and `actor_es_patience: int = 0` to the `agent` group;
- in `tiny()`, shrink `actor_es_every` only.

`bcwm/agent/td3bc.py`:
- `train_step` takes a traced bool `actor_live`, and `do_actor &= actor_live`;
- `train_agent` runs the early-stop loop over `held_lat`, does restore-best plus target sync on freeze, and logs `held_bc_mse`, `actor_frozen_at` (-1 while live) and `actor_es_best` in checkpoint metrics;
- update the module docstring.

`bcwm/pipeline/run.py`: make sure `checkpoint_row` and the ledger carry the new keys.

Out of scope: GPU work; changing the default patience away from 0.

## Step 3. Test early stopping (Phase 1)

`tests/test_td3bc.py`:
1. Patience 0 is bit-identical to the frozen pre-change `train_step`, like the σ = 0 pin.
2. With `actor_live` False, the actor, `actor_targ` and the actor Adam state are unchanged, while the critic and its target move.
3. On a synthetic rising held-out mse, the actor freezes at the expected step and the restored params are the best ones.
4. The new metric keys appear at every checkpoint.

`tests/test_config.py`: hash-group membership, and that `tiny()` keeps the patience.

## Step 4. Verify and review (Phase 2)

- The tests teammate runs `tests/test_config.py tests/test_stopping.py tests/test_pipeline.py tests/test_import_boundaries.py tests/test_td3bc.py`.
- The review teammate checks the diff against the CLAUDE.md hard invariants and R15.

## GPU validation (author-launched; not orchestrated)

- **G1:** `bc_frozen_latents.py` at σ = 0, steps {1k, 2.5k, 5k, 10k, 20k}, with held-out mse every 500 steps. ~$0.25.
  - The freeze step the script replays (`--held-every`, R15 rule at patience 4) comes from the BC-only curve. It is an estimate for choosing patience and the check interval, not the TD3+BC agent's own freeze step, because the agent's actor is also trained on the Q term and so has a different held-out curve.
  - **Result (2026-11-15): see findings §7.** σ = 0, 1 seed, 30 episodes, ~$0.13 (as reported). Held-out mse minimum 0.0428 at 2k BC updates, flat to ~3k, rising to 0.0560 at 20k. Flips: 13/30 at 1k, then 1, 0, 0 of 30 at 2.5k, 5k, 10k, and 2/30 at 20k. So the low-flip window starts at the minimum and extends past it, while held-out mse rises ~13% by 10k. The R15 replay (patience 4) freezes at 7.5k (~agent step 15k) and restores the 2.5k actor (1/30 flips, score 49.4), conservatively, from the start of the window. The flip count is noisy at ±2/30: near-identical 10k actors with the same eval seed gave 0/30 here vs 2/30 in run A (Fisher p = 0.49).
- **G2:** one `ours` arm, seed 0, with early stopping on. ~$3.7 at $0.89/h; needs the cap raised to ~$29.
  - **Result (2026-11-16): see findings §8.** Verdict on the pre-registered criteria: **works** (rows' flip rule, at the 3/30 limit at 75k/100k; not re-scored on §6's rule). It froze at agent step 15k (≤ 50k), matching G1's replay; flips were 2/2/3/3 of 30 (≤ 3/30); scores were 52.4/53.2/52.4/50.6 (≥ 48), from one fixed actor evaluated at four eval seeds. Pooled flips 10/120 = 8.3% (CI 4.1-14.8%, `bcwm.eval.flips` rule; one policy, so it does not cover seed or GPU variation; no unfrozen control was run). The masking case **holds** (freeze ≤ 25k): `ours` ≈ BC in this run, so it says nothing about the method's own contribution. That answers the masking question for this run; whether it is acceptable for the paper stays the author's call. Ran on an A100 at $2.19/h for ~54 min, ~$1.98 (as reported), with agent_steps 100k.
