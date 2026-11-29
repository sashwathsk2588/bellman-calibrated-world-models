# Memo: the next GPU step

lead, 2026-11-26. Evidence: `runs/g2/ours-s0/`, the three task reports and four reviews of this
wave (`.cmux/review/REVIEW.md`, 819 lines), and `.superpowers/sdd/2026-11-25-gpu-run-2-integration/progress.md`.

## Bottom line

**Do not re-run g2's shape.** g2 did not fail to support the hypothesis — it could not test it.
Spend the next run on *statistical power*, not on more checkpoints.

## Why g2 was uninformative (not negative)

- 4 checkpoint rows from **1 run**. Every run-clustered CI is undefined: "need at least 2 groups to
  resample runs, got 1". With one run there is nothing to resample.
- `diag_win` = **False**, and it failed on the **interval**, not the point: the diff is 0.800
  (clears the 0.2 bar) but the row-bootstrap lower end is exactly 0.000.
- The pre-registered statistic coincides with a **within-run time trend**: ρ(oracle_bellman_err,
  step) = 1.000 *exactly*, so the Bellman column's rank vector *is* the step's, making
  ρ(bellman, gap) identically ρ(step, gap) on these rows.
- All four rows evaluate **one actor frozen at 15k** (`agent_actor_frozen_at` = 15000.0 in every
  row, corroborated by bit-identical `agent_actor_held_bc_mse` = 0.0431557260453701). They are four
  eval seeds of one policy, not four policies. Effective n for the pre-registration is 1.
- No view there could have *refuted* the hypothesis either. That symmetry is what makes
  "underpowered" the right word.

## What the next run needs

1. **≥ 2 runs contributing rows** is the floor for a clustered CI to *exist*; 2 is
   defined-but-degenerate. Plan **4–6 runs: both arms × 3 seeds.** More checkpoints on one run does
   not help — it is runs, not rows.
2. **Include the `ensemble` arm.** `ens_disagreement` was null in g2, i.e. 0 rows, so a whole
   metric column is untested.
3. **Get `gap` variation that is not the step** — otherwise the statistic measures training time
   again (see above).
4. **Get some rows with `flip_rate` = 0.** Every g2 checkpoint flipped 2–3 of 30, so the
   `flip_rate = 0` stratum is empty and the least model-dependent view cannot be computed.
5. **Keep passing `--save-dir`, and copy the traces down this time.** Correcting an earlier
   claim of mine: run A **did** pass it — the §5 command at `cheetah-flips.md:71` includes
   `--save-dir runs/bc_noise/s0`, and `:81`/`:134` record that run A's zz traces and checkpoints
   (88 MB) and G1's (38 MB) **exist on the network volume**, at `/workspace/runs/bc_noise/s0` and
   `/workspace/runs/bc_g1`. Only the CSV, scales and logs were copied down, which is why nothing
   local looks like a trace. `:125` states outright that "the saved traces allow [a re-score]
   without a rerun" — that line covers run A specifically.
   **So run A and G1 can probably be re-scored on the shared rule by reading the volume — a CPU pod
   can attach it — with no GPU rerun.** And it would recover more than the flip rate: both script
   versions that produced these runs (`4a6db1c`, `4737e04`) wrote **full per-episode zz traces plus
   scores** to `zz_sigma*_*.npz` under `--save-dir`, so `flip_rate`, `on_back_rate` and the
   unflipped/flipped score means are all recomputable from them.
   **Caveat, and check it before planning anything on it:** nobody has verified the volume since
   these runs. The records say the traces were written, and that is all. The volume demonstrably
   gets cleaned — `cloud.md:322` records that as of 2026-11-13 `/workspace/runs` held *no* R14
   pilot checkpoints, only a stale pre-R13 run. That check predates run A (Nov 15 01:18), G1
   (Nov 15 16:51) and g2 (Nov 15 18:26), so it says nothing about whether *their* traces survive —
   but it does mean "written once" is not "there now". **Cheapest first step: list the volume.** A
   CPU pod can attach it read-write (verified 2026-11-13, `cpu3c` in EU-RO-1), so the same pod that
   would run the coverage check can confirm in seconds whether `zz_sigma*_*.npz` is still under
   `/workspace/runs/bc_noise/s0` and `/workspace/runs/bc_g1` before you commit to a re-score. Any
   pod use is your call.

## One decision I could not make for you

`diag_win` — the **pre-registered** gate — is computed from the **row** bootstrap
(`bcwm/pipeline/pilot.py:71`, `:343`). So it can pass while the honest run-clustered interval is
undefined or straddles zero. It did not bite on g2 (the gate shut anyway) but it could on a 2-run
pass. I deliberately did **not** change it: altering a pre-registered decision rule mid-stream is
what pre-registration exists to forbid. **Settle this before the next run, not after.**

## Cheap checks available now, before spending anything

- `scripts/coverage_cpu_pod.py` — runs the coverage diagnostic on a **CPU** pod against checkpoints
  still on the volume (`/workspace/runs/g2/ours-s0`; nothing but `metrics.jsonl` and `flips.*` came
  down). Held-out control by default; `--dry-run` preflights every input and exits 2 naming what is
  missing, so a wrong `--cache-root` costs seconds, not pod-hours.
- For `--with-policy` on g2 you **must** pass `--pool-from 25000`. It pools exactly **10** flipped
  episodes = `check_coverage.MIN_EPISODES_CI`, the minimum for a bootstrap CI; `--pool-from 75000`
  pools 6 and leaves the flipped half untested. Pooling is sound here *because the actor is frozen*,
  so the four sets are independent rollouts of one policy (`check_coverage.py:326` derives a
  distinct eval seed per checkpoint). **On a still-training actor this would mix policies.**
- `scripts/rescore_flips.py` — local, seconds, no simulator: re-scores a run's rows on the shared
  `bcwm.eval.flips` rule and checks every recorded field. On g2: 5 substantive views consistent,
  plus 1 empty stratum.

## Known limits, stated plainly

- **Rendering on a CPU pod is untested anywhere.** The 2026-11-13 check verified only the volume
  attach. `--with-policy` on CPU needs `MUJOCO_GL=osmesa` and will be slow; a GPU pod with EGL is
  the exercised path.
- The rescore's agreement is partly **structural** — same stored columns, same seeded code. It
  catches a changed rule, a changed view, or a corrupted row; it **cannot** validate the original
  flip labels, which would need the episodes (not on this machine).
- Flip rates from `runs/bc_noise/s0` and `runs/bc_g1/s0` are **incomparable** with anything written
  after this wave, in no guaranteed direction (the threshold moved 0.5 -> 0.3 and the tail 50 -> 100,
  which act in opposite directions). Do not plot old and new `flip_rate` on one axis **until they
  are re-scored** — and per item 5 above, re-scoring them looks possible from the volume without a
  GPU rerun.
- `scripts/bc_frozen_latents.py:45-46` currently asserts the opposite ("Neither run passed
  `--save-dir`, so no zz traces survive and neither can be re-scored without a GPU rerun"). That
  sentence is **wrong** and contradicts the findings doc in the same tree; it is queued for fix.
  I repeated its claim in an earlier version of this memo.
- Outstanding, outside this wave: `bcwm/pipeline/flip_report.py` emits an unescaped pipe in the
  covariate label, so that row of `flips.md` renders with 6 cells against a 5-cell header. Numbers
  unaffected; `flips.json` is clean. One-line fix when you want it.

## One durable win from this wave

Only visible with all three contributions in one tree: **every flip-bearing artifact now records
the rule that produced it.** Pipeline rows already carried `flip_rule`; task 1 added it to the
`bc_frozen_latents` CSV; task 3's `rescore_flips.py` **enforces** it, refusing with exit 2 any row
whose `flip_rule` is not the current `flips.FLIP_RULE`. Before this wave two rules were live and
only the pipeline rows were labelled.

So if `flips.ZZ_MAX` or `flips.FLIP_TAIL` is ever retuned, every old artifact is self-labelling and
the rescore refuses to pool across the boundary rather than silently mixing rules. That makes a
future retune safe, which it was not before.
