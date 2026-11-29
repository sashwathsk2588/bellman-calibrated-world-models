# Powered run spec (g3)

lead, 2026-11-27. Written **before** the run, per Gate 0 of `2026-11-27-powered-diagnostic-run.md`.
Spec source: `docs/superpowers/2026-11-26-next-gpu-step-memo.md`. Evidence for every "why" below is g2
(`runs/g2/ours-s0/`), re-scored locally on the shared flip rule.

**The author launches this run. No agent starts GPU or Runpod work.**

## The rule this run will be read against (fixed now, not after)

**Gate 0 ruling, decided by the author 2026-11-27.** `diag_win` stays on the **row** bootstrap
(`bcwm/pipeline/pilot.py:71-73`, `DIAG_DIFF_MIN = 0.2`) and remains the **pre-registered verdict**, unchanged.
The **run-clustered** interval is reported **beside** it as a **declared secondary**, never as a gate.

- **Why.** `2026-10-23-bcwm-plan2-rulings.md:75` fixes ρ(bellman, gap) − ρ(latent, gap) as the pre-registered
  statistic and records that redefining it is a separate call. Changing the gate after seeing g2 is precisely what
  pre-registration exists to forbid. Reporting the honest interval alongside costs nothing and hides nothing.
- **Cost if wrong.** Two numbers to explain, and a reader who mistakes the secondary for the gate. Both are
  presentation risks, not inference risks: no run becomes a pass that was not one.
- **What this forbids.** Promoting the clustered interval into `diag_win`, or altering `DIAG_DIFF_MIN`, at any
  point during or after this run. The more statistically honest gate was considered and explicitly not chosen.

## Run shape

| Requirement | Value | Why |
|---|---|---|
| Runs contributing rows | **4-6: both arms × 3 seeds** | ≥ 2 is the floor for a clustered CI to *exist*; 2 is defined-but-degenerate. g2 had 4 rows from **1** run, so every clustered CI was undefined ("need at least 2 groups to resample runs, got 1"). It is runs, not rows — more checkpoints on one run does not help. |
| Arms | **`ours` and `ensemble`** | `ens_disagreement` was null in g2 (0 rows), so a whole metric column is untested. |
| `gap` variation | **decorrelated from `step`** | On g2, ρ(oracle_bellman_err, step) = **1.000 exactly**, so the Bellman column's rank vector *is* the step's, making ρ(bellman, gap) identically ρ(step, gap). The pre-registered statistic measured training time. |
| `flip_rate` coverage | **some rows at `flip_rate` = 0** | Every g2 checkpoint flipped 2-3 of 30, so the `flip_rate = 0` stratum is empty and the least model-dependent view cannot be computed. |
| Actor | **not frozen across the rows being compared** | All four g2 rows evaluate one actor frozen at 15k (`agent_actor_frozen_at` = 15000.0 in every row, corroborated by bit-identical `agent_actor_held_bc_mse` = 0.0431557260453701). They are four eval seeds of one policy, not four policies: effective n for the pre-registration was 1. |
| `--save-dir` | **passed, and the traces copied down** | g2's run A and G1 both passed it, but only the CSV, scales and logs came down. Copy the `zz_sigma*_*.npz` traces this time. |

## Why g2 was uninformative, not negative

Stated so this run is not read as a replication of a negative. g2 **could not test** the hypothesis: no view there
could have *refuted* it either, and that symmetry is what makes "underpowered" the right word. `diag_win` was
`False`, and it failed on the **interval**, not the point — the diff was 0.800, clearing the 0.2 bar, while the
row-bootstrap lower end was exactly 0.000.

## What this run still cannot settle

- Flip rates from `runs/bc_noise/s0` and `runs/bc_g1/s0` remain **incomparable** with anything written after that
  wave, in **no guaranteed direction**: the threshold moved 0.5 → 0.3 (removing flips) and the tail 50 → 100
  (adding flips for an episode that flips then recovers), acting oppositely. **Do not plot old and new `flip_rate`
  on one axis until they are re-scored.** Per the memo, re-scoring them looks possible from the volume without a
  GPU rerun — but nobody has verified the volume since 2026-11-13, so list it first (`docs/cloud.md`).
- The local re-score's agreement is partly **structural** (same stored columns, same seeded code). It catches a
  changed rule, a changed view or a corrupted row; it **cannot** validate the original flip labels.
- Rendering on a CPU pod is untested anywhere. `--with-policy` on CPU needs `MUJOCO_GL=osmesa` and will be slow;
  a GPU pod with EGL is the exercised path.

## VOLUME VERIFIED 2026-11-27 — the traces survive, so a re-score needs no GPU rerun

The memo's item 5 is **confirmed**, and its caveat ("nobody has verified the volume") is now discharged. Listed
from a CPU pod (`nprfn4o41e2447`, $0.06/hr, EU-RO-1, deleted immediately after; volume `hxahiqo0cn` mounted at
`/workspace`), read-only — `ls`/`find`/`du` only:

| path | `zz_sigma*.npz` | each | mtimes | `du` |
|---|---|---|---|---|
| `/workspace/runs/bc_noise/s0` (run A) | **12** — σ ∈ {0, 0.1, 0.3} × steps {10k, 25k, 50k, 100k} | 67,824 B | Nov 15 01:20–01:31 | 88M |
| `/workspace/runs/bc_g1/s0` (G1) | **5** — σ=0 × steps {1k, 2.5k, 5k, 10k, 20k} | 67,824 B | Nov 15 22:46–22:50 | 40M |

**17 traces total**, matching the expected 12 and 5 exactly. Run A also still holds its 12 `bc_sigma*.pkl`
checkpoints at 7,393,504 B each, and 88M matches the 88 MB the findings doc recorded. The **Nov 15 mtimes** are
the decisive bit: they identify these as run A's and G1's own traces, not the stale pre-R13 material that
`cloud.md:322` describes from the 2026-11-13 check.

**Consequence.** `flip_rate`, `on_back_rate` and the unflipped/flipped score means for run A and G1 are all
recomputable from these files, so the old runs can be brought onto the current rule **without a GPU rerun** —
which is what makes the old and new `flip_rate` comparable at all.

**Path correction for the runbook.** G1's traces are at `/workspace/runs/bc_g1/**s0**/`, not
`/workspace/runs/bc_g1/`. The memo gives the parent, and `docs/cloud.md` Step 1 currently notes "G1's path has no
`/s0`" — that is wrong: `bc_g1/` holds `s0/` (the traces) beside `s0.csv`, `s0.curve.csv`, `s0.log` and
`s0.scales.json`. A re-score pointed at the parent finds no `.npz`.

Also present on the volume, outside this task's scope: `/workspace/runs/g2`, `/workspace/runs/g3` (Nov 16 03:56),
`bcwm.bundle`, `gpu-run-2.bundle`, and `runA.sh`/`runA2.sh`/`runG1.sh`/`runG2.sh`/`runG3.sh`.

## Pending — author's call, not an agent's

1. ~~Run the volume listing.~~ **Done 2026-11-27** — see the section above; the pod was deleted and verified gone.
2. **Append the Gate 0 ruling to `docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md`.** Not done here: the
   main checkout sits on `coverage-diagnostic` (behind `430c1b1`), and appending to a tracked file from a behind
   branch would create a divergent edit that then has to be merged into the consolidated line. The ruling text
   above is ready to copy in the ledger's existing **Why / Cost if wrong** style once the branches are consolidated.
3. **Consolidate the branches.** `flips` @ `430c1b1` is the superset; `coverage-finish` and `diag-flips` @ `823cb55`
   fast-forward to it cleanly, and all seven duplicated commit pairs have identical `git patch-id`s, so nothing
   unique is lost. Branch deletion and the merge to `main` are yours.
4. **Close the ledger's own open minor.** `plan2-rulings.md` lists "no test pins the cluster labels passed to the
   clustered CI" under deferred minors. Task 3 of the companion plan closes it; strike it from the ledger when that
   lands.
