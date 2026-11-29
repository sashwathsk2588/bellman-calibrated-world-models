# Plan: integrate flips / diag-flips / coverage-finish onto gpu-run-2

Author: lead (QRL cmux team), 2026-11-25.
Source: the user's `/superpowers:subagent-driven-development` arguments of 2026-11-25.

## Context

`gpu-run-2` @ `4bdcfbc` is the integration branch. Verified topology at plan time:

| branch | tip | vs gpu-run-2 (behind / ahead) | merge-base |
|---|---|---|---|
| `flips` | `040be85` | 28 / 2 | `f715f4b` |
| `diag-flips` | `ab793d3` | 33 / 0 | `ab793d3` (strict ancestor) |
| `coverage-finish` | `a11a627` | 28 / 0 | `a11a627` (strict ancestor) |

So `diag-flips` and `coverage-finish` carry **no unique commits** — their work is already in
`gpu-run-2`, and bringing them up to date is a trivial fast-forward. Only `flips` has real
commits to replay.

Each task: sync/rebase -> implement -> `tests` runs pytest -> `review` reviews the diff ->
lead fast-forwards `gpu-run-2` to the reviewed tip. When all three are in, lead writes a
one-page memo on the next GPU step.

## Global Constraints

Binding on every task. From `CLAUDE.md` and this machine's state.

1. **Training code must never import the simulator.** `data`, `teacher`, `world_model`,
   `support`, `calib`, `stopping`, `agent` may not import `bcwm.envs`, `bcwm.eval`,
   `dm_control` or `mujoco`, directly or relatively. `tests/test_import_boundaries.py`
   enforces this with an AST check that catches `from .. import envs`.
2. **Every `Config` field belongs to exactly one hash group.** Express dependencies with
   `DEPENDS_ON`, never by adding a field to a second group. The guard at the bottom of
   `bcwm/config.py` raises `RuntimeError("GROUPS out of sync with Config fields")` otherwise.
3. **`Config.tiny()` shrinks sizes and step counts only, never algorithmic choices.**
4. **Any change to hashing or key composition invalidates cached artifacts** — say so
   explicitly in the report. Bump a group's `ARTIFACT_VERSION` when its code changes meaning.
   Over-keying is the accepted trade. Never delete a cache.
5. **Always `.venv/bin/python`**, never bare `python`/`python3`.
6. **Do not run pytest.** The `tests` agent owns every run, one at a time (8 GB RAM).
   Report which tests you believe should run; do not run them yourself.
7. **Never launch GPU, Runpod or any other paid remote work.** Write and unit-test locally;
   hand rented-GPU execution to the user through lead.
8. **No push, merge or branch deletion.** This plan authorizes exactly one rebase (task 1,
   on `flips`) and the fast-forwards named per task. Lead performs every `gpu-run-2`
   fast-forward; no implementer touches `.worktrees/gpu-run-2`.
9. **Disk is at 96% — 8.6 GiB free.** No new large dependencies, no cached wheel trees
   (`pip install --no-cache-dir` if you must install at all), no multi-GB artifacts.
10. **Module docstrings carry the real design rationale and are kept current.** Read the
    docstring before changing a module and update it with the change.
11. Lines run long (~120 cols). Match the surrounding file; do not reformat.
12. `docs/superpowers/plans/*-rulings.md` is the authoritative decision ledger. Check it
    before re-litigating a design choice.
13. End commit messages with `Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>`.

## Task 1 — rebase `flips` onto `gpu-run-2` (impl-a)

Worktree `.worktrees/flips`, branch `flips`.

Replay the two commits `f715f4b..flips` onto `gpu-run-2` (`4bdcfbc`):

- `dcedc28 chore(flips): vendor bcwm/eval/flips.py from diag-flips`
- `040be85 refactor(flips): score bc_frozen_latents flips with the shared bcwm.eval.flips rule`

**The first commit will conflict, and that is expected.** `gpu-run-2` already has
`bcwm/eval/flips.py` — it arrived there through `diag-flips`, which is an ancestor of
`gpu-run-2`. The vendoring commit therefore adds a file that already exists, and
`gpu-run-2`'s copy is the newer of the two.

The only divergence between the two copies is the module docstring:

- `gpu-run-2`'s copy says the rule is *"shared by the run rows, `scripts/diag_flips.py` and
  the coverage split"*, and keeps a caveat paragraph: *"Not the rule of the flip
  investigation (its findings and `sim_absorbing.py`) or `scripts/bc_frozen_latents.py`:
  those call an episode upright iff median zz > 0.5 over the last 50 steps, so re-score on
  one common rule before comparing flip rates across them."*
- the `flips` copy rewrote that line to *"shared with the flip investigation and the coverage
  split"* and deleted the caveat paragraph entirely.

**Required outcome.** Take `gpu-run-2`'s `bcwm/eval/flips.py` as the base — the vendoring
commit contributes nothing and should end up empty or dropped. Then, because commit
`040be85` genuinely does rewire `scripts/bc_frozen_latents.py` onto the shared rule, update
the docstring so it tells the truth after the rebase:

- the "shared by" list must now **include** `scripts/bc_frozen_latents.py` alongside the run
  rows, `scripts/diag_flips.py` and the coverage split;
- the caveat paragraph must be **kept but narrowed** so it names only what still uses the old
  median-zz > 0.5-over-50-steps rule (the flip investigation's findings and
  `sim_absorbing.py`) and no longer claims `scripts/bc_frozen_latents.py` is on that old rule.

Do not delete the caveat outright: `sim_absorbing.py` and the 2026-11-12 findings still use
the old rule, so the warning about re-scoring before comparing flip rates remains true.

The substantive change to keep is `040be85`'s: `scripts/bc_frozen_latents.py` calls the
shared `bcwm.eval.flips` rule instead of its own inline median-zz > 0.5 / 50-step rule, with
`tests/test_bc_frozen_latents.py` updated to match. Preserve that behaviour exactly; the
rebase must not silently revert `scripts/bc_frozen_latents.py` to the old inline rule.

**Done when:** `flips` is rebased onto `4bdcfbc` with a linear history and a clean tree;
`bcwm/eval/flips.py` differs from `gpu-run-2`'s copy only by the docstring correction above;
`scripts/bc_frozen_latents.py` uses the shared rule; `git diff gpu-run-2..flips` contains no
unrelated change. Report the pre-rebase tip, the post-rebase tip, every conflict and how you
resolved it, and which tests you think should run.

## Task 2 — fast-forward `diag-flips` and write the g2 flip findings (impl-b)

Worktree `.worktrees/diag-flips`, branch `diag-flips`.

**Step 1.** Fast-forward `diag-flips` to `gpu-run-2` (`4bdcfbc`): `git merge --ff-only`.
`diag-flips`'s tip `ab793d3` is already an ancestor, so this cannot conflict and adds no
commit of your own. Confirm the tip afterwards.

**Step 2.** Write a findings document for the g2 run's flip-separated diagnostic, at
`docs/superpowers/findings/2026-11-25-g2-diag-flips.md`. Follow the house style of the
existing `docs/superpowers/findings/2026-11-12-cheetah-flips.md`.

Evidence already on disk in the main worktree (read-only; do not move or regenerate it):
`runs/g2/ours-s0/metrics.jsonl`,
`.../flips.json`, `.../flips.md`, and `runs/g2/summary.json`.
There are **no `ckpt_*.pkl` locally** — the checkpoints stayed at `/workspace/runs/g2/ours-s0`
on the pod — so work from the rows. `scripts/diag_flips.py --rows-in` / `--from-rows`
reports without a simulator and without a rebuild; prefer it, and state any command you ran.

What the existing report shows, which your document must represent honestly:

- 4 checkpoint rows from **1 run** (`ours`, seed 0), cheetah_run / medium.
- Pre-registered statistic rho(oracle_bellman_err, gap) - rho(oracle_latent_err, gap) = 0.800,
  row-bootstrap CI [0.000, 2.000]; `diag_win` = **False** (needs diff > 0.2 and lower end > 0).
- Every **run-clustered** CI is undefined: "need at least 2 groups to resample runs, got 1".
- Flipped episodes: 10 of 120; mean flip_rate 0.083; flip signal `torso`; rule
  `torso_zz median < 0.3 over last 100` with a `mean reward < 0.1` proxy.
- Post-hoc views (unflipped-only, partial-rho given flip_rate, strata, gap_unflipped) all sit
  between 0.8 and 1.0 with lower CI ends at or below 0, and the `flip_rate = 0` stratum has
  zero rows.

The document should state plainly that g2 **cannot discriminate** the Bellman and latent
diagnostics — the single run leaves the honest (run-clustered) interval undefined and the
pre-registered gate shut — and that this is an underpowered result, not evidence against the
hypothesis. Name what the next run needs for run-clustered inference to be defined at all
(more than one run contributing rows: multiple seeds, and both arms), and carry over the
caveats the report itself raises: post-hoc statistics chosen after the pre-registered one
failed are hypotheses, not verdicts; and the unflipped-only view selects on the outcome,
dropping the upright prefix of flipped episodes where a Bellman error would most plausibly
predict failure.

Do not overstate. Do not invent numbers that are not in those files; quote the ones above.
No new dependency, no simulator import in training packages, no GPU work.

**Done when:** `diag-flips` is at `gpu-run-2`'s tip; the findings document exists, is
committed, reads as one page of prose plus tables, and every number in it is traceable to the
files named above. Report the tip, the document path, the commit, and which tests you think
should run (plausibly none, if you changed no code).

## Task 3 — fast-forward `coverage-finish`, script the CPU-pod coverage run and the g2 flip rescore (impl-c)

Worktree `.worktrees/coverage`, branch `coverage-finish`.

**Step 1.** Fast-forward `coverage-finish` to `gpu-run-2` (`4bdcfbc`): `git merge --ff-only`.
Tip `a11a627` is already an ancestor, so this cannot conflict. Confirm the tip afterwards.

**Step 2.** Add a script that runs `scripts/check_coverage.py` over the g2 run's saved
checkpoints **on a CPU pod**, where the checkpoints actually live
(`/workspace/runs/g2/ours-s0`, which holds the `ckpt_*.pkl` that were never pulled down).

It must be a script the user launches — **never launch it, and never start a pod.** Treat
`docs/cloud.md` as the runbook it must fit, and read it before you design the interface.
`scripts/check_coverage.py` takes `--data-root`, `--cache-root`, `--run-dir` (required),
and optional `--task`, `--dataset`, `--seed`, `--arm`, `--steps`, `--eval-episodes`,
`--windows-per-episode`, `--n-boot`, `--no-policy`, `--csv`, `--override`, `--pool-from`,
`--tiny`; it defaults task/dataset/seed/arm from the run's `metrics.jsonl`.

A CPU pod has no GPU and no display. `--no-policy` gives the held-out control with no
environment at all, which is the part that can honestly run without rendering; a policy
evaluation needs MuJoCo rendering and belongs on a GPU pod. Decide which of the two the CPU
script should do, make that choice explicit in the script's docstring, and say why. Paths
must be parameters with the g2 layout as the default, not hardcoded absolutes.

**Step 3.** Add a g2 flip rescore: re-score the g2 rows on the one shared
`bcwm.eval.flips` rule and report the flip-separated views, running from
`runs/g2/ours-s0/metrics.jsonl` with **no simulator and no rebuild**
(`scripts/diag_flips.py --from-rows` / `--rows-in`, `--rows-out`, `--report`,
`--summary-json`). This one is locally runnable, so it must be locally testable.

Cover both additions with tests that run on CPU in seconds — `Config.tiny()` where a config
is needed, tiny synthetic rows where rows are needed, and no network, no simulator in a
training package, no GPU. Follow the existing `tests/test_check_coverage.py` and
`tests/test_diag_flips.py` for the house pattern. Do not run pytest; `tests` does that.

**Done when:** `coverage-finish` is at `gpu-run-2`'s tip plus your commits; both additions
exist with docstrings explaining the CPU/GPU split and the rescore's rule; tests exist and are
CPU-only; nothing launches paid remote work. Report the tip, the commits, the exact command
the user would run on the pod, and the test files `tests` should run.
