# The g2 flip-separated diagnostic (cheetah_run/medium, ours s0): underpowered, not a refutation

Context: the g2 run of `docs/superpowers/plans/2026-11-15-actor-early-stop.md` — the `ours` arm with R15 actor
early stopping, whose agent-side results are §8 of `2026-11-12-cheetah-flips.md`. This document covers only the
flip-separated diagnostic that run produced: 4 checkpoint rows (25k / 50k / 75k / 100k agent steps) from **one**
run, `ours` seed 0, cheetah_run / medium. Nothing here was re-evaluated: there are no `ckpt_*.pkl` locally (they
stayed at `/workspace/runs/g2/ours-s0` on the pod), and no per-episode zz traces, so no episode can be re-scored
and no checkpoint can be replayed on this machine. Everything below comes from the saved rows. No GPU was used.

`runs/g2/ours-s0/flips.md` is the system of record for g2's flip numbers. The numbers quoted here are that
file's and `metrics.jsonl`'s; where this document computes anything further it is a decomposition of them, and
the command is given. The flip columns were scored on the canonical `bcwm.eval.flips` rule — `flip_rule`:
`torso_zz median<0.3 over last 100 (proxy: mean reward<0.1)`, `flip_source` `torso` — **not** the
`< 0.5 over the last 50` rule: the one `sim_absorbing.py` still uses, and the one `scripts/bc_frozen_latents.py`
used for the runs in §6/§7 of the cheetah-flips doc (the script has since moved to the shared rule). g2's flip
counts are therefore not directly comparable with run A or G1.

Reproducing: `scripts/diag_flips.py --from-rows` reports without a simulator, a rebuild or a GPU. It expects
`<out-root>/<arm>/s<seed>`, while the evidence sits at `runs/g2/ours-s0`, so the run was pointed at through a
read-only symlink tree (nothing in `runs/` was moved or regenerated):

    ln -s <repo>/runs/g2/ours-s0 $TMP/g2/ours/s0
    PYTHONPATH=<worktree> .venv/bin/python scripts/diag_flips.py --out-root $TMP/g2 --arms ours --seeds 0 \
        --from-rows --report $TMP/flips_repro.md --summary-json $TMP/flips_repro.json

The regenerated `flips.json` is **byte-identical** to `runs/g2/ours-s0/flips.json`, and the regenerated report is
byte-identical to `flips.md` except its title line (`arms ours` vs `ours s0`: the saved report was written inline
by the run, which titles it with the arm and seed). So every number below is reproducible locally from the rows.
`PYTHONPATH` is needed because the venv's editable `bcwm` resolves to the main checkout, which is on another
branch; without it the script imports a `bcwm` that has no `pipeline.flip_report`.

## 1. The pre-registered gate is shut, and the honest interval does not exist

- Pre-registered statistic ρ(`oracle_bellman_err`, `gap`) − ρ(`oracle_latent_err`, `gap`) = **0.800**,
  row-bootstrap CI **[0.000, 2.000]** (4 rows from 1 run used, 0 dropped).
- `diag_win` = **False**. The rule (`bcwm/pipeline/pilot.py`) needs diff > 0.2 *and* the CI lower end > 0; the
  point estimate clears 0.2, and the lower end is exactly 0.000, so the gate fails on the interval, not the
  point.
- The **run-clustered** CI is *undefined* for the pre-registered statistic, for every post-hoc view, and for
  every one of the 14 per-metric correlations in the second table of `flips.md`. With one run there is nothing
  to resample. The reason given is "need at least 2 groups to resample runs, got 1" in 13 of those 14 rows;
  `ens_disagreement` is the exception and reads "insufficient data (too few rows)", because it has 0 rows, not
  because of the single run.

All CIs are 90% percentile bootstrap; clusters are runs (arm, seed). Quoted from `flips.md`:

| view | diff | row-bootstrap CI | run-clustered CI | rows / runs |
|---|---|---|---|---|
| all rows (pre-registered statistic) | 0.800 | [0.000, 2.000] | n/a (1 run) | 4 / 1 |
| unflipped episodes only (x and y) | 0.800 | [0.000, 2.000] | n/a (1 run) | 4 / 1 |
| flip_rate as covariate (partial ρ \| flip_rate) | 1.000 | [-0.000, 2.000] | n/a (1 run) | 4 / 1 |
| stratum: rows with flip_rate = 0 | insufficient data (too few rows) | | | 0 / 0 |
| stratum: rows with flip_rate > 0 (still flip-confounded) | 0.800 | [0.000, 2.000] | n/a (1 run) | 4 / 1 |
| all-episode x vs gap_unflipped (y only) | 1.000 | [0.000, 2.000] | n/a (1 run) | 4 / 1 |

The `ens_disagreement` column has **0 rows**: `ours` has no ensemble, so that metric is null in all four rows.

**g2 cannot discriminate the Bellman and the latent diagnostic.** The pre-registered gate is shut, and the
interval that would make any read honest — the run-clustered one, which resamples whole runs because checkpoints
within a run are autocorrelated — does not exist. This is an **underpowered** result. It is not evidence against
the hypothesis: no view here could have refuted it either.

## 2. Where the 0.800 comes from: the Bellman column is a perfect proxy for training step

The four rows (`metrics.jsonl`; `n_eval_episodes` = 30 each):

| `step` | `oracle_bellman_err` | `oracle_latent_err` | `gap` | `gap_unflipped` | `flip_rate` | `n_flipped` | `score` |
|---|---|---|---|---|---|---|---|
| 25k | 0.7341 | 6.8030 | -23.07 | -23.39 | 0.067 | 2/30 | 52.44 |
| 50k | 0.7437 | 6.7918 | -0.78 | -0.87 | 0.067 | 2/30 | 53.21 |
| 75k | 0.7941 | 6.8007 | 0.47 | 0.29 | 0.100 | 3/30 | 52.37 |
| 100k | 0.8997 | 6.8152 | -0.13 | -1.28 | 0.100 | 3/30 | 50.63 |

Decomposing the statistic with the diagnostic's own rank correlation (`bcwm.eval.diagnostic._rank_corr` over
these rows) gives ρ(`oracle_bellman_err`, `gap`) = 0.800 and ρ(`oracle_latent_err`, `gap`) = 0.000, which is the
reported 0.800. Two facts about those components matter more than the difference:

- **`oracle_bellman_err` rises monotonically with the step**: ρ(`oracle_bellman_err`, step) = **1.000**. Over
  these four rows it carries no information that the step does not.
- ρ(`gap`, step) = **0.800**. So the pre-registered statistic here *equals* the correlation between the gap and
  training step. It is a within-run time trend, and with a single run there is no way to separate the diagnostic
  signal from it.
- `oracle_latent_err` barely moves at all: 6.7918 to 6.8152, a 0.3% spread, and ρ(·, step) = 0.400. The "latent
  error does not track the gap" side of the comparison is a near-constant column, not a column that was given a
  fair chance to track anything.

At n = 4 the Spearman coefficient can only take the values {-1, -0.8, …, 1}, so the difference lives on a grid
of 0.2 inside [-2, 2], and the reported CI [0.000, 2.000] covers half of that range. The interval is not
narrow-but-excluding-zero; it is as wide as the statistic can be on the positive side.

**All four rows evaluate one fixed actor.** Per §8 of the cheetah-flips doc, `agent_actor_frozen_at` = 15,000 and
`agent_actor_held_bc_mse` = 0.0431557260453701 are identical in all four rows, so the only columns that move
across checkpoints are critic-side ones, plus the eval seed: `evaluate(..., seed * 1000 + step // cfg.ckpt_every,
...)` at `bcwm/pipeline/run.py:226` gives 1, 2, 3, 4 here. Neither the eval seed nor `ckpt_every` is a column in
`metrics.jsonl`, so that one comes from the source, not from the evidence files.
The four rows are four eval seeds of one policy, not four policies. A statistic computed across them tests how
critic-side quantities co-move over training within one run — which is not what the pre-registration is about.

## 3. Flips: 10 of 120 episodes, mean flip_rate 0.083

Flipped episodes: **10 of 120**; mean `flip_rate` **0.083**; signal `torso`; rule as quoted above. Per row:
2, 2, 3, 3 of 30. The `flip_rate = 0` stratum is therefore **empty** (0 rows): every checkpoint of this run
flipped at least twice, so the stratified view — the least model-dependent read of the three post-hoc ones —
has nothing to contrast against. The `flip_rate > 0` stratum is all four rows, and is still flip-confounded.

## 4. The post-hoc views are hypotheses, not verdicts

`flips.md` says so itself, and the caveats are load-bearing here:

- They were chosen **after** the pre-registered statistic failed. Read them as hypotheses for the next run.
- Every one of them sits between 0.8 and 1.0 with a row-bootstrap lower end at or below 0 (the covariate view's
  is -0.000), and every run-clustered CI among them is undefined. None of them rescues the result.
- The **unflipped-only** view selects on the outcome. It drops whole flipped episodes, including their upright
  prefix — exactly the entry-into-flip states where a Bellman error would most plausibly predict failure. It may
  understate the Bellman side. Its components are ρ(`oracle_bellman_err_unflipped`, `gap_unflipped`) = 0.400 and
  ρ(`oracle_latent_err_unflipped`, `gap_unflipped`) = -0.400: the diff of 0.800 is as much the latent column
  going mildly negative as the Bellman column tracking anything.
- The **partial-ρ** view assumes a rank-linear flip effect on a discrete `flip_rate` that takes two values here
  (0.067, 0.100), with ties — a strong assumption on four rows.

## 5. What the next run needs for run-clustered inference to exist at all

The blocker is structural, not statistical: the cluster bootstrap resamples whole runs, so **rows must come from
more than one run**. Concretely, for the next run:

1. **At least 2 runs contributing rows** is the hard floor for the clustered CI to be defined at all rather than
   `n/a`. At 2 runs it is defined but degenerate — a percentile CI from resampling 2 clusters can only take a
   few distinct values. For an interval that can actually exclude 0, plan on **4-6 runs**, e.g. **both arms
   (`ours` and `ensemble`) × 3 seeds**, every run contributing its checkpoint rows.
2. **Both arms.** Beyond clustering, `ens_disagreement` is null for `ours`, so that column had 0 rows in g2.
   Only an `ensemble` arm populates it.
3. **Rows whose gap varies for a reason other than the training step.** This is the §2 confound. Within one run
   with a frozen actor, `oracle_bellman_err` is a perfect proxy for the step, so the statistic degenerates into
   a time trend. Multiple seeds and arms give between-run variation in the gap at a matched step, which is what
   the diagnostic is supposed to rank.
4. **Rows with `flip_rate = 0`, or the stratified view stays empty.** Every g2 checkpoint flipped at least
   twice. Without some rows at zero flips, the strata contrast cannot be computed.
5. **Keep the flip rule fixed and recorded.** `flip_rule` and `flip_source` are already in every row; the g2
   rows use `bcwm.eval.flips`'. Comparisons against run A / G1 numbers need a re-score first, which needs the
   per-episode traces or the checkpoints — neither of which g2 left on this machine.

One reporting point for the author, not a proposed code change: `diag_win` (`bcwm/pipeline/pilot.py`) is computed
from the **row** bootstrap. So the pre-registered gate can in principle pass on a row-bootstrap interval while
the honest run-clustered interval is undefined or straddles 0. In g2 this did not happen — the gate failed —
but whether the gate should require a defined clustered CI is a pre-registration decision, and it is not made
here.

## 6. Reading

**g2's diagnostic is uninformative in both directions, and the reason is sample structure, not an unlucky
result.** Four rows from one run, all of them evaluating one frozen 15k actor, leave the pre-registered gate
shut (`diag_win` False, lower end exactly 0.000) and every run-clustered interval undefined. The one positive
number in the file, 0.800, reduces on inspection to ρ(`gap`, step) with a Bellman column that is a perfect proxy
for the step and a latent column that is nearly constant. Nothing here supports the Bellman diagnostic over the
latent one, and nothing here counts against it.

**Not verified.** No episode was re-scored and no checkpoint replayed (none are local). The claim that all four
rows share one actor is read off `agent_actor_frozen_at` / `agent_actor_held_bc_mse` being identical, as in §8,
not from the checkpoints. The step-trend reading of §2 is an interpretation of four rows; it is consistent with
them but not independently tested.

Confidence: **high** that g2 cannot discriminate the two diagnostics and that no run-clustered CI is definable
from one run — those are properties of the data on disk, reproduced byte-identically above. **High** that the
0.800 coincides with ρ(`gap`, step) on these rows. **Medium** that the next run's design in §5 is sufficient
rather than merely necessary: it makes the clustered interval exist, but whether 4-6 runs × 4 checkpoints gives
an interval tight enough to pass the gate is unknown.

## 7. Re-score on the shared flip rule (2026-11-27): five substantive views reproduce, one stratum is empty

`scripts/rescore_flips.py` was run locally against g2's saved rows. Seconds, no simulator, no cached artifact,
no GPU, and nothing in `runs/` written or moved — the script reads `metrics.jsonl` and compares against the
`flips.json` beside it. The script takes `--rows <metrics.jsonl>` and has **no positional argument**, and the
`runs/` tree is untracked so it exists only in the main checkout, so the invocation is:

    PYTHONPATH=<worktree> .venv/bin/python scripts/rescore_flips.py \
        --rows <repo>/runs/g2/ours-s0/metrics.jsonl

`PYTHONPATH` is load-bearing for the same reason as in the reproduction above: the venv's editable `bcwm`
resolves through a `.pth` finder to the **main checkout**, which is on another branch. In script context `cwd`
is not on `sys.path` (only the script's own directory is), so without `PYTHONPATH` the script silently imports
a different branch's `bcwm` than the one under test. `PYTHONPATH` does take precedence over the editable
finder — verified 2026-11-27.

**Result: exit 0.** Totals line: `4 rows from 1 runs (ours/s0); flipped episodes: 10 of 120; flip signal: torso;
rule: torso_zz median<0.3 over last 100 (proxy: mean reward<0.1)` — the same rule string §3 quotes, so every row
pooled is on the current `bcwm.eval.flips.FLIP_RULE` and none was refused. Against `runs/g2/ours-s0/flips.json`
at absolute tolerance 1e-9, comparing **every** per-view field (`n`, `dropped`, `filtered`, `runs`, `row`,
`clustered`, `why`, `clustered_why`):

| view | verdict | `row` = (diff, lo, hi) | n |
|---|---|---|---|
| `all` | CONSISTENT | 0.800, 0.000, 2.000 | 4 |
| `covariate` | CONSISTENT | 1.000, −8.9e−16, 2.000 | 4 |
| `gap_only` | CONSISTENT | 1.000, 0.000, 2.000 | 4 |
| `strat_none` | CONSISTENT (**vacuous**) | — (n=0, no statistic) | 0 |
| `strat_some` | CONSISTENT | 0.800, 0.000, 2.000 | 4 |
| `unflipped` | CONSISTENT | 0.800, 0.000, 2.000 | 4 |

So the honest summary is **five substantive views plus one empty stratum**, never "all six views reproduce".
`strat_none` is the `flip_rate = 0` stratum §3 records as empty: reproducing it reproduces *the absence of
numbers*, which is not evidence of agreement, and the script labels it vacuous and leaves it out of the count.
`diag_win` is still `False` and every run-clustered CI is still `n/a (need at least 2 groups to resample runs,
got 1)` — §1 and §5 are unchanged by this check.

**What this does not show, stated plainly.** The agreement is partly **structural**. The views are recomputed
from the *same stored flip columns* by the *same seeded code* (the bootstraps are seeded, `seed=0`), so an exact
match is the expected outcome rather than an independent confirmation. What the check genuinely catches is a
changed rule, a changed view definition, or a corrupted/moved row — and in particular it catches rows scored
under the superseded `< 0.5 over the last 50` rule and **refuses to pool them** (exit 2) instead of silently
mixing two rules. What it **cannot** do is validate the original flip labels: that needs the per-episode
`torso_zz` traces or the checkpoints, and for g2 neither is on this machine (they stayed at
`/workspace/runs/g2/ours-s0`). Re-scoring labels requires a replay — `scripts/diag_flips.py` without
`--from-rows`. A label error made when the episodes were first scored would reproduce here perfectly.

Confidence: **high** that the recorded views are reproducible from the rows on the current rule (it is a
deterministic re-run, reported above). **None claimed** about the correctness of the labels themselves — this
check is structurally incapable of speaking to that.
