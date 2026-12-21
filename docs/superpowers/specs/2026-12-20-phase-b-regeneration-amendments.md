# Phase B regeneration: proposed amendments (none in force)

> **Status, 2026-12-20 (ruling R19): not adopted.** The author chose to run regeneration steps 1 to 4 as written
> (`docs/cloud.md`, "Regeneration prerequisite"). The proposals below are kept as a record; the "PROPOSED" headings
> are as written before that decision. Reviving one would need its own ruling.

2026-12-20. **None of this is in force.** Ruling R16 and the 2026-12-07 spec
(`docs/superpowers/specs/2026-12-07-mechanism-check-then-mixed-pilot-design.md`, "the B spec") stand as written, and
R18 in `docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md` says so. Each section below is a proposal for the
author to approve or reject. No proposal edits the text of the B spec's §4.4 pass rule or §5.3 win rule, and none has
been run. That is not the same as leaving the criterion in effect unchanged: proposal (a) relaxes it (see there), and
(c) would need a mapping of §4.4's run names. The author should read each in that light.

Background: the author reports that Runpod network volume `hxahiqo0cn` was deleted around 2026-12-06 (the repo cannot
confirm it), and chose on 2026-12-20 to regenerate the inputs in cheetah_run/medium (R18, `docs/cloud.md`
"Regeneration prerequisite"). Facts about what each input needs are from
`docs/superpowers/findings/2026-12-20-phase-b-inputs.md`. Costs here come only from the runbook; where it has none,
this file says "no runbook figure".

## (a) Skip g3a: PROPOSED — NOT ADOPTED

**The proposal.** Regenerate only the g2-type run and the ensemble cache entry, and read Phase B on g2's policy alone.

**What it saves.** The g3a-type `ours` run (`actor_es_patience=0`), plus `scripts/mechanism_check.py`'s g3a lines and
the two-run `--combine`, which the `--fallback` form replaces (`scripts/mechanism_check.py:17-19`, `:23`). Cost of the
saved run: no runbook figure. It does not save the dataset, the teacher, world model or support index, the
ensemble-arm run, or the g2-type run, because g2's checkpoints and the ensemble are what the one-policy reading still
needs.

**What it gives up.** R16's second policy. The pass rule says B passes only if the confidence interval lies above 0
"for **both** runs' policies" (B spec §4.4, `...design.md:123`), and g2's actor is frozen at 15k while g3a's never
froze, so dropping g3a also drops the only non-frozen policy in the check.

**This is a new decision, not R16's fallback.** The fallback's text, in R16
(`2026-10-23-bcwm-plan2-rulings.md:179-183`) and the B spec §4.3 (`...design.md:101-103`):

> If g3a's checkpoints are missing, B falls back to g2's policy alone, and the pass rule's "both policies" clause
> becomes "g2's policy". That fallback is written into the §3 ruling now, not chosen after the listing.

It was written for g3a's original checkpoints found missing by a read-only listing of the old volume; it is headed
"fixed before the volume listing" so that the choice is not made after seeing what survives. Neither text mentions
regeneration, cost, or choosing not to produce g3a. The trigger is the cause of the absence, not its mere appearance
in a listing. Today both g2's and g3a's checkpoints are gone. After g2 is regenerated and g3a is deliberately left
out, a listing will show g2 present and g3a absent, which looks like the fallback's state but is not: the absence is a
decision, not a find. The "both policies" clause would then be replaced by a choice, not by the ruling's trigger. No
Phase B data exists on regenerated runs, so nothing could be fitted to a result; the exposure is that a rule would be
changed because of cost, which is why the author should decide it and record it.

No proposal edits §4.4's text, and this one would not either; but it relaxes the criterion in effect. One of the two
required passes is dropped, and the "mixed" outcome (pass on one policy only) can no longer occur, because with one
run there is no split. That is a change in what B can conclude, not a drafting detail.

`mechanism_check.py --combine --fallback` prints `runs: 1 (fallback)` (`scripts/mechanism_check.py:246`), so its
output would label the result as R16's fallback, which this proposal says it is not. The new ruling would have to say
how that label is read.

Needs: author approval, recorded as a new ruling (R19 or later) that says Phase B is read on g2's policy alone because
g3a was not regenerated, and that this is not R16's missing-checkpoint fallback.

## (b) Build only the ensemble cache entry: PROPOSED — NOT ADOPTED

**The proposal.** Phase B needs the ensemble-arm run only for its cache entry (`scripts/mechanism_check.py:314` loads
`ensemble/<key>.pkl`; the run's own checkpoints and `metrics.jsonl` are not read). The `ensemble` key carries the
`ensemble` and `calibration` hashes, not the `agent` hash (`bcwm/pipeline/run.py:191`), and the ensemble is trained
before Phase 3 starts (`bcwm/pipeline/run.py:335-337` precedes `:349`). So a run that builds the entry without the
full agent training might do.

**Key equality, verified by computation at `253cd43` (2026-12-20).** `cache_keys` gives the same teacher, world_model,
support and ensemble keys for `ours` and `ensemble`, for `actor_es_patience` 4 and 0, and for `agent_steps` /
`eval_episodes` of 10000 / 1 and 100000 / 30. The ensemble key is
`cheetah_run-medium-s0-28acc9e2d3-0688a586ef-v35913f-d9eb3fc7b1-d3350a35bd-v040c42`.

**What is NOT tested.** Whether a reduced-step ensemble-arm run completes and writes the entry. Key equality says the
entry would be found; it does not show that a smaller `agent_steps` passes `Config`, warm-up and calibration
preconditions, or that the run reaches the point where the entry is written. No such run has been made. This file
gives no shortened command for that reason; the only single-run `run_arm.py` command for an ensemble-arm run in the
runbook set is the derived, full-size one in `docs/cloud.md` "Regeneration prerequisite", step 3. The pilot and
ablation launchers (`docs/cloud.md:968-970`, `:1102`) also run `ensemble`, but as part of multi-run launches.

**What it would save.** Part of an ensemble-arm run's agent training. How much: no runbook figure for a 100k-step or
reduced-step ensemble-arm run. Figures exist for an ensemble arm at other settings: the benchmark's projection for the
250k-step arm (`docs/cloud.md:284`) and "~$2.4 (≈ 4.2 h at $0.57/h)" in the flips file
(`docs/superpowers/findings/2026-11-12-cheetah-flips.md:72`). Neither is for this run, and nothing is rescaled here.

Needs: author approval, a local or small-scale check that the reduced run writes the entry, and a ruling recording
that the ensemble entry was built by a reduced run and why that is equivalent for Phase B.

## (c) Run Phase B in cheetah_run/mixed: PROPOSED — NOT ADOPTED

**The proposal.** Regenerate the artifacts in cheetah_run/mixed instead of cheetah_run/medium and run Phase B there.

**What would change in the B spec.** §4.3 (`...design.md:96-114`): the inputs are written as the cached
cheetah_run/medium world model and teacher "whose keys match R14", and as g2's and g3a's checkpoints under
`/workspace/runs`; with mixed there is no R14 key to match and no g2 / g3a pair to name, so the list of inputs would
be rewritten for the new setting. §8 (`...design.md:207-213`): "B is measured in cheetah_run/medium (where the cached
artifacts are)" would become cheetah_run/mixed, and its remark that the mechanism is assumed to transfer to the mixed
setting would need rewording. It would not edit §4.4 (the statistic and pass rule) or §5.3, but §4.4 names its runs
"(g2, g3a)", so a ruling would also have to map those names onto the new mixed runs.

**The gain.** Phase A is in mixed (B spec §5.1, `...design.md:164`), so the rebuilt seed-0 world model, teacher,
support index and ensemble could serve both Phase B and Phase A's seed 0. Cache keys carry the seed
(`bcwm/pipeline/run.py:184`) and Phase A needs seeds 0-2 (B spec §5.2, `...design.md:170`), so seeds 1 and 2 would
still need their own artifacts. In the chosen plan (medium), none of the rebuilt artifacts can serve A.

**The risks.**
- The Drive fetch has been rate-limited before (`docs/cloud.md:150-154`, and the B spec §5, `...design.md:160`). Mixed
  is the Drive folder `medium_replay` (`docs/cloud.md:142-143`), and the runbook's fetch table lists `cheetah_run`
  `mixed` (`docs/cloud.md:144-145`); the Hugging Face mirror path in the runbook is documented for
  `cheetah_run/medium` only (`docs/cloud.md:155-159`).
- No R14 comparison run exists there, so nothing recorded in mixed anchors a regenerated run, unlike medium, where run
  A, G1, g2 and g3 give surviving records to compare against (not to read together; see R18).
- The B spec chose medium for B because the artifacts were there (§6, §8); that reason is gone, but so is the existing
  comparison.

**Costs.** No runbook figure.

Needs: author approval, a new ruling changing the B spec's §4.3 and §8 setting (and recording that §4.4's text is
unchanged), a mapping of §4.4's "(g2, g3a)" onto the new mixed runs, and a decision on the data copy for mixed.
