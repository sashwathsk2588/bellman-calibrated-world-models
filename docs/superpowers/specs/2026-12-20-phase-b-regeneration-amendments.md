# Phase B regeneration: proposed amendments (none in force)

2026-12-20. **None of this is in force.** Ruling R16 and the 2026-12-07 spec
(`docs/superpowers/specs/2026-12-07-mechanism-check-then-mixed-pilot-design.md`, "the B spec") stand as written, and R18
in `docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md` says so. Each section below is a proposal for the author to
approve or reject. None changes the B spec's §4.4 pass rule or §5.3 win rule, and none has been run.

Background: the author reports that Runpod network volume `hxahiqo0cn` was deleted around 2026-12-06 (the repo cannot
confirm it), and chose on 2026-12-20 to regenerate the inputs in cheetah_run/medium (R18, `docs/cloud.md` "Regeneration
prerequisite"). Facts about what each input needs are from
`docs/superpowers/findings/2026-12-20-phase-b-inputs.md`. Costs here come only from the runbook; where it has none, this
file says "no runbook figure".

## (a) Skip g3a: PROPOSED — NOT ADOPTED

**The proposal.** Regenerate only the g2-type run and the ensemble cache entry, and read Phase B on g2's policy alone.

**What it saves.** The g3a-type `ours` run (`actor_es_patience=0`), plus `scripts/mechanism_check.py`'s g3a lines and the
two-run `--combine`, which the `--fallback` form replaces (`scripts/mechanism_check.py:16-18`, `:22`). Cost of the saved
run: no runbook figure. It does not save the dataset, the teacher, world model or support index, the ensemble-arm run, or
the g2-type run, because g2's checkpoints and the ensemble are what the one-policy reading still needs.

**What it gives up.** R16's second policy. The pass rule says B passes only if the confidence interval lies above 0 "for
**both** runs' policies" (B spec §4.4, `...design.md:123`), and g2's actor is frozen at 15k while g3a's never froze, so
dropping g3a also drops the only non-frozen policy in the check.

**This is a new decision, not R16's fallback.** The fallback's text, in R16 (`2026-10-23-bcwm-plan2-rulings.md:179-183`)
and the B spec §4.3 (`...design.md:101-103`):

> If g3a's checkpoints are missing, B falls back to g2's policy alone, and the pass rule's "both policies" clause becomes
> "g2's policy". That fallback is written into the §3 ruling now, not chosen after the listing.

It was written for g3a found missing by a read-only listing while g2's checkpoints exist; it is headed "fixed before the
volume listing" so that the choice is not made after seeing what survives. Neither text mentions regeneration, cost, or
choosing not to produce g3a. Today both g2's and g3a's checkpoints are gone, so the state in which the fallback fires (g2
present, g3a absent) is not the state the author is in. If the author regenerates g2 and does not regenerate g3a, the
"both policies" clause would be replaced by a choice, not by the ruling's trigger. No Phase B data exists on regenerated
runs, so nothing could be fitted to a result; the exposure is that a rule would be changed because of cost, which is why
the author should decide it and record it.

This proposal does not alter §4.4: it would leave the rule's text as written and add a ruling saying which runs it is
read on.

Needs: author approval, recorded as a new ruling (R19 or later) that says Phase B is read on g2's policy alone because g3a
was not regenerated, and that this is not R16's missing-checkpoint fallback.

## (b) Build only the ensemble cache entry: PROPOSED — NOT ADOPTED

**The proposal.** Phase B needs the ensemble-arm run only for its cache entry (`scripts/mechanism_check.py:308` loads
`ensemble/<key>.pkl`; the run's own checkpoints and `metrics.jsonl` are not read). The `ensemble` key carries the
`ensemble` and `calibration` hashes, not the `agent` hash (`bcwm/pipeline/run.py:191`), and the ensemble is trained before
Phase 3 starts (`bcwm/pipeline/run.py:335-337` precedes `:349`). So a run that builds the entry without the full agent
training might do.

**Key equality, verified by computation at `253cd43` (2026-12-20).** `cache_keys` gives the same teacher, world_model,
support and ensemble keys for `ours` and `ensemble`, for `actor_es_patience` 4 and 0, and for `agent_steps` /
`eval_episodes` of 10000 / 1 and 100000 / 30. The ensemble key is
`cheetah_run-medium-s0-28acc9e2d3-0688a586ef-v35913f-d9eb3fc7b1-d3350a35bd-v040c42`.

**What is NOT tested.** Whether a reduced-step ensemble-arm run completes and writes the entry. Key equality says the
entry would be found; it does not show that a smaller `agent_steps` passes `Config`, warm-up and calibration
preconditions, or that the run reaches the point where the entry is written. No such run has been made. This file gives no
shortened command for that reason; the only command in the runbook set for an ensemble-arm run is the derived, full-size
one in `docs/cloud.md` "Regeneration prerequisite", step 3.

**What it would save.** Part of an ensemble-arm run's agent training. How much: no runbook figure (none exists for an
ensemble-arm run at any step count).

Needs: author approval, a local or small-scale check that the reduced run writes the entry, and a ruling recording that
the ensemble entry was built by a reduced run and why that is equivalent for Phase B.

## (c) Run Phase B in cheetah_run/mixed: PROPOSED — NOT ADOPTED

**The proposal.** Regenerate the artifacts in cheetah_run/mixed instead of cheetah_run/medium and run Phase B there.

**What would change in the B spec.** §4.3 (`...design.md:96-114`): the inputs are written as the cached cheetah_run/medium
world model and teacher "whose keys match R14", and as g2's and g3a's checkpoints under `/workspace/runs`; with mixed there
is no R14 key to match and no g2 / g3a pair to name, so the list of inputs would be rewritten for the new setting. §8
(`...design.md:207-213`): "B is measured in cheetah_run/medium (where the cached artifacts are)" would become
cheetah_run/mixed, and its remark that the mechanism is assumed to transfer to the mixed setting would need rewording. It would not touch §4.4 (the statistic and pass rule) or §5.3.

**The gain.** Phase A is in mixed (B spec §5.1, `...design.md:164`), so the rebuilt world model, teacher, support index and
ensemble could serve both B and A. In the chosen plan (medium) they cannot serve A, and A would need its own rebuild.

**The risks.**
- The Drive fetch has been rate-limited before (`docs/cloud.md:149-153`, and the B spec §5, `...design.md:160`). Mixed is
  the Drive folder `medium_replay` (`docs/cloud.md:141-142`), and the runbook's fetch table lists `cheetah_run` `mixed`
  (`docs/cloud.md:143-144`); the Hugging Face mirror path in the runbook is documented for `cheetah_run/medium` only
  (`docs/cloud.md:154-158`).
- No R14 comparison run exists there, so nothing recorded in mixed anchors a regenerated run, unlike medium, where run A,
  G1, g2 and g3 give surviving records to compare against (not to read together; see R18).
- The B spec chose medium for B because the artifacts were there (§6, §8); that reason is gone, but so is the existing
  comparison.

**Costs.** No runbook figure.

Needs: author approval, a new ruling changing the B spec's §4.3 and §8 setting (and recording that §4.4 is unchanged),
and a decision on the data copy for mixed.
