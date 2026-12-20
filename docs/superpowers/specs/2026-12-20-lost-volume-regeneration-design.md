# Lost volume: truthful docs, a cheaper regeneration, and a preflight — Design

2026-12-20. Author's decisions are marked **(author)**; everything else is the designer's call, marked **(call)**.
This is a short design. It does not replace `2026-12-07-mechanism-check-then-mixed-pilot-design.md` ("the B spec"):
that spec's §4 rules and ruling R16 stand unchanged.

## 1. Intent and why

**(author)** The Runpod network volume `hxahiqo0cn` was deleted around 2026-12-06. With it went every input of
Phase B (the mechanism check), the trace re-score and the coverage check: the g2 / g3a / g3b checkpoints, the cached
world model, teacher, support and ensemble, the run A / G1 `zz_sigma*.npz` traces, the cheetah_run/medium data copy
and the code bundle. Only the CSVs, `metrics.jsonl` and logs under `runs/` survive in the repo. The deletion cannot be
confirmed from the repo; it is recorded here on the author's word.

The repo is public and is being read by RL researchers. Its runbook and checklist still describe the volume as
present, so they currently tell a reader, and the author, to run steps that cannot run. The B spec chose Phase B
because "nothing is trained" (§4.3, §6); that is no longer true, and the author will pay for a regeneration. This
session makes the docs true, makes that regeneration as small as the fixed rules allow, and makes a missing input
cost seconds rather than Pod-hours.

## 2. Goals, non-goals, anti-goals

Goals
- A recorded baseline: a local `.venv` and the exact test counts at `253cd43`.
- `docs/cloud.md` and the author run checklist say the volume is gone, which steps that blocks (0 mechanism check,
  1 trace re-score, 3 coverage), and what must be regenerated first, with commands taken verbatim from the existing
  runbook and costs taken from the runbook's own figures.
- A rulings-ledger entry for the loss: decision — why — cost if wrong.
- A preflight that checks every input Phase B and the coverage check need, before any measurement starts.
- Two proposed amendments, written down and **not adopted**, for the author to approve or reject (§5).

Non-goals
- Any GPU or cloud run, any Runpod call. The author launches paid steps.
- Phase A implementation. See §6.
- Pushing, merging to `main`, or rewriting history.

Anti-goals
- Any change to the §4.4 pass rule, the §5.3 win rule, or R16's wording. A regeneration that quietly changes what
  the rule is read on is a forking path.
- An invented cost or runtime. Where the runbook has no figure, the docs say so.
- A doc that reads as if the regenerated runs *are* the R14 runs. They are new runs from the same config and seed.

## 3. Constraints

- Training packages never import the simulator (`tests/test_import_boundaries.py`).
- No `Config` field, hash group, `cache_keys()` or `ARTIFACT_VERSION` change. If one turns out to be needed, the
  work stops and the author is asked.
- Tests for the preflight run on CPU with `tmp_path` fixtures and no simulator.
- Commits carry the author's identity only: no `Co-Authored-By`, no AI attribution.

## 4. Approaches considered

| | Approach | Trade-off | |
|---|---|---|---|
| **1** | **Regenerate in cheetah_run/medium** | **R16 and the B spec's §4 stay verbatim; every command already exists in the runbook. Cost: the rebuilt world model, teacher, support and ensemble are not reusable by Phase A, which is in cheetah_run/mixed.** | **chosen (author)** |
| 2 | Regenerate in cheetah_run/mixed and run B there | One rebuild serves B and A. Changes the B spec's §4.3 setting (not the §4.4 rule), needs a new ruling, depends on a Drive fetch that has been rate-limited before, and has no R14 run to compare against. | written as a flagged amendment (§5) |
| 3 | Drop B and go straight to A | Saves the medium rebuild. Abandons the gate the author put in front of A; A may reproduce the R14 tie with no mechanism evidence. | rejected: contradicts the B spec's §6 |

**(author)** picked 1, with 2 written up as a flagged amendment.

## 5. The design

**Step 0, baseline (exp-ops).** `.venv` in the main checkout from Python 3.11 with `constraints.txt`; the default
gate, then the full non-`sim` suite. Exact counts reported. Nothing merges before this.

**Step 1a, what B strictly needs (analyst, read-only).** From the code, not the docs: which cache entries, run
directories, checkpoints, `metrics.jsonl` rows and dataset files `scripts/mechanism_check.py` and
`scripts/check_coverage.py` read; which runbook commands produce each one; and what the runbook says each costs.
Known so far **(call, to be confirmed by the analyst)**: `mechanism_check.py` loads the `world_model`, `support` and
`ensemble` cache entries, the run's `ckpt_*.pkl`, a `mean_len` row per checkpoint, and the dataset for the held-out
windows. An `ours` run looks the ensemble up; the B spec §4.3 says it was the g3b (ensemble-arm) run that trained it.

**Step 1b, docs (one writer).** The checklist, `docs/cloud.md`, and a new ruling in
`docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md`. "Run on existing artifacts" becomes a regeneration
prerequisite. The trace re-score section says the run A / G1 traces can only be recreated by re-running those GPU
steps, and states whether that is still worth doing under the B spec **(call: present it as an open author
decision with the evidence, not as decided)**. The same writer produces
`docs/superpowers/specs/2026-12-20-phase-b-regeneration-amendments.md`, holding two proposals marked
**PROPOSED — NOT ADOPTED**:
- *Minimal set.* The smallest artifact set R16's rule can be read on, from Step 1a. R16 already fixes a g2-only
  fallback for missing g3a checkpoints; the proposal must say plainly whether choosing not to regenerate g3a is the
  same thing as that fallback or a new decision, and it does not touch §4.4.
- *Mixed.* Approach 2 above, with what it would change in the B spec and what ruling it would need.

**Step 2, preflight (one writer, test-first).** `scripts/mechanism_check.py --dry-run` exists, but it returns before
the dataset is touched and says nothing about whether the checkpoints carry a Bellman head and calibrator.
`scripts/check_coverage.py` has no dry run at all. **(call)** Extend the first to also check that the dataset
directory resolves and to report, per checkpoint, whether a head and calibrator are present; add an equivalent
`--dry-run` to the second. Reporting usable-checkpoint counts is information only: the "fewer than 2 usable
checkpoints does not pass" rule stays where it is, in the statistic. Module docstrings are updated with the code.
`scripts/rescore_traces.py` is left alone unless Step 1b's open decision is settled in favour of re-running.

**Step 4, integration and audit.** Lane branches merge into `consolidate-2026-12-20`; the full non-`sim` suite runs
on the merged tree; the auditor reviews spec compliance, simulator-import leakage, cache-key changes and drift
against the B spec's §4. The author gets the branch name and the merge / push commands. Nothing is pushed.

## 6. Phase A preparation is skipped **(call, accepted by the author with the design)**

The B spec's §5 says "this spec's plan builds B only" and gives A its own spec once B passes. "Mixed" is a V-D4RL
dataset (the Drive folder `medium_replay`) that `bcwm/data/vd4rl.py` and `scripts/fetch_vd4rl.sh` already handle, so
there is no dataset-mixing code to write, and new config arms would add `Config` fields and move cache keys before
B's verdict exists.

## 7. Left to the builder

- The wording and placement of the doc changes, within §5.
- The dry-run's output format, matching the existing `dry run OK:` line.
- How the two scripts share the new checks (`mechanism_check.py` already imports `check_coverage`).

## 8. Load-bearing assumption

That a regenerated cheetah_run/medium run is an acceptable stand-in for the R14 run R16 names. The rule is read on
"the run's" checkpoints and its own logged `mean_len`, so it is well defined on a new run, but the new run's
`mean_len` values and flip pattern will differ from the surviving `runs/g2` and `runs/g3` records. The ruling written
in Step 1b states this, so nobody later reads the surviving `metrics.jsonl` next to new checkpoints.
