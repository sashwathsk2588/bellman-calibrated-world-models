# Powered Diagnostic Run Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Consolidate the converged flip/coverage/diagnostic work onto one branch, close the two real defects left in it, and hand the author a run specification that can actually test the pre-registered hypothesis.

**Architecture:** No new subsystem. The wave's implementation is already written and already converged — `flips` @ `430c1b1` is a strict superset of `coverage-finish`/`diag-flips` @ `823cb55`, and all three contain `95b49a2` and `0ab148b`. What remains is consolidation, two defect fixes, one test-gap closure from the rulings ledger, a local re-score that costs seconds, and a written run spec. The scientific blocker is a decision, not code.

**Tech Stack:** Python 3.11, JAX / Flax / Optax, pytest. No simulator import in training code.

**Spec:** `docs/superpowers/2026-11-26-next-gpu-step-memo.md` (lead, 2026-11-26)

## Global Constraints

- Always `.venv/bin/python`, never bare `python`/`python3`.
- **No agent launches GPU or Runpod work.** Pod use is the author's call (CLAUDE.md "Scope"). Tasks that need a pod produce the exact command and stop.
- `tests` is the only teammate that runs pytest, one run at a time (8 GB RAM). Default selection: `tests/test_config.py tests/test_stopping.py tests/test_pipeline.py tests/test_import_boundaries.py`.
- **Per-worktree test runs must use `python -m`, and the `-m` is load-bearing.** No worktree has its own `.venv`;
  `bcwm` exists only in the main checkout's venv as a setuptools editable install whose finder is **appended** to
  `sys.meta_path` (`__editable___bcwm_0_1_0_finder.py:76`), i.e. after `PathFinder`. So the only correct form is

      cd <absolute worktree path> && .venv/bin/python -m pytest <args>

  which puts cwd on `sys.path` ahead of the editable finder and imports the worktree's `bcwm`. A bare `pytest`
  binary, or any invocation without `-m`, leaves cwd off `sys.path`, so the editable finder serves the **main
  checkout's** `bcwm` — a green run that proves nothing about the change under test. Verified empirically
  2026-11-27 (`tests`, reproduced by the lead): with `-m` → `.worktrees/coverage/bcwm/__init__.py`; isolated →
  `/Documents/QRLWorld/bcwm/__init__.py`.
- **`PYTHONPATH` is required for a *script* run and redundant for a `-m` run. The two forms differ.** This was
  disputed between `tests` and `impl-a`; both were right about their own invocation, and the lead was wrong to
  generalise one to the other. Measured 2026-11-27 from `.worktrees/flips`:

  | invocation | `sys.path[0]` | resolves `bcwm` to |
  |---|---|---|
  | `python -m pytest …` | cwd | `.worktrees/flips/bcwm` ✓ |
  | `python scripts/x.py` | `<worktree>/scripts` | **main checkout's** `bcwm` ✗ |
  | `PYTHONPATH=<worktree> python scripts/x.py` | `<worktree>/scripts` | `.worktrees/flips/bcwm` ✓ |

  Under `-m`, cwd lands on `sys.path` and `PathFinder` wins. Under a script run, `sys.path[0]` is the **script's
  own directory**, the worktree root is absent, and the appended editable finder serves the main checkout — whose
  branch does not even contain `bcwm/pipeline/flip_report.py`. So: pytest selections need only `-m`; anything run
  as `python scripts/…` from a worktree needs `PYTHONPATH=<worktree>`.
- **`bcwm/pipeline/flip_report.py` does not exist on `coverage-diagnostic`**, the main checkout's branch (absent on
  disk and untracked at HEAD). So Tasks 2 and 3 cannot be tested from the main checkout at all, and the four-file
  default selection must be run on the consolidation branch. Anyone fingerprinting a baseline for these tasks must
  do it against `flips` @ `430c1b1` or a worktree on it, never the main checkout.
- `review` gates every diff against the CLAUDE.md hard invariants and `docs/superpowers/plans/*-rulings.md` before merge.
- Training packages (`data`, `teacher`, `world_model`, `support`, `calib`, `stopping`, `agent`) may not import `bcwm.envs`, `bcwm.eval`, `dm_control` or `mujoco`.
- Every `Config` field belongs to exactly one hash group; express dependencies with `DEPENDS_ON`, never a second group.
- **No task in this plan changes hashing or key composition**, so no cached artifact is invalidated. If that changes, say so explicitly and bump the group's `ARTIFACT_VERSION`.
- Never delete a cache without asking.
- Module docstrings carry the design rationale: update the docstring with the change.

## Consolidation — `integration-2026-11-27` @ `8a6bbd5` (lead, 2026-11-27)

> **SHA history** (the branch moved three times after the first merge, each verified non-code):
> `49c90c2` first merge of all three tasks → `021709d` +`42ce53f` (docs: G1's trace path) → `8a6bbd5`
> +`ed6b022` (comments only: impl-c's corrected rationale). `bcwm/` is byte-identical across all three,
> so the fingerprint and every invariant finding carry forward without re-measurement.

All three tasks are committed, certified green by `tests` on their committed trees, and gated **PASS** by
`review`: impl-a `flips` @ `d8cb19d` (15/15), impl-b `diag-flips` @ `24c50a7` (17/17), impl-c `coverage-finish`
@ `eacd896` (64/64).

`review` then found what neither impl teammate could see from inside its own worktree: **impl-b's and impl-c's
diffs conflict in both files** — both insert immediately after `_ci` at `:76`, and both edit the same import
block. Confirmed with `git merge-tree`. The consequence mattered more than the conflict: a conflicted tree cannot
be fingerprinted, so **nobody had measured the merged result**.

Resolved on a new additive branch (no existing branch moved, nothing deleted): `flips` → merge `diag-flips`
(clean) → merge `coverage-finish` (2 conflicts, both disjoint, both sides kept — `_md_cell` *and*
`run_cluster_labels`, `import math` *and* `import re`, both names in the import block). Verified after
resolution: no bare `_groups` reference remains, `_n_groups` intact, both files compile.

**Merged-tree fingerprint — the check `review` said was missing:**

| | value | required |
|---|---|---|
| `SUMMARY_SHA` | `4809b7bc894fc75e` | baseline, unchanged ✓ — the real value gate |
| `REPORT_SHA` | `4478eaeab3c41bb0` | impl-b's permitted value ✓ |
| labels | `str`, 6 distinct | strings, not tuples ✓ |

So the merge introduced no value change. `tests` runs the four-file default selection on this branch; the merge to
`main` and any branch deletion remain the author's call.

## Follow-ups still open

**Two sources of the G1 path error are still wrong in-tree** (found by `review` after impl-a's fix). impl-a
*named* both sources in its correction but did not change them, so the trap is still armed for a direct reader:
- `docs/superpowers/findings/2026-11-12-cheetah-flips.md:134` — still gives the parent `/workspace/runs/bc_g1`.
  This is the file `cloud.md` points readers to for the sweeps, so following that pointer still produces the
  "no `.npz`, looks like the traces were cleaned" failure.
- `scripts/bc_frozen_latents.py:46` — still gives the parent, and now **contradicts its own `:42`**, which says
  `runs/bc_g1/s0`. One docstring, two paths. CLAUDE.md's "docstrings are kept current" rule covers this one.

Both are one-line, docs/docstring only, and touch neither `bcwm/` nor `tests/`, so neither disturbs the fingerprint.

**A limit on documentary verification, worth carrying forward.** `review` observed that its original PASS on
"G1's path has no `/s0`" was *right about the wrong thing*: it verified the claim matched its cited source, and
the source was itself wrong. No amount of document-reading could have caught it — only the volume listing did.
Several other PASS findings rest on the same kind of verification, so consistency-with-source is not truth.

## Follow-up left open (not folded into the merge, deliberately) — CLOSED

**CLOSED** by `7eb14e7` (fix) and `88c0936` (test): `_corr_cell` (`bcwm/pipeline/flip_report.py:206-208`) now escapes
`clustered_why` with `_md_cell`, pinned by
`tests/test_flip_report.py::test_corr_row_cell_count_matches_header_when_the_reason_has_a_pipe`. The note below is
kept as history and describes the code before that fix.

`review`'s non-blocking nit: impl-b hardened two of three free-text interpolation sites. `_corr_cell`
(`bcwm/pipeline/flip_report.py:206-208`) still interpolates `clustered_why` unescaped into a 5-cell row —
`review` probed it and a pipe in that message does add a separator. **Not reachable today** (no current
`_safe`/`ValueError` message contains a pipe), which is the same condition as the `why` cells impl-b *did*
harden, so it is defense-in-depth rather than a live defect. It was kept out of the merge on purpose: folding an
ungated line in would have destroyed the one proof that matters here — that the merged tree's SHAs equal the
gated trees'. It belongs in a follow-up commit on top, gated normally.

## Team Rules Adopted During Execution

- **Commit, or stop editing and say so, BEFORE requesting a test run.** `tests` md5-pinned a run and caught
  `bcwm/pipeline/flip_report.py` changing *during* it (`a544cd8` → `f28aa2b`). Python imports at collection, so
  that "17 passed" certified a file no longer on disk. A serial queue buys nothing if the tree moves under the
  runner. `tests` now reports before/after checksums on every run, so a raced result is visible rather than
  silently certified.
- **A collection-time RED proves only that the seam is missing.** `impl-c`'s first RED died at import, so neither
  test body ran. A second, different RED once the assertions first execute is normal progress, not a regression.
- **Fingerprint against `flips` @ `430c1b1`, never the main checkout** (see the constraint above on
  `flip_report.py` being absent there).

## Already Resolved — Do Not Redo

The memo lists `scripts/bc_frozen_latents.py:45-46` as "queued for fix" (it asserted no `--save-dir` was
passed and no traces survive). **That is already fixed** on `flips` @ `430c1b1`: the file now states that both
runs passed `--save-dir` and that a re-score needs reading the volume rather than a GPU rerun. Verified in this
plan's preparation. No task reopens it; it is listed here because the memo predates the fix.

## Review Focus

Five conditions the memo implies that no current test exercises, most likely to bite first:

1. A covariate label containing a markdown pipe silently emits a 6-cell row against a 5-cell header (`flip_report.py:59` → `:189`). Numbers are unaffected, so this fails silently in the rendered report only.
2. The clustered CI receives cluster labels nothing pins (`plan2-rulings.md` (the deferred minor reading "no test pins the cluster labels passed to the clustered CI" — at `:136` on `flips`, `:90` on the shorter `coverage-diagnostic` copy; cite the text, not the line)); a mislabelled cluster yields a confidently wrong interval rather than an error.
3. A single contributing run makes every run-clustered CI undefined ("need at least 2 groups"), and the row bootstrap still returns a number — so the report can show a pass beside an undefined honest interval.
4. A frozen actor makes four eval seeds look like four policies; effective n is 1 and nothing in the row schema says so.
5. Old and new `flip_rate` are incomparable in no guaranteed direction (threshold 0.5 → 0.3, tail 50 → 100, acting oppositely); pooling them across the rule boundary is the failure `rescore_flips.py` exists to refuse.

---

## Gate 0 — DECIDED 2026-11-27 by the author: keep (a), report the clustered interval beside it

**Ruling.** `diag_win` stays on the **row** bootstrap and remains the pre-registered verdict, exactly as written.
The **run-clustered** interval is reported alongside it as a **declared secondary**, never as a gate.

**Why.** `plan2-rulings.md:75` fixes ρ(bellman, gap) − ρ(latent, gap) as the pre-registered statistic and records
that redefining it is a separate call. Changing the gate after seeing g2 is what pre-registration exists to forbid.
Reporting the honest interval beside the verdict costs nothing and hides nothing.

**Cost if wrong.** Two numbers to explain in the write-up, and a reader who mistakes the secondary for the gate.
Both are presentation risks, not inference risks. No gate changes, so no run becomes a pass that was not one.

Task 6 is unblocked. The original framing of the decision is kept below for the record.

Not an agent decision. `diag_win` (`bcwm/pipeline/pilot.py:71-73`, used at `:343`) is

```python
return bool(diag_diff[0] > DIAG_DIFF_MIN and diag_diff[1] > 0)   # DIAG_DIFF_MIN = 0.2
```

where `diag_diff` comes from the **row** bootstrap `rho_diff_ci`, not from `rho_diff_ci_clustered`. So the pre-registered gate can pass while the honest run-clustered interval is undefined or straddles zero. On g2 it shut anyway (diff 0.800 clears 0.2; row-bootstrap lower end exactly 0.000), but on a 2-run pass it could pass on the wrong interval.

`docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md:75` records that ρ(bellman, gap) − ρ(latent, gap) is the pre-registered statistic and that **redefining it is a separate call**. The lead deliberately did not change it: altering a pre-registered rule mid-stream is what pre-registration forbids.

The author picks one, before the run, and it is recorded as a ruling with its cost-if-wrong:

- **(a) Leave `diag_win` on the row bootstrap.** Honest to the pre-registration. Cost if wrong: a published pass resting on an interval that ignores run clustering.
- **(b) Switch `diag_win` to the clustered CI.** Statistically honest. Cost if wrong: the decision rule changed after seeing g2 — exactly what pre-registration exists to forbid.
- **(c) Keep (a) as the pre-registered verdict and report the clustered interval beside it as a declared secondary.** Cost if wrong: two numbers to explain; no gate changes.

Tasks 1-5 do not depend on this and proceed now.

---

## Task 1: Consolidate the converged line onto one branch

**Owner:** `review` (verification) with the lead (branch operations). No impl teammate edits here.

**Files:**
- Modify: none. Branch topology only.

**Interfaces:**
- Produces: a single integration branch at `430c1b1`'s content that Tasks 2-5 branch from, and a recorded statement of which branches are retired.

- [ ] **Step 1: Prove the superset claim before moving anything**

Run:
```bash
git merge-base --is-ancestor 823cb55 430c1b1 && echo "823cb55 is an ancestor of 430c1b1"
git log --oneline 430c1b1..823cb55   # expect: empty
git diff --stat 823cb55 430c1b1      # expect: only the bc_frozen_latents doc fix
```
Expected: `823cb55` is an ancestor, no commits the other way, one doc file changed.

- [ ] **Step 2: Confirm the duplicated commits are cherry-picks, not divergent work**

`git log --graph --all` shows pairs (`4b117ba`/`430c1b1`, `614282d`/`7746052`, `3513b44`/`8d4f76a`, `23fee5f`/`4c8160f`, `8010eb3`/`642e38f`, `675b5f4`/`bc9b161`, `57fd096`/`1000640`). Run `git range-diff` on each pair and record any pair whose content differs. A differing pair stops this task and is reported — it means real work sits only on the duplicate.

- [ ] **Step 3: Report, do not merge**

Write the finding to the lead: which branch is the superset, which are retired, and whether any `range-diff` pair carried unique content. Branch deletion and the merge to `main` are the author's call, not an agent's. Do not delete a branch in this step.

- [ ] **Step 4: Commit**

Nothing to commit — topology verification only. Record the result in the task notes.

**RESULT (verified 2026-11-27, lead):** `823cb55` is an ancestor of `430c1b1`; the only difference between them is
`scripts/bc_frozen_latents.py` (+5/−3), the doc fix. All seven duplicated pairs — `4b117ba`/`430c1b1`,
`614282d`/`7746052`, `3513b44`/`8d4f76a`, `23fee5f`/`4c8160f`, `8010eb3`/`642e38f`, `675b5f4`/`bc9b161`,
`57fd096`/`1000640` — have **identical `git patch-id`s** (different trees, same change: cherry-picks on different
bases). **No unique work sits on any duplicate; consolidating onto `430c1b1` loses nothing.** `coverage-finish`
and `diag-flips` fast-forward to `430c1b1` cleanly. Branch deletion remains the author's call.

---

## Task 2: Fix the unescaped pipe in the covariate label

**Owner:** `impl-b` (diagnostic report surface), in its own worktree.

**Files:**
- Modify: `bcwm/pipeline/flip_report.py:59` (the `VIEWS` covariate label) and/or `:187,189` (the row formatter)
- Test: `tests/test_flip_report.py`

**Interfaces:**
- Consumes: `build_flip_report`, `rho_diff_stats`, `VIEWS` and the `synthetic_rows` helper already in `tests/test_flip_report.py`.
- Produces: no signature change. The rendered row for the covariate view has the same cell count as its header.

- [ ] **Step 1: Write the failing test**

```python
import re

def _cell_seps(row: str) -> int:
    """Cell separators = pipes NOT backslash-escaped. A `\|` renders as a literal pipe inside a cell."""
    return len(re.findall(r"(?<!\\)\|", row))

def test_covariate_row_cell_count_matches_header():
    """A label containing a markdown pipe must not add a cell (flip_report.py:59 -> :189)."""
    md = build_flip_report(synthetic_rows())
    lines = [l for l in md.splitlines() if l.startswith("|")]
    header = next(l for l in lines if "metric" in l or "view" in l)
    n = _cell_seps(header)
    for row in lines:
        if "covariate" in row:
            assert _cell_seps(row) == n, f"covariate row has {_cell_seps(row)} cells, header has {n}"
```

**Why unescaped and not `row.count("|")`:** the fix is `\|`, which *precedes* the pipe rather than removing it, so
a raw character count is unchanged by a correct fix and the test would stay RED forever. Measured: the escaped row
has raw count 4 and unescaped count 3. `tests` caught this contradiction in the plan's first draft.

- [ ] **Step 2: Run test to verify it fails**

Ask `tests` to run: `.venv/bin/python -m pytest tests/test_flip_report.py::test_covariate_row_cell_count_matches_header -v`
Expected: FAIL — the covariate row carries one extra pipe.

- [ ] **Step 3: Escape the pipe at the single point that renders it**

Escape in the formatter (`_corr_cell`'s caller at `:187,189`) rather than editing the label string, so any future
label containing `|` is also safe. Replace `|` with `\|` in the label as it is interpolated, via one small helper
in `flip_report.py`. Do not change any number, any view's definition, or `VIEWS`' keys — the `:59` label text
stays exactly as it is, because its `|` is real notation ("partial ρ *given* flip_rate").

**Two pre-existing assertions pin the raw label and must move with the fix** (found by `impl-b`):
`tests/test_flip_report.py:67` (`f"| {VIEWS['covariate'][0]} |" in text[post:]`) and `:179`
(`for label, *_ in VIEWS.values(): assert f"| {label} |" in post`). Update both to compare against the escaped
label **through the same helper**, so there is one source of truth for the escaping. That makes those two
assertions partly tautological, which is fine: `test_covariate_row_cell_count_matches_header` is the independent,
non-tautological guard on row shape, and these two keep pinning that the label still renders at all.

- [ ] **Step 4: Run tests to verify they pass**

Ask `tests` to run: `.venv/bin/python -m pytest tests/test_flip_report.py -v`
Expected: PASS, including the pre-existing tests.

- [ ] **Step 5: Update the module docstring and commit**

```bash
git add bcwm/pipeline/flip_report.py tests/test_flip_report.py
git commit -m "fix(flip_report): escape the pipe in the covariate label so the row matches its header"
```

---

## Task 3: Pin the cluster labels passed to the clustered CI

**Owner:** `impl-c` (closes the gap recorded at `plan2-rulings.md` (the deferred minor reading "no test pins the cluster labels passed to the clustered CI" — at `:136` on `flips`, `:90` on the shorter `coverage-diagnostic` copy; cite the text, not the line)).

**Files:**
- Modify: `tests/test_flip_report.py` (or `tests/test_pilot.py`, wherever `rho_diff_ci_clustered` is reached)
- Test: same file

**Interfaces:**
- Consumes: `rho_diff_ci_clustered` from `bcwm.eval.diagnostic`; `synthetic_rows(n_runs, per_run, seed)`.
- Produces: `run_cluster_labels(rows) -> list[str]` returning the **same `arm/s<seed>` strings `_groups` returns
  today** (`bcwm/pipeline/flip_report.py:79-81`) — a thin wrapper/rename, no value change.

> **CORRECTION (2026-11-27, found by `review` before implementation).** This plan's first draft specified
> `run_cluster_labels(rows) -> list[tuple[str, int]]`. **That is a value-changing bug — do not implement it.**
> `_groups`' docstring records that strings are deliberate: "`_cluster_rows` would split tuple labels apart."
> `bcwm/eval/diagnostic.py:302` does `np.asarray(groups, dtype=object).reshape(-1)`, so 60 tuple labels flatten to
> 120 scalars and `:303-304` raises `ValueError: groups must have the same length as the data, got 120 labels for
> 60 rows`. That is then swallowed by `_safe` (`flip_report.py:87-93`), which sets `clustered = None` — so the
> report does not crash, it silently turns **all six** clustered CIs into `n/a`. Measured on `synthetic_rows()`:
> strings → 6 clusters of 10; tuples → ValueError. `plan2-rulings.md` already records the same hazard
> ("Tuple-valued cluster labels get flattened (also loud)"). Keep the labels as strings and assert the
> **partition**, not the label type.

- [ ] **Step 1: Write the failing test**

Assert the labels, not just the interval: that one cluster is produced per distinct `(arm, seed)` pair in the rows, and that rows sharing an `(arm, seed)` share a label. `plan2-rulings.md` (the deferred minor reading "no test pins the cluster labels passed to the clustered CI" — at `:136` on `flips`, `:90` on the shorter `coverage-diagnostic` copy; cite the text, not the line) records that nothing pins this today.

```python
def test_clustered_ci_groups_rows_by_run_identity():
    rows = synthetic_rows(n_runs=6, per_run=10)
    labels = run_cluster_labels(rows)          # the call flip_report makes; STRINGS, not tuples
    expected = {(r["arm"], r["seed"]) for r in rows}
    assert len(set(labels)) == len(expected)   # partition size, not label type
    by_label = {}
    for r, l in zip(rows, labels):
        by_label.setdefault(l, set()).add((r["arm"], r["seed"]))
    assert all(len(v) == 1 for v in by_label.values())
```

- [ ] **Step 2: Run test to verify it fails**

Ask `tests` to run that test alone. Expected: FAIL — either `cluster_labels_for` does not exist as a reachable seam, or the labels are not the run identity.

- [ ] **Step 3: Expose the seam, do not change the statistic**

If the labels are computed inline, lift them into `run_cluster_labels(rows) -> list[str]` in `bcwm/pipeline/flip_report.py` and call it from both the report and the test. **This must not change any computed value** — `plan2-rulings.md:75` fixes the statistic, and redefining it is a separate call. Verify by asserting the report's numbers are unchanged on the same seed.

- [ ] **Step 4: Run tests to verify they pass**

Ask `tests` to run `tests/test_flip_report.py tests/test_pilot.py -v`. Expected: PASS with identical numbers to before the refactor.

- [ ] **Step 5: Add the one-run test (Review Focus 3)**

A single contributing run must make the clustered interval *undefined*, not a number, while the row bootstrap
still returns one — so the report can never show a pass beside a silently undefined honest interval.

```python
def test_one_run_leaves_the_clustered_ci_undefined():
    rows = synthetic_rows(n_runs=1, per_run=10)
    stats = rho_diff_stats(rows, outcome="gap")
    assert stats["clustered"] is None                      # the clustered interval does not exist
    assert "group" in stats["clustered_why"].lower()       # and it says why: "...at least 2 groups..."
    assert stats["why"] is None                            # while the ROW bootstrap still succeeded
    assert all(math.isfinite(v) for v in stats["row"])     # and returned a number
```

**CORRECTION (2026-11-27, found by `impl-c` against the running code).** This plan's first draft asserted
`stats["why"] and "group" in stats["why"].lower()`. **That fails.** `rho_diff_stats` assigns `why` from the
**row** bootstrap (`flip_report.py:140`) and `clustered_why` from the **clustered** one (`:141`), so with one run
the row bootstrap *succeeds* — `why` is `None` and the group reason is in `clustered_why`. Verified by running the
statistic: `{"clustered": null, "clustered_why": "need at least 2 groups to resample runs, got 1", "row":
[-0.824, -1.632, -0.179], "runs": 1, "why": null}`. The corrected assertions pin the real asymmetry, which is the
whole point of Review Focus 3: a number from one bootstrap beside no number from the other.

Note `tests/test_flip_report.py:83`'s `test_insufficient_data_and_single_run` already covers part of this. This
test pins more: that `row` stays finite, that the reason names groups, and that the reason reaches the rendered
report as `n/a (<reason>)` rather than a bare `n/a`.

Run it, watch it fail or pass, and if it passes unchanged keep it as a regression pin.

- [ ] **Step 6: Commit**

```bash
git add bcwm/pipeline/flip_report.py tests/test_flip_report.py
git commit -m "test(flip_report): pin the cluster labels and the one-run undefined interval (plan2-rulings.md:136)"
```

---

## Task 4: Re-score g2 locally and record what agrees

**Owner:** `impl-a`. Local, seconds, no simulator, no pod.

**Files:**
- Modify: `docs/superpowers/findings/` (the g2 diagnostic doc) — append the re-score result
- Create: none

**Interfaces:**
- Consumes: `scripts/rescore_flips.py` (already on the branch), and `runs/g2/ours-s0/metrics.jsonl` **by absolute path** — `runs/` is untracked and exists only in the main checkout.
- Produces: a recorded statement of which views agree and which stratum is empty.

- [ ] **Step 1: Run the re-score**

```bash
cd .worktrees/flips && \
  .venv/bin/python scripts/rescore_flips.py \
    --rows runs/g2/ours-s0/metrics.jsonl
```
Expected: exit 0, 5 substantive views consistent, 1 empty stratum (the memo's prior result). A non-zero exit means a row's `flip_rule` is not the current `flips.FLIP_RULE` — report it, do not override it.

**CORRECTION (2026-11-27, lead).** This plan's first draft gave the command as
`.venv/bin/python scripts/rescore_flips.py runs/g2/ours-s0`. **That is wrong twice over:**
1. The script takes **`--rows <metrics.jsonl>`**, not a positional run directory (`scripts/rescore_flips.py:174`,
   defaulting to `runs/g2/ours-s0/metrics.jsonl`). A positional argument is an argparse error.
2. **`runs/` exists only in the main checkout.** It is untracked — and *not* gitignored — so it is absent from
   every worktree; a relative `runs/...` path from `.worktrees/flips` resolves to nothing. The path must be absolute.

`--baseline` then defaults to `flips.json` beside that file, which exists. Verified present 2026-11-27:
`runs/g2/ours-s0/` holds `metrics.jsonl` (**4 rows** — confirming the memo's "4 checkpoint rows from 1 run"),
`flips.json` and `flips.md`; every row's `flip_rule` is `torso_zz median<0.3 over last 100 (proxy: mean
reward<0.1)`, matching the current `flips.ZZ_MAX = 0.3` / `FLIP_TAIL = 100`, so `check_rule` should pass and the
exit should be 0. This reads the main checkout's data and writes nothing there.

- [ ] **Step 2: Record the result honestly, including what it cannot show**

Append to the findings doc: the agreement is partly **structural** (same stored columns, same seeded code). It catches a changed rule, a changed view or a corrupted row; it **cannot** validate the original flip labels, which need the episodes — not on this machine.

- [ ] **Step 3: Pin the rule-boundary refusal (Review Focus 5)**

The refusal is the whole value of `flip_rule` labelling: a row whose rule is not the current
`flips.FLIP_RULE` must be refused with exit 2, never pooled. Add to `tests/test_rescore_flips.py`:

```python
def test_rescore_refuses_a_row_from_another_rule(tmp_path):
    run = write_run(tmp_path, flip_rule="flipped if tail-median zz < 0.5")   # the old rule
    assert rescore_main([str(run)]) == 2
```

Ask `tests` to run `tests/test_rescore_flips.py -v`. Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/findings tests/test_rescore_flips.py
git commit -m "docs(findings): g2 re-score on the shared flip rule; pin the rule-boundary refusal"
```

---

## Task 5: Write the volume-inventory and coverage commands for the author

**Owner:** `impl-a`. **Writes commands; runs none of them.** Any pod use is the author's call.

**Files:**
- Modify: `docs/cloud.md` (the GPU runbook)

**Interfaces:**
- Produces: a copy-pasteable preflight the author can run, with the stated caveat attached.

- [ ] **Step 1: Write the volume listing step**

Nobody has verified the volume since 2026-11-13, and `cloud.md:322` records that `/workspace/runs` then held no R14 pilot checkpoints — a check that predates run A (Nov 15 01:18), G1 (Nov 15 16:51) and g2 (Nov 15 18:26), so it says nothing about whether their traces survive. "Written once" is not "there now". The cheapest first step is to list the volume: confirm whether `zz_sigma*_*.npz` is still under `/workspace/runs/bc_noise/s0` and `/workspace/runs/bc_g1` before committing to a re-score. A CPU pod can attach it read-write (verified 2026-11-13, `cpu3c` in EU-RO-1).

- [ ] **Step 2: Write the coverage dry-run step**

```bash
.venv/bin/python scripts/coverage_cpu_pod.py --dry-run --cache-root <ROOT>
```
`--dry-run` preflights every input and exits 2 naming what is missing, so a wrong `--cache-root` costs seconds, not pod-hours.

- [ ] **Step 3: Record the `--pool-from` constraint**

For `--with-policy` on g2 the author **must** pass `--pool-from 25000`: it pools exactly **10** flipped episodes = `check_coverage.MIN_EPISODES_CI`, the minimum for a bootstrap CI. `--pool-from 75000` pools 6 and leaves the flipped half untested. Pooling is sound here **only because the actor is frozen** (`agent_actor_frozen_at` = 15000.0 in every g2 row, corroborated by bit-identical `agent_actor_held_bc_mse` = 0.0431557260453701), so the four sets are independent rollouts of one policy. **On a still-training actor this would mix policies.**

- [ ] **Step 4: State the untested path plainly**

Rendering on a CPU pod is untested anywhere; the 2026-11-13 check verified only the volume attach. `--with-policy` on CPU needs `MUJOCO_GL=osmesa` and will be slow; a GPU pod with EGL is the exercised path.

- [ ] **Step 5: Commit**

```bash
git add docs/cloud.md
git commit -m "docs(cloud): volume-inventory preflight and the g2 --pool-from constraint"
```

---

## Task 6: Specify the powered run (GATED on Gate 0)

**Owner:** lead, with `review` checking it against the rulings ledger. **Specification only — the author launches it.**

**Files:**
- Create: `docs/superpowers/plans/2026-11-27-powered-run-spec.md`

**Interfaces:**
- Consumes: Gate 0's recorded decision.
- Produces: the run shape, and the pass/fail rule it will be read against, both fixed **before** the run.

- [ ] **Step 1: Write the run shape**

From the memo, four requirements, each with why:
- **4-6 runs: both arms × 3 seeds.** ≥ 2 runs contributing rows is the floor for a clustered CI to *exist*; 2 is defined-but-degenerate. More checkpoints on one run does not help — it is runs, not rows.
- **Include the `ensemble` arm.** `ens_disagreement` was null in g2 (0 rows), so a whole metric column is untested.
- **Get `gap` variation that is not the step.** On g2, ρ(oracle_bellman_err, step) = 1.000 *exactly*, so the Bellman column's rank vector *is* the step's, making ρ(bellman, gap) identically ρ(step, gap). The statistic measured training time.
- **Get some rows with `flip_rate` = 0.** Every g2 checkpoint flipped 2-3 of 30, so the `flip_rate = 0` stratum is empty and the least model-dependent view cannot be computed.

- [ ] **Step 2: Record Gate 0's decision as a ruling, with its cost-if-wrong**

Append to `docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md` in the ledger's existing style. The decision is fixed here, before the run, not after reading it.

- [ ] **Step 3: State what this run cannot settle**

Flip rates from `runs/bc_noise/s0` and `runs/bc_g1/s0` stay incomparable with anything written after this wave, in no guaranteed direction (threshold 0.5 → 0.3, tail 50 → 100, acting oppositely). Do not plot old and new `flip_rate` on one axis until they are re-scored.

- [ ] **Step 4: `review` checks the spec against the ledger**

Confirm no task re-litigates a recorded ruling, and that the pre-registered statistic is unchanged unless Gate 0 chose (b) and said so explicitly.

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/plans/
git commit -m "docs(plans): powered run spec and the diag_win ruling"
```

---

## Validation

```bash
# impl teammates never run this themselves — `tests` runs it, one at a time
.venv/bin/python -m pytest tests/test_config.py tests/test_stopping.py tests/test_pipeline.py tests/test_import_boundaries.py -q
# per-task, narrower:
.venv/bin/python -m pytest tests/test_flip_report.py tests/test_pilot.py tests/test_rescore_flips.py -q
```

## Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Gate 0 is settled *after* seeing the next run's numbers | Medium | Task 6 Step 2 records the ruling before the run; the ledger is the check |
| A `range-diff` pair in Task 1 holds unique work, so consolidating loses it | Low | Task 1 Step 2 stops and reports rather than merging |
| The Task 3 refactor silently moves a number | Medium | Step 4 asserts the report's numbers are unchanged on the same seed |
| The volume has been cleaned and the re-score plan collapses | Medium | Task 5 makes listing the volume the first step, before anything is committed to it |
| An agent starts a pod to "just check" | Low | Global constraint; Tasks 4-5 are explicitly command-writing only |

## Acceptance

- [ ] Task 1 reports the superset branch and any divergent cherry-pick pair
- [x] `tests` reports the four-file default selection green — **92 passed in 471.34s** on
      `integration-2026-11-27`, md5-pinned, all five selection files stable across the run. Result verified by
      `tests` to transfer to `8a6bbd5` (delta touches only `docs/cloud.md` and `tests/test_flip_report.py`).
      **Runtime flag:** 7m51s, against the "~3 min" CLAUDE.md documents. Note CLAUDE.md's figure is for *three*
      files and this selection is four, so the gap is not a clean 2.6x — but it is large and worth re-measuring
      before anyone budgets against it. CLAUDE.md is the author's file; not edited here.
- [x] The covariate row's cell count matches its header, with a test that fails without the fix. Evidence:
      `_md_cell` used by `_view_row` (`bcwm/pipeline/flip_report.py:81`, `:199`);
      `tests/test_flip_report.py::test_covariate_row_cell_count_matches_header` (`:232`). Checked 2026-12-06 by
      rendering the report: the covariate row has the header's 6 separators, and 7 with `_md_cell` bypassed
      (pytest not run for this tick). That check covers the views table. The correlation table was fixed later:
      `_corr_cell` escapes `clustered_why` (`bcwm/pipeline/flip_report.py:208`, `7eb14e7`), pinned by
      `tests/test_flip_report.py::test_corr_row_cell_count_matches_header_when_the_reason_has_a_pipe` (`:244`).
- [x] Cluster labels are pinned by a test, with every reported number unchanged. Evidence:
      `tests/test_flip_report.py::test_clustered_ci_groups_rows_by_run_identity` (`:102`) on `run_cluster_labels`
      (`bcwm/pipeline/flip_report.py:87`). Checked 2026-12-06 against the refactor's parent (`037e311^`, hashes here
      are post-rewrite) on `synthetic_rows()` and g2's rows, `n_boot=200`: identical `flip_summary`; the one report
      line that differs is the separate pipe escape.
- [x] g2's local re-score is recorded, including what it cannot validate. Evidence:
      `docs/superpowers/findings/2026-11-25-g2-diag-flips.md` §7, with "What this does not show". Re-run 2026-12-06,
      `scripts/rescore_flips.py` on `runs/g2/ours-s0`: exit 0, five substantive views consistent, one empty stratum.
      The rule-boundary refusal is `tests/test_rescore_flips.py::test_rows_scored_under_another_rule_are_refused`.
- [x] Gate 0 is decided by the author and recorded as a ruling **before** any run. Evidence:
      `docs/superpowers/plans/2026-11-27-powered-run-spec.md`, "The rule this run will be read against" (dated
      2026-11-27, with Why / Cost if wrong); `diag_win` and `DIAG_DIFF_MIN = 0.2` unchanged in
      `bcwm/pipeline/pilot.py:71-73`, `:47`. "Before any run" means the powered run: no result of it is in the tree,
      and `runs/g3/` is an earlier run (2026-11-16). Recorded in the spec only: the append to
      `2026-10-23-bcwm-plan2-rulings.md` is still pending (spec, "Pending" item 2).
- [ ] `review` has passed every diff against the invariants and the rulings ledger
- [x] ~~No GPU or Runpod work was started by any agent~~ **FALSE AS WRITTEN — corrected 2026-11-27.**
      The lead (an agent) created and deleted CPU Pod `nprfn4o41e2447` to list volume `hxahiqo0cn`, under the
      author's explicit authorization given in-session for that one read-only action. No GPU pod, and no agent
      acted without authorization — but the acceptance item as phrased is false, and `docs/cloud.md` separately
      attributed that listing to "the author", which was also wrong. Found by `review2`, which refused to record
      the provenance as settled either way rather than guess. `docs/cloud.md`'s attribution was corrected 2026-12-06.
