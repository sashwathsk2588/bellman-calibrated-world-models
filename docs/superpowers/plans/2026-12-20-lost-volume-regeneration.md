# Lost-Volume Regeneration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the runbook and checklist true about the deleted volume `hxahiqo0cn`, write down the smallest regeneration the fixed rules allow, and make a missing Phase B / coverage input fail in seconds.

**Architecture:** Four lanes with disjoint write surfaces: a baseline (no repo writes), a read-only inputs study that lands as one findings file, a docs lane that consumes it, and a preflight lane in the two scripts and their tests. The orchestrator merges lane branches into `consolidate-2026-12-20`; the auditor reviews the merged tree.

**Tech Stack:** Python 3.11, JAX / Flax / Optax, pytest. Markdown docs.

**Spec:** `docs/superpowers/specs/2026-12-20-lost-volume-regeneration-design.md` (this session), read with `docs/superpowers/specs/2026-12-07-mechanism-check-then-mixed-pilot-design.md` ("the B spec") and ruling R16 in `docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md`.

## Global Constraints

- No paid compute and no Runpod call of any kind. Paid commands are written down for the author, each with its source `file:line` and its cost from the runbook's own figures. Where the runbook has no figure, write "no runbook figure"; never estimate.
- The B spec's §4.4 pass rule, §5.3 win rule and R16's wording do not change. Proposals are marked **PROPOSED — NOT ADOPTED**.
- No change to any `Config` field, hash group, `DEPENDS_ON`, `cache_keys()` or `ARTIFACT_VERSION`. If a task seems to need one, stop and message the orchestrator.
- `data, teacher, world_model, support, calib, stopping, agent` never import `bcwm.envs`, `bcwm.eval`, `dm_control` or `mujoco`.
- Tests use `tmp_path` and no simulator. Run them as `cd <your worktree> && /Users/sashwathselvakumar/Documents/bellman-calibrated-world-models/.venv/bin/python -m pytest …` (the `-m` matters: the editable install points `bcwm` at the main checkout).
- Only one pane runs pytest at a time. Task 3 runs only its two test files; full-suite runs belong to exp-ops.
- Commits: the configured identity only. No `Co-Authored-By`, no AI attribution, no history rewrite, no push.
- Lines run to ~120 columns; match the surrounding file. Update a module's docstring with its code.
- Historical records (results tables, dated "verified on" notes, the 2026-12-07 plans and spec) are annotated, not rewritten.

## Lane matrix

| lane | task | pane | parallel? | write surface | verification |
|---|---|---|---|---|---|
| L0 | 1 baseline | exp-ops | no (holds the venv and all test runs) | `.venv/` in the main checkout | pip freeze vs `constraints.txt`; two pytest summary lines |
| L1a | 2 inputs study | analyst | yes, with L0 (reads only, no pytest) | `docs/superpowers/findings/2026-12-20-phase-b-inputs.md` | every claim carries a `file:line`; orchestrator spot-checks five |
| L1b | 4 docs | impl-b | after L1a; parallel with L2 | `docs/cloud.md`, the author run checklist, the plan2 rulings file, the amendments file | the five shell checks in Task 4; auditor reads the diff |
| L2 | 3 preflight | impl-a | after L0; parallel with L1b | `scripts/mechanism_check.py`, `scripts/check_coverage.py`, `tests/test_mechanism_check.py`, `tests/test_check_coverage.py` | the two test files, red first then green |
| L3 | 5 integrate + audit | orchestrator, exp-ops, auditor | no | branch `consolidate-2026-12-20` | full non-`sim` suite on the merged tree vs the Task 1 baseline; auditor sign-off |

No two lanes share a file. `scripts/mechanism_check.py`'s docstring mentions the volume; it belongs to L2, not L1b.

## Review Focus

- A dataset directory that exists but holds no `*.npz` (a half-finished fetch): the dry run must exit 2 and say so. Test in Task 3.
- A truncated or corrupt `ckpt_*.pkl` (a Pod stopped mid-write, a partial copy): the dry run must exit 2 naming the file, not print a traceback. Test in Task 3.
- A run whose early checkpoints have no Bellman head or calibrator yet: the dry run must say how many are usable and still exit 0, because "fewer than 2 usable does not pass" is the statistic's rule (B spec §4.4), not a missing input. Test in Task 3.
- A reader who puts the surviving `runs/g2/metrics.jsonl` next to regenerated checkpoints: its `mean_len` rows belong to a different run. No code catches this; the Task 4 ruling and the checklist must say it in words.
- `mixed` data sitting under its Drive name `medium_replay`: already handled by `resolve_dir` and covered in `tests/test_vd4rl.py`; the dry run must call `resolve_dir`, not build the path itself.

---

### Task 1: Environment and baseline (exp-ops; queued as T-0001)

**Files:** none in the repo. Creates `.venv/` in the main checkout.

- [ ] **Step 1: Write the failing check.** `test -x /Users/sashwathselvakumar/Documents/bellman-calibrated-world-models/.venv/bin/python` exits 1 today.
- [ ] **Step 2:** `/usr/local/bin/python3.11 -m venv .venv`, then `.venv/bin/python -m pip install --no-cache-dir -c constraints.txt -e '.[dev]'` in the main checkout. A pin that does not resolve is a blocker to report, not to loosen.
- [ ] **Step 3:** From `wt-exp-ops`: `… -m pytest tests/test_config.py tests/test_stopping.py tests/test_pipeline.py -q`, then `… -m pytest tests/ -q -m "not sim"`, one after the other.
- [ ] **Step 4:** Report both summary lines verbatim and every failure by name.

### Task 2: What Phase B and the coverage check strictly read (analyst, read-only)

**Files:**
- Create: `docs/superpowers/findings/2026-12-20-phase-b-inputs.md` (on `swarm/analyst`)

**Interfaces:**
- Produces: the findings file, with these exact second-level headings, which Task 4 consumes: `## Inputs read by mechanism_check.py`, `## Inputs read by check_coverage.py`, `## Inputs read by rescore_traces.py`, `## What produces each input`, `## Runbook cost figures`, `## Smallest set R16 can be read on`, `## Open questions`.

- [ ] **Step 1: Write the failing check.** `test -f docs/superpowers/findings/2026-12-20-phase-b-inputs.md` exits 1 today.
- [ ] **Step 2: Inputs.** From the code (`scripts/mechanism_check.py`, `scripts/check_coverage.py`, `scripts/rescore_traces.py`, `bcwm/pipeline/run.py` `cache_keys` and `run_arm`, `bcwm/pipeline/artifacts.py`), list every file each script opens: cache group and key shape, run-directory files, dataset path. One `file:line` per claim.
- [ ] **Step 3: Producers.** For each input, the runbook command that creates it, quoted verbatim with its `docs/cloud.md` or checklist `file:line`. Settle from `run_arm` whether an `ours` run ever trains the ensemble or only looks it up, and so whether an ensemble-arm run is required to regenerate it. Take the runs' overrides from `runs/g2/g2.log` and `runs/g3/g3.log`.
- [ ] **Step 4: Costs.** Every timing and price figure the runbook gives for those commands, with `file:line`. Where none exists write "no runbook figure". Do not compute an estimate the runbook does not state.
- [ ] **Step 5: Smallest set.** State the smallest artifact set on which R16's statistic and pass rule are defined as written, and separately what R16's g2-only fallback (written for "g3a's checkpoints are missing") would save. Say plainly that deliberately not regenerating g3a is a new decision, not the fallback's stated trigger, unless the ruling's text says otherwise; quote the text.
- [ ] **Step 6: Commit** the one file: `docs(findings): inputs Phase B and coverage read, and what regenerates them`.

### Task 3: Preflight in the two scripts (impl-a, test-first)

**Files:**
- Modify: `scripts/check_coverage.py` (helpers, `--dry-run`, docstring)
- Modify: `scripts/mechanism_check.py:303-324` (the dry-run block) and its module docstring
- Test: `tests/test_check_coverage.py`, `tests/test_mechanism_check.py`

**Interfaces:**
- Produces, in `scripts/check_coverage.py`:
  - `dataset_problem(data_root: Path, task: str, dataset: str) -> str | None`: `None` when `bcwm.data.vd4rl.resolve_dir` finds the directory and it holds at least one `*.npz`; otherwise the message to print. A missing directory returns `resolve_dir`'s own `FileNotFoundError` text; an empty one returns a message containing `no *.npz in` and the directory. It globs; it does not load episodes.
  - `checkpoint_usability(ckpts: list[Path]) -> tuple[list[Path], list[Path]]`: `(usable, unusable)`, where usable means the pickle's `head` and `calib` are both not `None` (the same condition as `mechanism_check.py:342`). Raises `ValueError` naming the file when a pickle cannot be read.
  - `--dry-run` on `check_coverage.py`: after the existing identity, stamp, world-model and checkpoint checks, run `dataset_problem` (exit 2 on a message), then print one line starting `dry run OK:` and return 0 before any episode is loaded or `env_factory` is called.
- Changes in `scripts/mechanism_check.py`'s dry run, in this order after the `mean_len` check: `dataset_problem` (exit 2), `checkpoint_usability` (exit 2 on `ValueError`), then the existing `dry run OK:` line extended with `; dataset <resolved dir>; usable checkpoints (head and calibrator present): <n> of <m>` and, when any are unusable, `; without: <file names>`. If `n < 2`, also print to stderr `warning: fewer than 2 usable checkpoints; R16 says this run does not pass`. Exit code stays 0.
- Test helper: move `_fake_run` from `tests/test_mechanism_check.py` to `tests/test_check_coverage.py` as `fake_run(root, mean_len_steps=(10, 20), ensemble=True, headless_steps=())`, where a step in `headless_steps` gets `"head": None, "calib": None`. `test_mechanism_check.py` imports it (it already imports from that module).

- [ ] **Step 1: Write the failing tests.** In `tests/test_mechanism_check.py`:

```python
def test_dry_run_missing_dataset_is_exit_2(tmp_path, capsys):
    mod = _script()
    argv = fake_run(tmp_path / "r")
    shutil.rmtree(tmp_path / "r" / "main")
    assert mod.main(argv) == 2
    assert "no V-D4RL directory" in _err(capsys, tmp_path)


def test_dry_run_empty_dataset_is_exit_2(tmp_path, capsys):
    mod = _script()
    argv = fake_run(tmp_path / "r")
    for f in (tmp_path / "r" / "main" / TASK / DATASET / "64px").glob("*.npz"):
        f.unlink()
    assert mod.main(argv) == 2
    assert "no *.npz in" in _err(capsys, tmp_path)


def test_dry_run_corrupt_checkpoint_is_exit_2(tmp_path, capsys):
    mod = _script()
    argv = fake_run(tmp_path / "r")
    (tmp_path / "r" / "out" / "ckpt_0000020.pkl").write_bytes(b"\x80")
    assert mod.main(argv) == 2
    assert "ckpt_0000020.pkl" in _err(capsys, tmp_path)


def test_dry_run_reports_usable_checkpoints(tmp_path, capsys):
    mod = _script()
    assert mod.main(fake_run(tmp_path / "r", headless_steps=(10,))) == 0
    out = capsys.readouterr()
    assert "1 of 2" in out.out and "ckpt_0000010.pkl" in out.out
    assert "fewer than 2 usable checkpoints" in out.err
```

In `tests/test_check_coverage.py`:

```python
def _boom(*a, **k):
    raise AssertionError("the dry run must not build an environment")


def test_dry_run_ok_builds_no_environment(tmp_path, capsys):
    mod = _script()
    assert mod.main(fake_run(tmp_path / "r"), env_factory=_boom) == 0
    assert capsys.readouterr().out.startswith("dry run OK:")


def test_dry_run_missing_dataset_is_exit_2(tmp_path, capsys):
    mod = _script()
    argv = fake_run(tmp_path / "r")
    shutil.rmtree(tmp_path / "r" / "main")
    assert mod.main(argv) == 2
    assert "no V-D4RL directory" in capsys.readouterr().err


def test_checkpoint_usability_splits_on_head_and_calib(tmp_path):
    mod = _script()
    fake_run(tmp_path / "r", headless_steps=(10,))
    usable, unusable = mod.checkpoint_usability(mod.checkpoint_paths(tmp_path / "r" / "out", None))
    assert [p.name for p in usable] == ["ckpt_0000020.pkl"]
    assert [p.name for p in unusable] == ["ckpt_0000010.pkl"]
```

- [ ] **Step 2: Run them and watch them fail.** `… -m pytest tests/test_mechanism_check.py tests/test_check_coverage.py -q -k "dry_run or usability"`. Expected: the seven new tests fail (exit 0 where 2 is expected, an unknown `--dry-run` argument, a missing attribute); the existing dry-run tests still pass after the helper move.
- [ ] **Step 3: Implement** `dataset_problem`, `checkpoint_usability` and `check_coverage.py --dry-run`, then the `mechanism_check.py` changes, as the Interfaces block states.
- [ ] **Step 4: Run both files in full.** `… -m pytest tests/test_mechanism_check.py tests/test_check_coverage.py -q -m "not sim"`. Expected: all pass, with the count of pre-existing tests unchanged plus seven.
- [ ] **Step 5: Docstrings.** In both module docstrings describe the dry run as it now behaves. In `scripts/mechanism_check.py:9-12`, replace "with the volume attached" wording with a pointer to the regeneration prerequisite in `docs/cloud.md`; leave the command lines themselves unchanged.
- [ ] **Step 6: Boundary check.** `… -m pytest tests/test_import_boundaries.py -q`. Expected: pass.
- [ ] **Step 7: Commit:** `feat(preflight): dry runs check the dataset and report usable checkpoints`.

### Task 4: Docs tell the truth about the volume (impl-b, one writer; after Task 2)

**Files:**
- Modify: `docs/cloud.md`
- Modify: `docs/superpowers/2026-12-06-author-run-checklist.md`
- Modify: `docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md` (append one ruling)
- Create: `docs/superpowers/specs/2026-12-20-phase-b-regeneration-amendments.md`

**Interfaces:**
- Consumes: `docs/superpowers/findings/2026-12-20-phase-b-inputs.md` from Task 2 (read it with `git show swarm/analyst:docs/superpowers/findings/2026-12-20-phase-b-inputs.md`). Spot-check at least five of its `file:line` claims before relying on it.

- [ ] **Step 1: Write the failing checks** and confirm each fails today:

```bash
C=docs/superpowers/2026-12-06-author-run-checklist.md
grep -q 'Volume `hxahiqo0cn` was deleted' docs/cloud.md
grep -q 'Volume `hxahiqo0cn` was deleted' $C
test "$(grep -c '^\*\*Blocked (2026-12-20)' $C)" = 3
grep -q '^## Regeneration prerequisite' docs/cloud.md
test "$(grep -c 'PROPOSED — NOT ADOPTED' docs/superpowers/specs/2026-12-20-phase-b-regeneration-amendments.md)" -ge 2
```

- [ ] **Step 2: `docs/cloud.md`.** Add a dated notice near the top: the volume `hxahiqo0cn` was deleted by the author around 2026-12-06, what went with it (list from the design doc §1), and that only the in-repo `runs/` records survive. Add a section `## Regeneration prerequisite` giving, in order, the commands that rebuild the cheetah_run/medium data copy, the s0 teacher, world model, support and ensemble, and the g2 (`ours`) and g3a checkpoints. Each command is quoted verbatim from the existing runbook with its `file:line`, its cost from the runbook's own figures or the words "no runbook figure", and what it unblocks. State that these are new runs from the same config and seed, not the R14 runs, and that their `metrics.jsonl` replaces, for Phase B, the surviving `runs/g2` and `runs/g3` rows. At each existing section that tells the reader to attach or list the volume (the trace preflight, the trace re-score, the mechanism-check preflight and run, the CPU-Pod coverage sections), add a one-line dated pointer to the notice. Do not rewrite dated verification records or the results table.
- [ ] **Step 3: Checklist.** Same notice at the top. Under sections 0, 1 and 3 add a line starting `**Blocked (2026-12-20):**` naming what is missing and pointing at the regeneration prerequisite. In section 1 say that the run A / G1 traces can only be recreated by re-running those GPU steps, set out what the re-score would still tell the author under the B spec, and leave "is it still worth doing" as an open author decision in the "Open items" section; do not decide it.
- [ ] **Step 4: Ruling.** Confirm the next free number (`grep -n '^### R1[7-9]' …`; R16 is the last used at `253cd43`) and append it under a `## Volume loss (2026-12-20)` heading as: decision — why — cost if wrong. It records the loss, that Phase B now requires regeneration in cheetah_run/medium (author's choice, 2026-12-20), that R16's rules are unchanged and are read on the regenerated runs' own checkpoints and `mean_len`, and that the two amendments are proposed and not adopted.
- [ ] **Step 5: Amendments file.** Two sections, each headed with **PROPOSED — NOT ADOPTED** and ending with "Needs: author approval" plus the ruling it would require. (a) Minimal set, from the findings' "Smallest set" section, with what it saves in runbook figures and what it gives up; it must not alter §4.4. (b) cheetah_run/mixed: what changes in the B spec's §4.3 and §8, the fetch risk recorded at `docs/cloud.md` "Data fetch caveats", and that no R14 comparison run exists there.
- [ ] **Step 6: Run the Step 1 checks.** Expected: all five succeed. Then `grep -n 'hxahiqo0cn' docs/cloud.md docs/superpowers/2026-12-06-author-run-checklist.md` and read every hit: none may still instruct the reader to use the volume without the dated pointer.
- [ ] **Step 7: Commit:** `docs: the volume is gone; regeneration prerequisite, ruling and proposed amendments`.

### Task 5: Integrate and audit (orchestrator, exp-ops, auditor)

**Files:** branch `consolidate-2026-12-20` from `main` (`253cd43`).

- [ ] **Step 1: Write the failing check.** `git rev-parse --verify consolidate-2026-12-20` exits non-zero today.
- [ ] **Step 2:** Orchestrator merges `swarm/orchestrator` (spec and plan), `swarm/analyst`, `swarm/impl-a`, `swarm/impl-b` with `--no-ff`, after reading each diff.
- [ ] **Step 3:** exp-ops runs `… -m pytest tests/ -q -m "not sim"` on the merged tree. Expected: the Task 1 baseline's failures (if any) and no new ones; passed count = baseline + 7.
- [ ] **Step 4:** Auditor reviews the merged diff against both specs: R16 / §4 drift, simulator imports in training packages, any hash or cache-key change, every new `file:line` and cost figure in the docs against its source, and whether anything oversells. Findings go back to the owning lane.
- [ ] **Step 5:** Orchestrator reports the branch, the merge and push commands for the author, and what was not done. Nothing is pushed.
