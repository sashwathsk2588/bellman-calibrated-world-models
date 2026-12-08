# Trace Re-score (run A / G1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make step 1 of the author run checklist runnable: re-score run A's and G1's saved torso-zz traces
(`zz_sigma*.npz`) on the one shared flip rule, CPU only, and put the result beside the old-rule rates.

**Architecture:** One new script, `scripts/rescore_traces.py`, that reads a directory of `zz_sigma{s}_{step}.npz`
files, labels every episode with the functions `scripts/bc_frozen_latents.py` already uses to write its rows
(`episode_flags`, `summarize`, so the new rates mean exactly what a fresh `bc_frozen_latents` row would), and writes
one CSV row per file. Optionally it joins the run's old `s0.csv` on `(feat_noise, step)`, checks that the trace file
is the same checkpoint (the mean score must match), and carries the old rates alongside. No change under `bcwm/`.

**Tech Stack:** Python ≥ 3.11, numpy, stdlib `csv`/`argparse`/`re`. Tests: pytest, `tmp_path` fixtures, no JAX
compilation, no simulator rendering.

**Spec:** `docs/superpowers/2026-12-06-author-run-checklist.md` §1 ("What is missing to make this step runnable"),
with `docs/superpowers/plans/2026-11-27-powered-run-spec.md:43-47` (old and new `flip_rate` are incomparable until
re-scored) and `bcwm/eval/flips.py` (the rule). Why it was blocked: `scripts/rescore_flips.py:1-20` reads rows, not
traces, and refuses rows scored under another rule.

## Global Constraints

- The rule is `bcwm.eval.flips.FLIP_RULE` ("torso_zz median<0.3 over last 100 (proxy: mean reward<0.1)"); do not
  restate the constants. Label through `bc_frozen_latents.episode_flags` / `summarize`, never a copy.
- Trace file name, as written at `scripts/bc_frozen_latents.py:280`: `zz_sigma{sigma:g}_{step:07d}.npz`, holding
  `score` (one normalized score per episode) and `ep0000`, `ep0001`, … (one float32 torso-zz trace per episode).
- The `.npz` holds no rewards, so the reward proxy is unavailable: a non-finite or empty trace is an error, never a
  silent proxy label.
- Training packages may not import the simulator (`tests/test_import_boundaries.py`). This is a script, so it is out
  of that rule's scope, but it must not need rendering (`MUJOCO_GL` unset is fine).
- The volume mounts read-write: the script writes only to `--out`, and refuses an `--out` inside the input directory.
- No `Config` field, hash group, cache key or `ARTIFACT_VERSION` changes. No cache invalidation.
- Commits: conventional messages, no AI attribution. Tests run as
  `/Users/sashwathselvakumar/Documents/QRLWorld/.venv/bin/python -m pytest tests/test_rescore_traces.py -q`.

## Review Focus

1. **The G1 path trap:** pointed at `runs/bc_g1/` (the parent) instead of `runs/bc_g1/s0/` → exit 2 with a message
   naming `s0/`, not "0 rows" and exit 0. Pinned by `test_parent_dir_points_at_s0` (Task 1).
2. **A non-finite trace** (NaN from a crashed episode) → exit 2 naming the file and episode key, not a
   reward-proxy label from rewards that aren't there. Pinned by `test_nonfinite_trace_is_refused` (Task 1).
3. **Score count ≠ trace count** in one file (a partially written `.npz`) → exit 2 naming the file. Pinned by
   `test_score_trace_count_mismatch_is_refused` (Task 1).
4. **The wrong old CSV** (run A's CSV given for G1's traces) → the `(feat_noise, step)` join misses or the scores
   differ → exit 3 naming the checkpoint, never a side-by-side of unrelated rows. Pinned by
   `test_old_csv_mismatch_exits_3` (Task 2).
5. **Writing onto the volume by accident:** `--out` under the input directory → exit 2 before reading anything.
   Pinned by `test_out_inside_input_is_refused` (Task 1).

---

### Task 1: `scripts/rescore_traces.py`: traces → rows on the shared rule

**Files:**
- Create: `scripts/rescore_traces.py`
- Test: `tests/test_rescore_traces.py`

**Interfaces:**
- Consumes: from `scripts/bc_frozen_latents.py` `episode_flags(ep: dict, zz) -> (bool, bool)` and
  `summarize(scores, flags) -> dict`; `bcwm.eval.flips.FLIP_RULE`. The script imports its sibling with
  `sys.path.insert` + `import bc_frozen_latents`, as `scripts/rescore_flips.py:62-63` does. The TEST loads
  `scripts/rescore_traces.py` itself with `importlib.util.spec_from_file_location`, the way
  `tests/test_bc_frozen_latents.py:26-31` loads its script.
- Pairing: `score[j]` belongs to `ep{j:04d}`. The `ep*` keys must be exactly `ep0000` … `ep{n-1:04d}` with
  `n == len(score)`; anything else (a gap, an extra key, a count mismatch) is a `ValueError` naming the file.
- Produces:
  - `TRACE_RE = re.compile(r"zz_sigma(?P<sigma>[^_]+)_(?P<step>\d+)\.npz$")`
  - `ROW_FIELDS = ("feat_noise", "step", "n_episodes", "score", "flip_rate", "on_back_rate", "score_unflipped",
    "score_flipped", "n_unflipped", "flip_rule")`
  - `rescore_file(path: Path) -> dict` → one row with `ROW_FIELDS`; raises `ValueError` (message names the file and,
    where relevant, the episode key) on a non-finite or empty trace, or `len(score) != number of ep* keys`.
  - `rescore_dir(d: Path) -> list[dict]` → rows sorted by `(feat_noise, step)`; raises `ValueError` if `d` holds no
    `zz_sigma*.npz` (adding "the traces are in `d/s0`" when `d/s0` is a directory).
  - `main(argv=None) -> int`: `--traces DIR` (required), `--out CSV` (required), `--old-csv CSV` (Task 2). Exit 0 ok,
    2 on any `ValueError` or a refused `--out` (message on stderr), 3 reserved for Task 2.
- [ ] **Step 1: Write the failing tests** in `tests/test_rescore_traces.py`, with a helper
  `_write(d, sigma, step, eps: list[np.ndarray], scores)` that calls `np.savez(d / f"zz_sigma{sigma:g}_{step:07d}.npz",
  score=..., **{f"ep{j:04d}": e.astype(np.float32) ...})`, and traces built like `tests/test_flip_report.py:_episode`:
  upright `np.full(200, 0.95)`, on-back (−1 from entry 50), reared-vertical (0.07 from entry 50).
  - `test_labels_match_the_shared_rule`: one file with [upright, on-back, reared] and scores [50, 5, 10] →
    `flip_rate == 2/3`, `on_back_rate == 1/3`, `n_unflipped == 1`, `score_unflipped == 50`, `score == 65/3`,
    `flip_rule == flips.FLIP_RULE`, `feat_noise == 0.0`, `step == 10000`.
  - `test_old_rule_disagreement_is_real`: an episode at zz 0.4 throughout (flipped under the old <0.5 rule,
    upright under the shared <0.3) → `flip_rate == 0.0`. This pins that the re-score can change the number.
  - `test_rows_sorted_and_parsed`: files for sigma {0.3, 0, 0.1} × steps {25000, 10000} → 6 rows ordered by
    `(feat_noise, step)`, `feat_noise` parsed as float from `"0.1"`.
  - `test_nonfinite_trace_is_refused`: one `ep0001` containing a NaN → `main` returns 2 and stderr contains the
    file name and `ep0001`.
  - `test_score_trace_count_mismatch_is_refused`: 3 traces, 2 scores → returns 2, stderr names the file.
  - `test_noncontiguous_episode_keys_are_refused`: keys `ep0000`, `ep0002` with 2 scores → returns 2, stderr names
    the file.
  - `test_parent_dir_points_at_s0`: traces under `tmp/s0/`, `--traces tmp` → returns 2, stderr contains `s0`.
  - `test_out_inside_input_is_refused`: `--out <traces>/x.csv` → returns 2 and no file is created.
  - `test_main_writes_csv`: happy path → returns 0, CSV header equals `ROW_FIELDS`, one line per file.
- [ ] **Step 2: Run them to verify they fail**
  Run: `.../.venv/bin/python -m pytest tests/test_rescore_traces.py -q`
  Expected: FAIL at collection or import (`scripts/rescore_traces.py` missing). Red's intended failure is the missing
  module, which is acceptable here because the seam is new.
- [ ] **Step 3: Implement** `scripts/rescore_traces.py` with the Interfaces above. Module docstring: what it
  re-scores, why `rescore_flips.py` can't (reads rows, enforces the rule), that labels come from
  `bc_frozen_latents.episode_flags` so the numbers equal a fresh run's, the no-rewards/no-proxy rule, the `s0/`
  trap, the prerequisites (run from a checkout that contains this script, i.e. `main` at or after its merge, not
  the runs' own commit; the same Python environment `bc_frozen_latents.py` needs: jax, optax, bcwm installed), and
  an exact usage line for each run, run from the repo root (the old CSVs are the in-repo copies; only G1's is
  confirmed on the volume):
  `python scripts/rescore_traces.py --traces /workspace/runs/bc_noise/s0 --out /root/rescore-A.csv --old-csv runs/bc_noise/s0.csv`
  `python scripts/rescore_traces.py --traces /workspace/runs/bc_g1/s0 --out /root/rescore-G1.csv --old-csv runs/bc_g1/s0.csv`
  Check the `--out` guard with `Path.resolve().is_relative_to(traces.resolve())`.
  For the finiteness check, test `np.all(np.isfinite(zz)) and zz.size` before calling `episode_flags`, passing
  `{"reward": None}` as `ep`, which the shared rule never reads for a finite trace.
- [ ] **Step 4: Run the tests to verify they pass.** Same command. Expected: 9 passed.
- [ ] **Step 5: Commit**
  `git add scripts/rescore_traces.py tests/test_rescore_traces.py && git commit -m "feat(scripts): rescore_traces.py re-scores saved zz traces on the shared flip rule"`

### Task 2: `--old-csv`: same-checkpoint check and old rates side by side

**Files:**
- Modify: `scripts/rescore_traces.py` (`main`, plus one function)
- Test: `tests/test_rescore_traces.py`

**Interfaces:**
- Consumes: `rescore_dir`, `ROW_FIELDS` (Task 1). The old CSV is `bc_frozen_latents`' pre-change output
  (`runs/bc_noise/s0.csv`, `runs/bc_g1/s0.csv`): columns include `feat_noise`, `step`, `score`, `flip_rate`,
  `on_back_rate`, and no `flip_rule`.
- Produces: `join_old(rows: list[dict], old_csv: Path, tol: float = 1e-6) -> list[dict]`, which adds
  `old_flip_rate` and `old_on_back_rate` to each row. The join must be one-to-one on
  `(float(feat_noise), int(step))`: it raises `CheckpointMismatch(ValueError)` when a trace row has no old row, when
  an old row has no trace row, when a key appears twice on either side, or when `abs(row.score - old.score) > tol`.
  With `--old-csv`, `main` writes `ROW_FIELDS + ("old_flip_rate", "old_on_back_rate")` and returns 3 on
  `CheckpointMismatch`, writing nothing. Catch `CheckpointMismatch` BEFORE `ValueError`, since it subclasses it.
- [ ] **Step 1: Write the failing tests**
  - `test_old_csv_join_adds_old_rates`: two trace files plus an old CSV whose rows carry the same scores →
    returns 0; the output row has `old_flip_rate` equal to the old CSV's value and `flip_rate` from the traces.
  - `test_old_csv_mismatch_exits_3`: old CSV score off by 0.5 at one checkpoint → returns 3, stderr names
    `(feat_noise, step)`, and `--out` does not exist.
  - `test_old_csv_missing_checkpoint_exits_3`: the old CSV lacks one step → returns 3.
  - `test_old_csv_extra_checkpoint_exits_3`: the old CSV has a row with no trace file → returns 3.
  - `test_real_old_csvs_parse`: `join_old` on rows synthesized from `runs/bc_noise/s0.csv`'s own
    `(feat_noise, step, score)` → 12 rows joined, no error. This pins the real file format.
- [ ] **Step 2: Run them to verify they fail.** Expected: FAIL, `join_old` / `--old-csv` undefined.
- [ ] **Step 3: Implement `join_old`** and the `--old-csv` branch of `main`, using `csv.DictReader`. One line in the
  docstring: the score match is what proves each trace file is the checkpoint its old row describes.
- [ ] **Step 4: Run the tests.** Expected: 15 passed (9 + 5 + `test_corrupt_npz_is_refused`, added from the R1 audit).
- [ ] **Step 5: Commit**
  `git commit -am "feat(rescore_traces): --old-csv checks each trace is its old row's checkpoint and carries the old rates"`

### Task 3: Runbook and checklist point at the command

**Files:**
- Modify: `docs/superpowers/2026-12-06-author-run-checklist.md` §1 (status, command, cost)
- Modify: `docs/cloud.md` (the tool table row near `:24`; a `### Re-scoring run A / G1 traces: scripts/rescore_traces.py`
  subsection inserted immediately before `## Running the pilot` (`:619`), so it doesn't capture `:579-617`)

**Interfaces:**
- Consumes: the usage lines in `scripts/rescore_traces.py`'s docstring (Task 1). Copy them verbatim; the
  checklist's contract is "copied, with file:line".
- [ ] **Step 1:** In the checklist, change §1's status to runnable. Replace "What is missing…" with the two commands
  copied from the script docstring (cite `scripts/rescore_traces.py:<lines>`), keep the preflight, the path trap
  and the read-write warning. State the prerequisites from the docstring: the Pod setup checks out code from the bundle
  on the volume (`docs/cloud.md:81`), which predates this script, so the author must check out `main` at or after its merge. Cost:
  quote `docs/cloud.md:540` ("minutes of a $0.06/h CPU Pod") as the LISTING's cost and say the re-score's own runtime
  is unmeasured. Add no new estimate. `docs/cloud.md` has no command for copying files off a Pod (it mentions copying
  back at `:746` and `:870`); say that getting the two CSVs off the Pod is the author's step. Don't invent a command.
- [ ] **Step 2:** In `docs/cloud.md`, add the tool-table row and the subsection with the same commands.
- [ ] **Step 3: Verify** every citation by `sed -n` against the committed files, and run
  `grep -n "rescore_traces" docs/cloud.md docs/superpowers/2026-12-06-author-run-checklist.md`. Expected: the
  commands are byte-identical to the docstring's.
- [ ] **Step 4: Commit** `git commit -am "docs: run A / G1 trace re-score is runnable via rescore_traces.py"`

---

## Out of scope (named, not built)

- **Checklist step 2 gaps** (powered-run-spec rows 29-32: decorrelating `gap` from `step`, forcing `flip_rate` = 0
  rows, `--save-dir` for `run_arm`). The spec names no mechanism for any of them, so they are spec decisions for the
  author, not code to plan yet.
- A plot or report of old vs new rates. The CSV carries both columns; nothing reads them yet.
- Re-scoring `runs/g2` / `runs/g3` traces: those runs saved no per-episode zz (`findings/2026-11-12-cheetah-flips.md:212`).
