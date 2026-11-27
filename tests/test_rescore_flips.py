"""scripts/rescore_flips.py: the g2 flip rescore. It reproduces a run's recorded views from `metrics.jsonl`
alone -- no rebuild, no simulator, no cached artifacts -- refuses to pool rows scored under a different flip
rule (exit 2, whether one stray row or a whole run written on the superseded rule, and asserted by the absence
of the totals line rather than by the exit code alone), and reports a mismatch with the recorded numbers as a
finding (exit 3) rather than overwriting them.
It also has to be honest about what agreement proves: an empty stratum that "agrees" is labelled vacuous and
left out of the count, and every per-view field is compared, not just the three carrying numbers.

Synthetic rows throughout (`test_flip_report.flip_driven_rows`), a small `--n-boot`, and no dataset or
checkpoint anywhere: these tests touch neither the simulator nor the cache."""
import importlib.util
import json
from pathlib import Path

import pytest

from test_flip_report import flip_driven_rows

from bcwm.eval.flips import FLIP_RULE
from bcwm.pipeline.flip_report import VIEWS

N_BOOT = ["--n-boot", "40", "--baseline-n-boot", "40"]   # the baselines here are written at the same count


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "rescore_flips.py"
    spec = importlib.util.spec_from_file_location("rescore_flips_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(n_runs=2, per_run=5, **edit):
    """`flip_driven_rows` carried over to the canonical rule (it stamps a placeholder `flip_rule`)."""
    rows = flip_driven_rows(n_runs=n_runs, per_run=per_run)
    for r in rows:
        r["flip_rule"] = FLIP_RULE
        r.update(edit)
    return rows


def _write(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _baseline(mod, tmp_path, rows, name="flips.json") -> tuple[Path, Path]:
    """(rows file, baseline): the rows, and the views this script computes for them, as a run's own
    `flips.json` would record them (`run_arm` writes it with the same `flip_summary` call)."""
    rows_file = _write(tmp_path / "run" / "metrics.jsonl", rows)
    baseline = tmp_path / "run" / name
    assert mod.main(["--rows", str(rows_file), "--no-baseline", "--summary-json", str(baseline), *N_BOOT]) == 0
    return rows_file, baseline


# --------------------------------------------------------------------------- the consistency check
def test_the_rescore_reproduces_the_recorded_views_exactly(tmp_path, capsys):
    """The point of the script: `flips.md` / `flips.json` are the system of record, so a re-score of the same
    rows on the same rule must land on the same numbers. The bootstraps are seeded, so this is exact."""
    mod = _script()
    rows_file, baseline = _baseline(mod, tmp_path, _rows())
    capsys.readouterr()
    assert mod.main(["--rows", str(rows_file), "--baseline", str(baseline), *N_BOOT]) == 0
    out = capsys.readouterr().out
    assert "substantive view(s) reproduce the run's recorded numbers" in out
    assert set(VIEWS) == {l.split()[0] for l in out.splitlines() if "CONSISTENT" in l}
    assert "DIFFERS" not in out
    assert "does NOT establish: the labels themselves" in out       # I2a: stated in the output too


def test_an_empty_stratum_is_labelled_vacuous_and_not_counted(tmp_path, capsys):
    """I2b. A view with no rows has n=0 and both intervals null, so `same(None, None)` holds and it "agrees" --
    but it reproduces the ABSENCE of numbers. `strat_none` is the live case whenever no checkpoint has
    flip_rate 0, so the summary must say N substantive plus an empty stratum, never "all six views"."""
    mod = _script()
    rows = _rows(**{"flip_rate": 0.3, "n_flipped": 3})               # no row with flip_rate == 0
    rows_file, baseline = _baseline(mod, tmp_path, rows)
    capsys.readouterr()
    assert mod.main(["--rows", str(rows_file), "--baseline", str(baseline), *N_BOOT]) == 0
    out = capsys.readouterr().out
    strat_none = next(l for l in out.splitlines() if l.strip().startswith("strat_none"))
    assert "CONSISTENT" in strat_none and "vacuous" in strat_none and "not evidence" in strat_none
    assert f"{len(VIEWS) - 1} substantive view(s)" in out and "plus 1 empty stratum" in out
    assert mod.is_vacuous({"n": 0, "row": None, "clustered": None})
    assert not mod.is_vacuous({"n": 4, "row": [0.8, 0.0, 2.0], "clustered": None})


def test_a_moved_row_accounting_or_reason_string_is_also_a_difference(tmp_path, capsys):
    """I2c. The check compares every per-view field flip_report writes, not just the numbers: a changed
    `dropped` count is one of the corruptions it is advertised as catching, and the reason strings pin down
    *why* a view has no interval."""
    mod = _script()
    rows_file, baseline = _baseline(mod, tmp_path, _rows())
    for field, value in (("dropped", 7), ("filtered", 3), ("runs", 99), ("clustered_why", "something else")):
        recorded = json.loads(baseline.read_text())
        recorded["views"]["all"][field] = value
        moved = tmp_path / f"moved-{field}.json"
        moved.write_text(json.dumps(recorded))
        capsys.readouterr()
        assert mod.main(["--rows", str(rows_file), "--baseline", str(moved), *N_BOOT]) == 3, field
        assert f"{field}:" in capsys.readouterr().out, field


def test_a_view_that_moved_is_exit_3_and_leaves_the_record_standing(tmp_path, capsys):
    mod = _script()
    rows_file, baseline = _baseline(mod, tmp_path, _rows())
    recorded = json.loads(baseline.read_text())
    recorded["views"]["all"]["row"] = [0.123, 0.0, 1.0]            # as if the rule had changed under us
    baseline.write_text(json.dumps(recorded))
    capsys.readouterr()
    assert mod.main(["--rows", str(rows_file), "--baseline", str(baseline), *N_BOOT]) == 3
    cap = capsys.readouterr()
    assert "all" in cap.out and "DIFFERS" in cap.out and "0.123" in cap.out
    assert "system of record" in cap.err and "report this" in cap.err


def test_the_totals_line_matches_the_runs_own_counts(tmp_path, capsys):
    """The line to cross-check against flips.md's own "Flipped episodes: N of M" header."""
    mod = _script()
    rows = _rows()
    rows_file = _write(tmp_path / "run" / "metrics.jsonl", rows)
    assert mod.main(["--rows", str(rows_file), "--no-baseline", *N_BOOT]) == 0
    flipped = sum(r["n_flipped"] for r in rows)
    evaluated = sum(r["n_eval_episodes"] for r in rows)
    out = capsys.readouterr().out
    assert f"flipped episodes: {flipped} of {evaluated}" in out
    assert f"{len(rows)} rows from 2 runs" in out and FLIP_RULE in out


# --------------------------------------------------------------------------- the one shared rule
def test_rows_scored_under_another_rule_are_refused(tmp_path, capsys):
    """`bcwm/eval/flips.py` names another convention live in this repo (the flip investigation's findings and
    `sim_absorbing.py`: median zz > 0.5 over the last 50). Pooling it with this one is the mistake caught here."""
    mod = _script()
    rows = _rows()
    rows[2]["flip_rule"] = "torso_zz median>0.5 over last 50"
    rows_file = _write(tmp_path / "run" / "metrics.jsonl", rows)
    assert mod.main(["--rows", str(rows_file), "--no-baseline", *N_BOOT]) == 2
    err = capsys.readouterr().err
    assert "was scored under flip_rule 'torso_zz median>0.5 over last 50'" in err
    assert FLIP_RULE in err and "diag_flips.py" in err      # the replay is the way to re-score it properly


def test_a_whole_run_on_the_old_rule_is_refused_and_never_pooled(tmp_path, capsys):
    """Review Focus 5. The test above taints one row of an otherwise-canonical run; this is the case that
    actually exists on disk -- run A and G1 were scored end to end under the superseded rule ("flipped if
    tail-median zz < 0.5": threshold 0.5 -> 0.3 and tail 50 -> 100, which act in OPPOSITE directions, so the
    old and new `flip_rate` are incomparable in no guaranteed direction). A uniformly old-rule run must be
    refused with exit 2, exactly like a mixed one: there is no quorum rule by which agreeing rows outvote the
    code's own `FLIP_RULE`.

    Exit 2 alone would not establish "never pooled", so this also asserts the totals line is absent: the script
    prints `row_totals` only after `check_rule` passes, so its absence is what proves no rows were merged, no
    report was built and no baseline comparison ran."""
    mod = _script()
    old_rule = "flipped if tail-median zz < 0.5"
    rows = _rows(n_runs=2, per_run=5, flip_rule=old_rule)       # `_rows` applies the edit to EVERY row
    assert {r["flip_rule"] for r in rows} == {old_rule}         # the whole run, not one stray row
    rows_file = _write(tmp_path / "run" / "metrics.jsonl", rows)

    assert mod.main(["--rows", str(rows_file), "--no-baseline", *N_BOOT]) == 2

    captured = capsys.readouterr()          # once: readouterr() clears the buffer, so a second call is empty
    out, err = captured.out, captured.err
    assert f"was scored under flip_rule {old_rule!r}" in err
    assert FLIP_RULE in err and "diag_flips.py" in err          # the replay, not a pooled number
    assert "rows from" not in out                               # `row_totals` never ran: nothing was pooled


def test_rows_written_before_the_flip_columns_are_refused(tmp_path, capsys):
    mod = _script()
    rows = _rows()
    del rows[0]["flip_rate"]
    del rows[1]["flip_rule"]
    rows_file = _write(tmp_path / "run" / "metrics.jsonl", rows)
    assert mod.main(["--rows", str(rows_file), "--no-baseline", *N_BOOT]) == 2
    err = capsys.readouterr().err
    assert "has no flip_rate" in err and "has no flip_rule" in err
    assert "cannot be re-scored from rows" in err


# --------------------------------------------------------------------------- rows in, reports out
def test_pools_several_rows_files_and_reads_the_keep_set_off_the_rows(tmp_path, capsys):
    """Why this script exists next to `diag_flips --from-rows`: g2 is flat (`runs/g2/<arm>-s<seed>`), while
    `--from-rows` only walks the pilot's `<out-root>/<arm>/s<seed>` tree. Arms and seeds come from the rows."""
    mod = _script()
    rows = _rows()
    first = [r for r in rows if r["arm"] == "ours"]
    second = [r for r in rows if r["arm"] != "ours"]
    a = _write(tmp_path / "ours-s0" / "metrics.jsonl", first)
    b = _write(tmp_path / "ensemble-s0" / "metrics.jsonl", second)
    assert mod.main(["--rows", str(a), str(b), "--no-baseline", *N_BOOT]) == 0
    out = capsys.readouterr().out
    assert f"{len(rows)} checkpoint rows from 2 runs" in out     # both files pooled, neither dropped
    assert f"{len(rows)} rows from 2 runs (ensemble/s0, ours/s0)" in out


def test_writes_the_report_the_views_and_the_merged_rows(tmp_path, capsys):
    mod = _script()
    rows = _rows()
    rows_file = _write(tmp_path / "run" / "metrics.jsonl", rows)
    report, views, merged = tmp_path / "o" / "f.md", tmp_path / "o" / "f.json", tmp_path / "o" / "rows.jsonl"
    assert mod.main(["--rows", str(rows_file), "--no-baseline", "--report", str(report),
                     "--summary-json", str(views), "--rows-out", str(merged), *N_BOOT]) == 0
    text = report.read_text()
    assert text.index("PRE-REGISTERED") < text.index("POST-HOC")
    assert text in capsys.readouterr().out
    assert set(json.loads(views.read_text())["views"]) == set(VIEWS)
    assert [json.loads(l) for l in merged.read_text().splitlines()] == rows


def test_excluding_steps_or_changing_n_boot_skips_the_comparison(tmp_path, capsys):
    """Either makes the numbers incomparable with the recorded ones, so the check says so instead of crying
    DIFFERS at a difference it caused itself."""
    mod = _script()
    rows = _rows()
    rows_file, baseline = _baseline(mod, tmp_path, rows)
    step = rows[0]["step"]
    capsys.readouterr()
    assert mod.main(["--rows", str(rows_file), "--baseline", str(baseline),
                     "--exclude-steps", str(step), *N_BOOT]) == 0
    out = capsys.readouterr().out
    assert "baseline comparison skipped" in out and f"excluded [{step}]" in out
    assert mod.main(["--rows", str(rows_file), "--baseline", str(baseline), "--n-boot", "41",
                     "--baseline-n-boot", "40"]) == 0
    assert "baseline comparison skipped" in capsys.readouterr().out


def test_a_missing_baseline_is_skipped_not_an_error(tmp_path, capsys):
    mod = _script()
    rows_file = _write(tmp_path / "run" / "metrics.jsonl", _rows())
    assert mod.main(["--rows", str(rows_file), *N_BOOT]) == 0   # default baseline: flips.json beside the rows
    out = capsys.readouterr().out
    assert "baseline comparison skipped" in out and "flips.json to compare against" in out


def test_missing_and_empty_rows_files_are_exit_2(tmp_path, capsys):
    mod = _script()
    assert mod.main(["--rows", str(tmp_path / "nope.jsonl"), *N_BOOT]) == 2
    assert "no rows file" in capsys.readouterr().err
    empty = _write(tmp_path / "empty.jsonl", [])
    assert mod.main(["--rows", str(empty), *N_BOOT]) == 2
    assert "holds no rows" in capsys.readouterr().err


def test_baseline_and_no_baseline_are_exclusive(tmp_path):
    with pytest.raises(SystemExit):
        _script().main(["--rows", str(tmp_path / "r.jsonl"), "--baseline", "b.json", "--no-baseline"])


# --------------------------------------------------------------------------- pure helper
def test_compare_views_flags_a_view_present_on_only_one_side():
    mod = _script()
    new = {"all": {"n": 2, "row": [1.0, 0.0, 2.0], "clustered": None}}
    lines, differs, substantive = mod.compare_views(new, {**new, "extra": {"n": 1}}, tol=1e-9)
    assert differs and any("only in the baseline" in l for l in lines)
    lines, differs, substantive = mod.compare_views(new, new, tol=1e-9)
    assert not differs and all("CONSISTENT" in l for l in lines) and substantive == 1
    moved = {"all": {"n": 2, "row": [1.0 + 1e-6, 0.0, 2.0], "clustered": None}}
    assert mod.compare_views(moved, new, tol=1e-9)[1]
    assert not mod.compare_views(moved, new, tol=1e-3)[1]
    empty = {"strat_none": {"n": 0, "row": None, "clustered": None, "why": "too few rows"}}
    lines, differs, substantive = mod.compare_views(empty, empty, tol=1e-9)
    assert not differs and substantive == 0 and "vacuous" in lines[0]   # agreed, but carries no statistic
