import csv
import importlib.util
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

import bcwm.pipeline.pilot as pilot
import bcwm.pipeline.report as report
import bcwm.pipeline.sweep as sweep
from bcwm.eval.diagnostic import KEYS
from bcwm.pipeline.report import SettingRow
from bcwm.pipeline.sweep import Run
from bcwm.published import PUBLISHED

STEPS = 20          # the "final checkpoint" step of every synthetic run
SEEDS = sweep.SEEDS


def _row(run: Run, step: int, score: float, rng, **extra) -> dict:
    """One synthetic checkpoint row with every field a real row carries (finite, random diagnostics)."""
    row = {"arm": run.arm, "task": run.task, "dataset": run.dataset, "seed": run.seed, "step": step,
           "score": score, "gap": float(rng.normal()), "v_scale": float(rng.uniform(1, 2)),
           "mean_len": 3.0, "zero_len_frac": 0.1, "threshold": 0.5, "config_stamp": "stampA"}
    row.update({k: float(rng.uniform(0.1, 1.0)) for k in KEYS})
    row.update(extra)
    return row


def _write(out_root, run: Run, rows: list[dict], torn: bool = False) -> Path:
    d = sweep.run_dir(out_root, run)
    d.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in rows) + ('{"step": 1, "sc' if torn else "")
    (d / "metrics.jsonl").write_text(text)
    return d


def _make(out_root, run: Run, final: float, steps=(STEPS // 2, STEPS), seed_offset: int = 0, **extra) -> list[dict]:
    rng = np.random.default_rng(1000 * seed_offset + 17 * run.seed + zlib.crc32(run.arm.encode()) % 997)
    rows = [_row(run, s, final if s == steps[-1] else final - 1.0, rng, **extra) for s in steps]
    _write(out_root, run, rows)
    return rows


def _runs(out_root, scores: dict, n_seeds: int = 3, **extra) -> dict[Run, list[dict]]:
    """Write ours/base runs for every setting from `scores[(task, dataset)] = (ours_final, base_final)`; each
    seed's final score is offset by +-0.5*seed so the std is not zero."""
    for (task, dataset), (ours, base) in scores.items():
        for seed in SEEDS[:n_seeds]:
            for arm, v in (("ours", ours), ("base", base)):
                _make(out_root, Run(task, dataset, arm, seed), v + 0.5 * seed, **extra)
    return sweep_runs(out_root)


def sweep_runs(out_root, name: str = "main") -> dict[Run, list[dict]]:
    return report.load_sweep(name, out_root, None, STEPS)


def _scores(ours_wins: int) -> dict:
    """Published best + 1 for ours in the first `ours_wins` settings, best - 10 elsewhere; base is always 20 lower."""
    out = {}
    for i, (key, p) in enumerate(PUBLISHED.items()):
        ours = p["best"] + 1 if i < ours_wins else p["best"] - 10
        out[key] = (ours, ours - 20)
    return out


# --------------------------------------------------------------------------- loading
def test_load_sweep_skips_missing_torn_and_empty_files_and_keeps_incomplete_runs(tmp_path):
    key = ("walker_walk", "mixed")
    ok, short, torn = (Run(*key, "ours", s) for s in SEEDS)
    empty = Run(*key, "base", 0)                               # base seeds 1-2 have no file at all
    _make(tmp_path, ok, 50.0)
    _make(tmp_path, short, 50.0, steps=(STEPS // 2,))
    _write(tmp_path, torn, [_row(torn, STEPS, 1.0, np.random.default_rng(0))], torn=True)
    _write(tmp_path, empty, [])
    runs = sweep_runs(tmp_path)
    assert set(runs) == {ok, short}
    assert report.run_complete(runs[ok], STEPS) and not report.run_complete(runs[short], STEPS)


def test_load_sweep_returns_only_runs_that_exist(tmp_path):
    runs = _runs(tmp_path, {("walker_walk", "mixed"): (50.0, 30.0)})
    assert set(runs) == {Run("walker_walk", "mixed", a, s) for a in ("ours", "base") for s in SEEDS}


def test_load_sweep_reads_the_pilot_directory_when_it_is_complete(tmp_path):
    pilot_root, out = tmp_path / "pilot", tmp_path / "out"
    run = Run(pilot.TASK, pilot.DATASET, "ours", 0)
    rng = np.random.default_rng(0)
    d = pilot.run_dir(pilot_root, "ours", 0)
    d.mkdir(parents=True)
    (d / "metrics.jsonl").write_text(json.dumps(_row(run, STEPS, 77.0, rng)) + "\n")
    runs = report.load_sweep("main", out, pilot_root, STEPS)
    assert runs[run][-1]["score"] == 77.0 and set(runs) == {run}


# --------------------------------------------------------------------------- main table
def test_main_table_counts_wins_against_published_best(tmp_path):
    runs = _runs(tmp_path, _scores(ours_wins=4))
    lines = report.main_table(runs, STEPS)
    text = "\n".join(lines)
    assert "≥ best 4/6" in text and "beats base 6/6" in text
    cheetah = next(l for l in lines if l.startswith("| cheetah_run / medium "))
    assert "53.0 (DrQ+BC)" in cheetah and "± " in cheetah and "(n=3)" in cheetah
    assert sum(l.startswith("| ") and "/" in l.split("|")[1] for l in lines) == 6


def test_main_table_best_published_method_is_the_argmax_column(tmp_path):
    runs = _runs(tmp_path, _scores(ours_wins=0))
    lines = report.main_table(runs, STEPS)
    for (task, dataset), p in PUBLISHED.items():
        method = max((m for m in p if m != "best"), key=p.get)
        line = next(l for l in lines if l.startswith(f"| {task} / {dataset} "))
        assert f"{p['best']:.1f} ({method})" in line


def test_incomplete_setting_never_counts(tmp_path):
    scores = _scores(ours_wins=4)
    runs = _runs(tmp_path, scores)
    before = report.win_bar(report.main_rows(runs, STEPS))
    # setting 0 is a win: take its third `ours` seed back to a mid-run checkpoint
    task, dataset = next(iter(PUBLISHED))
    _make(tmp_path, Run(task, dataset, "ours", 2), 999.0, steps=(STEPS // 2,))
    lines = report.main_table(sweep_runs(tmp_path), STEPS)
    row = next(l for l in lines if l.startswith(f"| {task} / {dataset} "))
    assert "incomplete (2/3)" in row
    assert "999" not in row                      # the half-finished run's score is not used
    assert row.rstrip().endswith("| no | no |")
    after = report.win_bar(report.main_rows(sweep_runs(tmp_path), STEPS))
    assert "≥ best 4/6" in before and "≥ best 3/6" in after


def test_run_with_a_null_final_score_is_not_complete(tmp_path):
    runs = _runs(tmp_path, {("walker_walk", "mixed"): (50.0, 30.0)})
    run = Run("walker_walk", "mixed", "base", 1)
    runs[run] = runs[run][:-1] + [{**runs[run][-1], "score": None}]
    row = next(r for r in report.main_rows(runs, STEPS) if r.setting == ("walker_walk", "mixed"))
    assert len(row.base) == 2 and not row.complete


def test_beats_base_uses_the_pilot_returns_rule(tmp_path):
    # ours is 0.2 above base: that mean gap is below the pooled std (seed offsets add spread), so no win
    key = ("walker_walk", "mixed")
    runs = _runs(tmp_path, {key: (50.0, 49.8)})
    row = next(r for r in report.main_rows(runs, STEPS) if r.setting == key)
    assert row.beats_base == pilot.returns_win(row.ours, row.base) and not row.beats_base
    runs = _runs(tmp_path, {key: (50.0, 20.0)})
    assert next(r for r in report.main_rows(runs, STEPS) if r.setting == key).beats_base


def _srow(ge_best: bool, beats: bool, i: int = 0) -> SettingRow:
    return SettingRow(("t", f"d{i}"), [1.0, 2.0, 3.0], [0.0, 0.0, 0.0], 1.0, "BC", beats, ge_best, True)


def test_win_bar_needs_both_conditions():
    def bar(k, m):
        return report.win_bar([_srow(i < k, i < m, i) for i in range(6)])
    assert bar(4, 4).endswith("MET") and "NOT MET" not in bar(4, 4)
    assert "≥ best 4/6" in bar(4, 3) and "beats base 3/6" in bar(4, 3) and bar(4, 3).endswith("NOT MET")
    assert bar(3, 6).endswith("NOT MET")
    assert bar(6, 6).endswith("MET") and bar(0, 0).endswith("NOT MET")


# --------------------------------------------------------------------------- ablation
def _ablation_runs(tmp_path):
    key = sweep.ABLATION_SETTING
    for arm, final, tgt, matched in (("ours", 60.0, 5.0, 5.5), ("ensemble", 55.0, None, None),
                                     ("fixed", 40.0, 4.0, 4.0)):
        for seed in SEEDS:
            run = Run(*key, arm, seed)
            extra = {} if tgt is None else {"agent_target_mean_len": tgt, "agent_matched_mean_len": matched}
            _make(tmp_path, run, final + seed, **extra)
    # a different setting must not leak into the ablation table
    runs = {}
    for name in ("ablation", "main"):
        runs |= sweep_runs(tmp_path, name)
    other = Run("walker_walk", "mixed", "pixel", 0)
    runs[other] = _make(tmp_path, other, 1.0)
    return runs


def test_ablation_table_reports_length_match_error(tmp_path):
    lines = report.ablation_table(_ablation_runs(tmp_path), STEPS)
    by_arm = {l.split("|")[1].strip(): l for l in lines if l.startswith("| ") and "---" not in l}
    arms = ["ours", "ensemble", "pixel", "fixed", "no_support", "no_calib", "no_rank"]   # every ablation arm
    assert set(by_arm) == {"arm", *arms}                                # none vanishes; no base (not loaded)
    assert "61.0 ± 1.0 (n=3)" in by_arm["ours"]
    assert by_arm["ours"].split("|")[-2].strip() == "0.50"             # |5.5 - 5| averaged over checkpoints
    assert by_arm["fixed"].split("|")[-2].strip() == "0.00"
    assert by_arm["ensemble"].split("|")[-2].strip() == "—"            # no matched columns on this arm
    assert [l.split("|")[1].strip() for l in lines[2:]] == arms


def test_ablation_table_shows_an_arm_with_no_runs_as_zero_of_zero(tmp_path):
    lines = report.ablation_table(_ablation_runs(tmp_path), STEPS)     # the only pixel run is of another setting
    pixel = next(l for l in lines if l.startswith("| pixel "))
    cells = [c.strip() for c in pixel.split("|")[1:-1]]
    assert cells[1] == "0/0" and cells[2] == "—" and cells[3] == "n/a"
    assert not any(l.startswith("| base ") for l in lines)


def test_ablation_table_keeps_a_loaded_arm_outside_the_ablation_sweep(tmp_path):
    """`base` is not an ablation arm, but the pilot's `base` runs in this setting are a reference row."""
    runs = _ablation_runs(tmp_path)
    for seed in SEEDS:
        run = Run(*sweep.ABLATION_SETTING, "base", seed)
        runs[run] = _make(tmp_path, run, 10.0)
    lines = report.ablation_table(runs, STEPS)
    assert "3/3" in next(l for l in lines if l.startswith("| base "))


def test_table_functions_require_agent_steps(tmp_path):
    runs = _ablation_runs(tmp_path)
    with pytest.raises(TypeError):
        report.ablation_table(runs)
    with pytest.raises(TypeError):
        report.diagnostic_tables(runs)


def test_ablation_table_final_gap_and_length_columns(tmp_path):
    runs = _ablation_runs(tmp_path)
    lines = report.ablation_table(runs, STEPS)
    ours = next(l for l in lines if l.startswith("| ours "))
    final_gaps = [runs[Run(*sweep.ABLATION_SETTING, "ours", s)][-1]["gap"] for s in SEEDS]
    cells = [c.strip() for c in ours.split("|")]
    assert f"{np.mean(final_gaps):.2f}" in cells
    assert "3.00" in cells and "0.100" in cells      # mean_len and zero_len_frac


def test_ablation_table_ignores_an_incomplete_run_in_the_score(tmp_path):
    runs = _ablation_runs(tmp_path)
    run = Run(*sweep.ABLATION_SETTING, "ours", 2)
    runs[run] = runs[run][:1]                                          # back to the mid-run checkpoint
    ours = next(l for l in report.ablation_table(runs, STEPS) if l.startswith("| ours "))
    assert "(n=2)" in ours and "2/3" in ours


# --------------------------------------------------------------------------- diagnostic
def _diag_runs(tmp_path, null_oracle_pixel_in: int = 0):
    """Two settings x 2 arms x 2 seeds x 4 checkpoints; the first `null_oracle_pixel_in` rows (in run order)
    get a null `oracle_pixel_err`."""
    runs, n = {}, 0
    for task, dataset in (("walker_walk", "mixed"), ("cheetah_run", "medium")):
        for arm in ("ours", "base"):
            for seed in (0, 1):
                run = Run(task, dataset, arm, seed)
                rng = np.random.default_rng(zlib.crc32(f'{task}/{arm}'.encode()) % 1000 + seed)
                rows = [_row(run, s, 50.0, rng) for s in (5, 10, 15, STEPS)]
                for r in rows:
                    if n < null_oracle_pixel_in:
                        r["oracle_pixel_err"] = None
                        n += 1
                runs[run] = rows
    return runs


def _table_row(lines, *prefix):
    return next(l for l in lines if l.startswith("| " + " | ".join(prefix)))


def test_diagnostic_drops_null_rows_and_reports_count(tmp_path):
    runs = _diag_runs(tmp_path, null_oracle_pixel_in=3)
    lines = report.diagnostic_tables(runs, STEPS, n_boot=40)
    pooled_start = lines.index("### Pooled")
    pooled = lines[pooled_start:lines.index("### Per setting")]
    row = _table_row(pooled, "oracle_pixel_err | ")
    assert row.split("|")[-3].strip() == "29" and row.split("|")[-2].strip() == "3"      # 32 rows, 3 dropped
    assert _table_row(pooled, "oracle_latent_err | ").split("|")[-2].strip() == "0"
    contrast = _table_row(lines[lines.index("### Contrasts"):], "oracle_bellman_err − oracle_pixel_err")
    assert contrast.split("|")[-2].strip() == "3"


def test_diagnostic_tables_have_pooled_per_setting_and_contrast_sections(tmp_path):
    lines = report.diagnostic_tables(_diag_runs(tmp_path), STEPS, n_boot=40)
    text = "\n".join(lines)
    for k in KEYS:
        assert f"| {k} | " in text
    assert "| oracle_bellman_err / v_scale | " in text and "| deploy_td_residual / v_scale | " in text
    for other in ("oracle_pixel_err", "oracle_latent_err", "oracle_td_residual"):
        assert f"oracle_bellman_err − {other}" in text
    assert "walker_walk / mixed" in text and "cheetah_run / medium" in text
    assert "32 checkpoint rows from 8 complete runs" in text


def test_diagnostic_skips_incomplete_runs_and_thin_settings(tmp_path):
    runs = _diag_runs(tmp_path)
    for r in list(runs):
        if r.task == "cheetah_run" and r.seed == 1:
            runs[r] = runs[r][:2]                       # mid-run only: not complete
    runs = {r: rows for r, rows in runs.items() if not (r.task == "cheetah_run" and r.arm == "base")}
    lines = report.diagnostic_tables(runs, STEPS, n_boot=40)
    text = "\n".join(lines)
    assert "20 checkpoint rows from 5 complete runs" in text   # 4 walker runs + cheetah ours s0
    per_setting = "\n".join(lines[lines.index("### Per setting"):lines.index("### Contrasts")])
    assert "walker_walk / mixed" in per_setting and "cheetah_run / medium" not in per_setting


def test_diagnostic_marks_too_few_rows_as_insufficient(tmp_path):
    run_a, run_b = Run("walker_walk", "mixed", "ours", 0), Run("walker_walk", "mixed", "ours", 1)
    rng = np.random.default_rng(0)
    runs = {run_a: [_row(run_a, STEPS, 1.0, rng)], run_b: [_row(run_b, STEPS, 1.0, rng)]}
    lines = report.diagnostic_tables(runs, STEPS, n_boot=20)
    assert "insufficient data" in _table_row(lines, "oracle_pixel_err | ")


# --------------------------------------------------------------------------- csv + write_reports
def test_csv_has_one_row_per_checkpoint_with_group_column(tmp_path):
    runs = _diag_runs(tmp_path)
    runs[Run("walker_walk", "mixed", "ours", 1)] = runs[Run("walker_walk", "mixed", "ours", 1)][:2]    # incomplete
    runs[Run("walker_walk", "mixed", "ours", 0)][0]["agent_target_mean_len"] = 4.0
    path = tmp_path / "rows.csv"
    report.write_csv(runs, STEPS, path)
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == sum(len(v) for v in runs.values()) == 30
    assert rows[0]["group"] == "ours/walker_walk/mixed/0"
    assert {r["group"] for r in rows} == {f"{r.arm}/{r.task}/{r.dataset}/{r.seed}" for r in runs}
    assert rows[0]["agent_target_mean_len"] == "4.0" and rows[1]["agent_target_mean_len"] == ""
    assert {r["complete"] for r in rows if r["group"] == "ours/walker_walk/mixed/1"} == {"False"}
    assert set(KEYS) <= set(rows[0]) and {"step", "score", "gap", "v_scale", "mean_len"} <= set(rows[0])


def test_csv_writes_nulls_as_empty_cells(tmp_path):
    runs = _diag_runs(tmp_path, null_oracle_pixel_in=2)
    path = tmp_path / "rows.csv"
    report.write_csv(runs, STEPS, path)
    rows = list(csv.DictReader(path.open()))
    assert rows[0]["oracle_pixel_err"] == "" and rows[1]["oracle_pixel_err"] == "" and rows[2]["oracle_pixel_err"]


def test_diagnostic_report_has_an_exploratory_coverage_table_and_csv_columns(tmp_path):
    from bcwm.eval.diagnostic import COVERAGE_KEYS
    out = tmp_path / "sweeps"
    _runs(out, _scores(ours_wins=4), **{k: 0.8 for k in COVERAGE_KEYS})
    results = tmp_path / "results"
    report.write_reports(["main"], out, None, results, STEPS, n_boot=30)
    text = (results / "diagnostic.md").read_text()
    pre, cov = text.split("### Coverage (exploratory)")
    assert not any(k in pre for k in COVERAGE_KEYS)  # outside every correlation and contrast table
    assert "| ours | 0.800 | 0.800 | 0.800 | 0.800 | 36 / 36 |" in cov
    header = (results / "diagnostic_rows.csv").read_text().splitlines()[0].split(",")
    assert header[:len(report.CSV_LEAD)] == list(report.CSV_LEAD) and set(COVERAGE_KEYS) <= set(header)


def test_write_reports_creates_the_four_files(tmp_path):
    out = tmp_path / "sweeps"
    _runs(out, _scores(ours_wins=4))
    results = tmp_path / "nested" / "results"
    paths = report.write_reports(["main"], out, None, results, STEPS, n_boot=30)
    assert {p.name for p in paths} == {"main.md", "ablation.md", "diagnostic.md", "diagnostic_rows.csv"}
    assert all(p.is_file() and p.parent == results for p in paths)
    assert "≥ best 4/6" in (results / "main.md").read_text()
    assert len(list(csv.DictReader((results / "diagnostic_rows.csv").open()))) == 36 * 2


def _warning_line(path):
    return next((l for l in path.read_text().splitlines() if l.startswith("**Warning:**")), None)


def test_reports_warn_when_runs_from_different_stamps_are_mixed(tmp_path):
    out = tmp_path / "sweeps"
    _runs(out, _scores(ours_wins=4))                                   # all stampA
    for seed in SEEDS:                                                 # a few runs from another config / old code
        _make(out, Run("walker_walk", "mixed", "ours", seed), 50.0, config_stamp="stampB")
    _make(out, Run("walker_walk", "mixed", "base", 0), 30.0, config_stamp=None)
    results = tmp_path / "res"
    report.write_reports(["main"], out, None, results, STEPS, n_boot=20)
    for name in ("main.md", "ablation.md", "diagnostic.md"):
        line = _warning_line(results / name)
        assert line is not None, name
        assert line.startswith("**Warning:** runs from 3 different configs/code versions are mixed: ")
        assert "stampA: 32" in line and "stampB: 3" in line and "unstamped: 1" in line
        assert results.joinpath(name).read_text().splitlines().index(line) <= 4     # near the top


def test_reports_do_not_warn_when_every_run_has_the_same_stamp(tmp_path):
    out = tmp_path / "sweeps"
    _runs(out, _scores(ours_wins=4))
    results = tmp_path / "res"
    report.write_reports(["main"], out, None, results, STEPS, n_boot=20)
    assert all(_warning_line(results / n) is None for n in ("main.md", "ablation.md", "diagnostic.md"))


def test_reports_warn_when_no_run_carries_a_stamp(tmp_path):
    out = tmp_path / "sweeps"
    _runs(out, {("walker_walk", "mixed"): (50.0, 30.0)}, config_stamp=None)
    report.write_reports(["main"], out, None, tmp_path / "res", STEPS, n_boot=20)
    line = _warning_line(tmp_path / "res" / "main.md")
    assert line is not None and "unstamped: 6" in line


def test_report_loads_a_stale_complete_pilot_run_rather_than_dropping_it(tmp_path):
    pilot_root, out = tmp_path / "pilot", tmp_path / "out"
    run = Run(pilot.TASK, pilot.DATASET, "ours", 0)
    d = pilot.run_dir(pilot_root, "ours", 0)
    d.mkdir(parents=True)
    (d / "metrics.jsonl").write_text(json.dumps(_row(run, STEPS, 77.0, np.random.default_rng(0))) + "\n")
    _make(out, Run(pilot.TASK, pilot.DATASET, "base", 0), 10.0, config_stamp="stampB")
    report.write_reports(["main"], out, pilot_root, tmp_path / "res", STEPS, n_boot=20)
    line = _warning_line(tmp_path / "res" / "main.md")
    assert "stampA: 1" in line and "stampB: 1" in line


def test_write_reports_survives_an_empty_sweep(tmp_path):
    paths = report.write_reports(["ablation"], tmp_path / "none", None, tmp_path / "res", STEPS, n_boot=20)
    assert all(p.is_file() for p in paths)
    assert "incomplete (0/3)" in (tmp_path / "res" / "main.md").read_text()


# --------------------------------------------------------------------------- CLI
def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "sweep.py"
    spec = importlib.util.spec_from_file_location("sweep_script_report", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_cli_report_writes_the_reports(tmp_path, capsys):
    script = _load_script()
    out = tmp_path / "o"
    _runs(out, _scores(ours_wins=4))
    steps = script.Config.tiny().agent_steps
    for run in sweep.runs_for("main"):          # the tiny config's final checkpoint
        d = sweep.run_dir(out, run)
        rows = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines()]
        rows[-1]["step"] = steps
        (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    code = script.main(["report", "--sweep", "main", "--tiny", "--out-root", str(out),
                        "--results-dir", str(tmp_path / "res")])
    assert code == 0
    assert "≥ best 4/6" in (tmp_path / "res" / "main.md").read_text()
    assert str(tmp_path / "res" / "main.md") in capsys.readouterr().out


def test_cli_report_defaults_to_every_sweep():
    script = _load_script()
    args = script.build_parser().parse_args(["report"])
    assert args.cmd == "report" and args.results_dir == Path("results")
    assert args.sweep is None
