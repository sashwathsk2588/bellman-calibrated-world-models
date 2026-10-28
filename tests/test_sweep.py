import importlib.util
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import write_synthetic_dataset
from test_eval import fake_env_factory

import bcwm.agent.recalib as recalib
import bcwm.pipeline.pilot as pilot
import bcwm.pipeline.sweep as sweep
from bcwm.agent.td3bc import ARMS
from bcwm.config import Config
from bcwm.pipeline.costlog import CostLedger
from bcwm.pipeline.run import run_stamp
from bcwm.pipeline.sweep import Run
from bcwm.published import PUBLISHED

CFG = replace(Config.tiny(), agent_steps=20, ckpt_every=10)
STAMP = run_stamp(CFG)


def _finish(out_dir: Path, cfg: Config = CFG, stamp="current") -> None:
    """Write a metrics file that ends with the final checkpoint, as a finished run would, stamped with
    `run_stamp(cfg)` (`stamp=None`: an old run with no `config_stamp`; another string: that stamp)."""
    stamp = run_stamp(cfg) if stamp == "current" else stamp
    extra = {} if stamp is None else {"config_stamp": stamp}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.jsonl").write_text(
        json.dumps({"step": cfg.agent_steps // 2, **extra}) + "\n" + json.dumps({"step": cfg.agent_steps, **extra}) + "\n")


def _record_runs(ledger: CostLedger, hours: list[float]) -> None:
    for i, h in enumerate(hours):
        ledger.record(f"run{i}", "phase1_world_model", h / 2, 1.0)
        ledger.record(f"run{i}", "phase3_agent", h / 2, 1.0)


# --------------------------------------------------------------------------- run lists
def test_settings_are_the_published_settings_in_table_order():
    assert sweep.SETTINGS == tuple(PUBLISHED) and len(sweep.SETTINGS) == 6
    assert sweep.ABLATION_SETTING in sweep.SETTINGS and sweep.PIVOT_SETTING in sweep.SETTINGS
    assert sweep.ABLATION_SETTING == (pilot.TASK, pilot.DATASET)


def test_arm_order_is_derived_from_the_arm_table_with_ranked_arms_first():
    order = sweep.ARM_ORDER
    assert order[0] == "ours" and set(order) == set(ARMS) and len(order) == len(ARMS)
    n_ranked = sum(ARMS[a].ranked for a in order)
    assert all(ARMS[a].ranked for a in order[:n_ranked]) and not any(ARMS[a].ranked for a in order[n_ranked:])
    assert order[n_ranked:] == ("base", "no_rank")


def test_main_sweep_has_36_runs_in_cache_friendly_order():
    runs = sweep.runs_for("main")
    assert len(runs) == 36 == len(set(runs))
    assert [r.arm for r in runs[:2]] == ["ours", "base"]
    # grouped by setting, then seed; `ours` before `base` within each (setting, seed)
    groups = [runs[i:i + 2] for i in range(0, 36, 2)]
    assert [(g[0].task, g[0].dataset) for g in groups[::3]] == list(sweep.SETTINGS)
    for g in groups:
        assert (g[0].task, g[0].dataset, g[0].seed) == (g[1].task, g[1].dataset, g[1].seed)
        assert (g[0].arm, g[1].arm) == ("ours", "base")
    assert [g[0].seed for g in groups[:3]] == [0, 1, 2]


def test_ablation_sweep_has_21_runs():
    runs = sweep.runs_for("ablation")
    assert len(runs) == 21 == len(set(runs))
    assert {(r.task, r.dataset) for r in runs} == {sweep.ABLATION_SETTING}
    assert {r.arm for r in runs} == set(sweep.SWEEPS["ablation"][1])
    # ranked arms precede the unranked `no_rank` inside every seed
    assert [r.arm for r in runs[:7]] == ["ours", "ensemble", "pixel", "fixed", "no_support", "no_calib", "no_rank"]


def test_pivot_sweep_has_9_runs_on_the_pivot_setting():
    runs = sweep.runs_for("pivot")
    assert len(runs) == 9 and {(r.task, r.dataset) for r in runs} == {sweep.PIVOT_SETTING}
    assert [r.arm for r in runs[:3]] == ["ours", "ensemble", "base"]


def test_unknown_sweep_names_the_known_ones():
    with pytest.raises(ValueError, match="main"):
        sweep.runs_for("nope")


def test_run_dir_layout(tmp_path):
    assert sweep.run_dir(tmp_path, Run("cheetah_run", "medium", "ours", 2)) == tmp_path / "cheetah_run-medium" / "ours" / "s2"


# --------------------------------------------------------------------------- pilot reuse
def test_locate_reuses_complete_pilot_runs(tmp_path):
    out, pil = tmp_path / "sweeps", tmp_path / "pilot"
    run = Run(pilot.TASK, pilot.DATASET, "ours", 0)
    assert sweep.locate(run, out, pil, CFG.agent_steps, STAMP) == sweep.run_dir(out, run)   # no pilot dir at all
    (pil / "ours" / "s0").mkdir(parents=True)
    (pil / "ours" / "s0" / "metrics.jsonl").write_text(json.dumps({"step": 10}) + "\n")
    assert sweep.locate(run, out, pil, CFG.agent_steps, STAMP) == sweep.run_dir(out, run)   # incomplete: fall back
    _finish(pil / "ours" / "s0")
    assert sweep.locate(run, out, pil, CFG.agent_steps, STAMP) == pil / "ours" / "s0"
    assert sweep.locate(run, out, None, CFG.agent_steps, STAMP) == sweep.run_dir(out, run)  # no pilot root given
    # a checkpoint of another config (step != agent_steps) is not a completed run
    assert sweep.locate(run, out, pil, 5000, STAMP) == sweep.run_dir(out, run)


@pytest.mark.parametrize("stamp", ["another-config", None])
def test_locate_does_not_reuse_a_complete_pilot_run_with_another_stamp(tmp_path, stamp):
    out, pil = tmp_path / "sweeps", tmp_path / "pilot"
    run = Run(pilot.TASK, pilot.DATASET, "ours", 0)
    _finish(pil / "ours" / "s0", stamp=stamp)
    assert pilot.is_complete(pil / "ours" / "s0", CFG.agent_steps)
    assert sweep.locate(run, out, pil, CFG.agent_steps, STAMP) == sweep.run_dir(out, run)
    assert sweep.locate(run, out, pil, CFG.agent_steps, None) == pil / "ours" / "s0"   # None: any stamp (reports)


def test_locate_ignores_complete_pilot_runs_of_other_settings_and_arms(tmp_path):
    out, pil = tmp_path / "sweeps", tmp_path / "pilot"
    for arm in ("ours", "pixel"):
        _finish(pil / arm / "s0")
    other_setting = Run(*sweep.PIVOT_SETTING, "ours", 0)
    not_a_pilot_arm = Run(pilot.TASK, pilot.DATASET, "pixel", 0)
    assert sweep.locate(other_setting, out, pil, CFG.agent_steps, STAMP) == sweep.run_dir(out, other_setting)
    assert sweep.locate(not_a_pilot_arm, out, pil, CFG.agent_steps, STAMP) == sweep.run_dir(out, not_a_pilot_arm)


# --------------------------------------------------------------------------- cost estimate
def test_run_hours_sums_phases_per_run_and_tolerates_a_missing_file_and_repeated_headers(tmp_path):
    ledger = CostLedger(tmp_path / "l.csv")
    assert ledger.run_hours() == {}
    ledger.record("a", "phase1", 1.0, 0.5)
    ledger.record("a", "phase3", 2.0, 0.5)
    ledger.record("b", "phase3", 0.25, 0.5)
    with open(ledger.path, "a") as f:   # two ledgers concatenated
        f.write("timestamp,run_id,phase,gpu_hours,usd_per_hour,usd\n")
    assert ledger.run_hours() == {"a": 3.0, "b": 0.25}


def test_estimate_uses_cap_until_three_runs_recorded(tmp_path):
    ledger = CostLedger(tmp_path / "l.csv")
    assert sweep.estimate_hours(CFG, ledger) == CFG.max_gpu_hours_per_run
    _record_runs(ledger, [1.0, 2.0])
    assert sweep.estimate_hours(CFG, ledger) == CFG.max_gpu_hours_per_run


def test_estimate_is_125pct_of_max_measured(tmp_path):
    ledger = CostLedger(tmp_path / "l.csv")
    _record_runs(ledger, [1.0, 2.0, 4.0])
    assert sweep.estimate_hours(CFG, ledger) == pytest.approx(5.0)
    capped = replace(CFG, max_gpu_hours_per_run=4.5)
    assert sweep.estimate_hours(capped, ledger) == 4.5   # never above the per-run cap


# --------------------------------------------------------------------------- launch
class _Calls(list):
    spend_hours = 0.0   # GPU-hours each fake run books in the ledger (at $1/h)


@pytest.fixture
def fake_run_arm(monkeypatch):
    calls = _Calls()

    def fake(cfg, arm, task, dataset, seed, data_root, cache_root, out_dir, env_factory=None, expected_len=None,
             ledger=None):
        calls.append(dict(arm=arm, task=task, dataset=dataset, seed=seed, out_dir=Path(out_dir),
                          expected_len=expected_len, ledger=ledger, data_root=data_root, cache_root=cache_root))
        if calls.spend_hours:
            ledger.record(f"{task}-{dataset}-s{seed}-{arm}", "phase3_agent", calls.spend_hours, 1.0)
        _finish(Path(out_dir), cfg)

    monkeypatch.setattr(sweep, "run_arm", fake)
    return calls


def _launch(tmp_path, ledger, sweep_name="ablation", cfg=CFG, **kw):
    return sweep.launch(cfg, sweep_name, tmp_path / "data", tmp_path / "cache", tmp_path / "out", ledger, **kw)


def test_launch_runs_in_order_into_the_sweep_layout(tmp_path, fake_run_arm):
    ledger = CostLedger(tmp_path / "l.csv")
    result = _launch(tmp_path, ledger)
    assert [Run(c["task"], c["dataset"], c["arm"], c["seed"]) for c in fake_run_arm] == sweep.runs_for("ablation")
    assert all(c["out_dir"] == sweep.run_dir(tmp_path / "out", Run(c["task"], c["dataset"], c["arm"], c["seed"]))
               for c in fake_run_arm)
    assert all(c["ledger"] is ledger and c["data_root"] == tmp_path / "data" for c in fake_run_arm)
    assert result.ran == sweep.runs_for("ablation") and result.exit_code == 0 and result.skipped == []


def test_launch_stops_at_budget_and_lists_skipped(tmp_path, fake_run_arm, capsys):
    cfg = replace(CFG, budget_usd=100.0, reserve_usd=0.0, gpu_usd_per_hour=1.0, max_gpu_hours_per_run=8.0)
    ledger = CostLedger(tmp_path / "l.csv")
    ledger.record("earlier", "phase1", 85.0, 1.0)      # $85 spent: one 8 h run ($93) fits, a second ($101) does not
    fake_run_arm.spend_hours = 8.0
    result = _launch(tmp_path, ledger, cfg=cfg)
    runs = sweep.runs_for("ablation")
    assert result.ran == runs[:1] and result.exit_code == 1
    assert result.skipped == runs[1:]
    out = capsys.readouterr().out
    assert "STOPPED" in out and "skipped runs (20)" in out
    assert "cheetah_run/medium/ensemble/s0" in out and "cheetah_run/medium/ours/s0" not in out.split("skipped")[-1]


def test_launch_with_a_nearly_spent_ledger_launches_nothing(tmp_path, fake_run_arm):
    cfg = replace(CFG, budget_usd=100.0, reserve_usd=0.0, gpu_usd_per_hour=1.0, max_gpu_hours_per_run=8.0)
    ledger = CostLedger(tmp_path / "l.csv")
    ledger.record("earlier", "phase1", 95.0, 1.0)
    result = _launch(tmp_path, ledger, cfg=cfg)
    assert fake_run_arm == [] and result.exit_code == 1 and result.skipped == sweep.runs_for("ablation")
    # ... unless the reserve may be spent
    cfg2 = replace(cfg, reserve_usd=50.0, budget_usd=150.0)
    assert _launch(tmp_path, ledger, cfg=cfg2).exit_code == 1
    assert _launch(tmp_path, ledger, cfg=cfg2, allow_reserve=True).exit_code == 0


def test_launch_skips_complete_runs_without_a_budget_check_and_reuses_the_pilot(tmp_path, fake_run_arm):
    pil = tmp_path / "pilot"
    _finish(pil / "ours" / "s0")                                            # pilot ours/s0 is complete
    _finish(sweep.run_dir(tmp_path / "out", Run(pilot.TASK, pilot.DATASET, "pixel", 0)))   # sweep-dir run is complete
    (pil / "ensemble" / "s0").mkdir(parents=True)
    (pil / "ensemble" / "s0" / "metrics.jsonl").write_text(json.dumps({"step": 10}) + "\n")   # pilot, incomplete
    result = _launch(tmp_path, CostLedger(tmp_path / "l.csv"), pilot_root=pil)
    runs = sweep.runs_for("ablation")
    done = [Run(pilot.TASK, pilot.DATASET, "ours", 0), Run(pilot.TASK, pilot.DATASET, "pixel", 0)]
    assert result.already_done == done
    ran = [Run(c["task"], c["dataset"], c["arm"], c["seed"]) for c in fake_run_arm]
    assert ran == [r for r in runs if r not in done] and result.ran == ran
    ens0 = next(c for c in fake_run_arm if (c["arm"], c["seed"]) == ("ensemble", 0))
    assert ens0["out_dir"] == tmp_path / "out" / "cheetah_run-medium" / "ensemble" / "s0"   # redone in the sweep dir


def test_launch_refuses_when_a_complete_run_has_another_stamp_and_touches_nothing(tmp_path, fake_run_arm, capsys):
    pil, out = tmp_path / "pilot", tmp_path / "out"
    _finish(pil / "ours" / "s0")                                                    # current: fine
    stale_pilot = pil / "ensemble" / "s1"
    _finish(stale_pilot, stamp="another")
    stale_sweep = sweep.run_dir(out, Run(pilot.TASK, pilot.DATASET, "pixel", 2))
    _finish(stale_sweep, stamp=None)
    files = lambda: sorted((p, p.read_bytes()) for p in tmp_path.rglob("*") if p.is_file())
    before = files()
    ledger = CostLedger(tmp_path / "l.csv")
    result = _launch(tmp_path, ledger, pilot_root=pil)
    assert result.exit_code == 2 and fake_run_arm == [] and result.ran == [] and result.skipped == []
    assert result.stale == [Run(pilot.TASK, pilot.DATASET, "ensemble", 1), Run(pilot.TASK, pilot.DATASET, "pixel", 2)]
    assert files() == before and not ledger.path.exists()
    text = capsys.readouterr().out
    assert "cheetah_run/medium/ensemble/s1" in text and str(stale_pilot) in text and str(stale_sweep) in text
    assert "cheetah_run/medium/ours/s0" not in text


def test_launch_does_not_call_a_run_stale_when_a_current_one_exists_elsewhere(tmp_path, fake_run_arm):
    pil = tmp_path / "pilot"
    run = Run(pilot.TASK, pilot.DATASET, "ours", 0)
    _finish(pil / "ours" / "s0", stamp="another")                       # stale pilot copy ...
    _finish(sweep.run_dir(tmp_path / "out", run))                       # ... but a current sweep-dir run
    result = _launch(tmp_path, CostLedger(tmp_path / "l.csv"), pilot_root=pil)
    assert result.exit_code == 0 and result.stale == [] and run in result.already_done


def test_launch_tiny_skips_the_episode_length_check(tmp_path, fake_run_arm):
    _launch(tmp_path, CostLedger(tmp_path / "l.csv"), tiny=True)
    assert all(c["expected_len"] is None for c in fake_run_arm)
    fake_run_arm.clear()
    _launch(tmp_path / "other", CostLedger(tmp_path / "l2.csv"), tiny=False)
    assert all(c["expected_len"] is not None for c in fake_run_arm)


def test_launch_checks_the_budget_with_the_measured_estimate_once_three_runs_are_recorded(tmp_path, fake_run_arm):
    cfg = replace(CFG, budget_usd=5.0, reserve_usd=0.0, gpu_usd_per_hour=1.0, max_gpu_hours_per_run=8.0)
    ledger = CostLedger(tmp_path / "l.csv")
    _record_runs(ledger, [1.0, 1.0])                  # $2 spent, only two runs measured: the 8 h cap applies
    assert _launch(tmp_path, ledger, cfg=cfg).exit_code == 1 and fake_run_arm == []
    ledger.path.unlink()
    _record_runs(ledger, [1.0, 1.0, 1.0])             # $3 spent, estimate 1.25 h: 3 + 1.25 <= 5 < 3 + 8
    result = _launch(tmp_path, ledger, cfg=cfg)
    assert result.exit_code == 0 and len(result.ran) == 21


# --------------------------------------------------------------------------- plan
def test_plan_marks_done_and_todo_and_totals_cost(tmp_path):
    cfg = replace(CFG, budget_usd=100.0, reserve_usd=20.0, gpu_usd_per_hour=2.0, max_gpu_hours_per_run=4.0)
    out, pil = tmp_path / "out", tmp_path / "pilot"
    _finish(pil / "ours" / "s0")
    _finish(sweep.run_dir(out, Run(pilot.TASK, pilot.DATASET, "pixel", 1)))
    ledger = CostLedger(tmp_path / "l.csv")
    ledger.record("earlier", "phase1", 5.0, 2.0)         # $10 spent
    before = (tmp_path / "l.csv").read_text()
    files = sorted(tmp_path.rglob("*"))
    text = sweep.plan(cfg, "ablation", out, ledger, pil)
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in text.splitlines()
            if l.startswith("| cheetah_run/medium/")]
    assert len(rows) == 21
    status = {r[0]: r[1] for r in rows}
    assert status["cheetah_run/medium/ours/s0"] == "done" and status["cheetah_run/medium/pixel/s1"] == "done"
    assert sum(s == "todo" for s in status.values()) == 19
    # each todo run is estimated at 4 h * $2 = $8; the cumulative column starts from the $10 already spent
    first_todo = next(r for r in rows if r[1] == "todo")
    assert first_todo[0] == "cheetah_run/medium/ensemble/s0" and first_todo[2] == "$8.00" and first_todo[3] == "$18.00"
    assert rows[-1][3].startswith("$162.00")             # 10 + 19 * 8
    assert "19 to do" in text and "$80.00" in text       # the limit is budget - reserve
    assert "OVER" in rows[-1][3] and "OVER" not in first_todo[3]    # 162 > 80, 18 <= 80
    assert (tmp_path / "l.csv").read_text() == before    # read only: the ledger is untouched
    assert sorted(tmp_path.rglob("*")) == files          # ... and so is the file tree


def test_plan_marks_complete_runs_of_another_stamp_stale_and_counts_them_in_the_cost(tmp_path):
    cfg = replace(CFG, budget_usd=100.0, reserve_usd=0.0, gpu_usd_per_hour=1.0, max_gpu_hours_per_run=2.0)
    out, pil = tmp_path / "out", tmp_path / "pilot"
    _finish(pil / "ours" / "s0")                                                       # current: done
    _finish(pil / "ensemble" / "s0", stamp="another")                                  # stale pilot run
    _finish(sweep.run_dir(out, Run(pilot.TASK, pilot.DATASET, "pixel", 0)), stamp=None)  # stale sweep run
    text = sweep.plan(cfg, "ablation", out, CostLedger(tmp_path / "l.csv"), pil)
    status = {l.split("|")[1].strip(): l.split("|")[2].strip() for l in text.splitlines()
              if l.startswith("| cheetah_run/medium/")}
    assert status["cheetah_run/medium/ours/s0"] == "done"
    assert status["cheetah_run/medium/ensemble/s0"] == "stale" and status["cheetah_run/medium/pixel/s0"] == "stale"
    assert sum(s == "todo" for s in status.values()) == 18
    assert "1 done" in text and "2 stale" in text and "18 to do" in text


def test_plan_within_budget_says_so(tmp_path):
    cfg = replace(CFG, budget_usd=500.0, reserve_usd=150.0, gpu_usd_per_hour=1.0, max_gpu_hours_per_run=1.0)
    text = sweep.plan(cfg, "pivot", tmp_path / "out", CostLedger(tmp_path / "l.csv"), None)
    assert "OVER" not in text and "$9.00" in text and "9 to do" in text


# --------------------------------------------------------------------------- CLI
def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "sweep.py"
    spec = importlib.util.spec_from_file_location("sweep_script", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_cli_parses_plan_launch_report_and_rejects_unknown_sweeps():
    script = _load_script()
    ap = script.build_parser()
    a = ap.parse_args(["plan", "--sweep", "main"])
    assert a.cmd == "plan" and a.sweep == "main" and a.out_root is None and a.ledger is None and a.pilot_root is None
    b = ap.parse_args(["launch", "--sweep", "pivot", "--data-root", "d", "--cache-root", "c", "--tiny",
                       "--allow-reserve", "--pilot-root", "p"])
    assert b.cmd == "launch" and b.tiny and b.allow_reserve and b.pilot_root == Path("p")
    assert ap.parse_args(["report", "--sweep", "ablation"]).cmd == "report"
    with pytest.raises(SystemExit):
        ap.parse_args(["plan", "--sweep", "nope"])
    with pytest.raises(SystemExit):
        ap.parse_args(["plan"])


def test_cli_plan_prints_the_table(tmp_path, capsys):
    script = _load_script()
    code = script.main(["plan", "--sweep", "pivot", "--tiny", "--out-root", str(tmp_path / "o"),
                        "--ledger", str(tmp_path / "l.csv")])
    assert code == 0 and "| todo |" in capsys.readouterr().out


def test_cli_launch_tiny_refuses_default_paths(tmp_path, fake_run_arm, capsys):
    script = _load_script()
    base = ["launch", "--sweep", "ablation", "--data-root", "d", "--cache-root", "c", "--tiny"]
    for extra in ([], ["--out-root", str(tmp_path / "o")], ["--ledger", str(tmp_path / "l.csv")]):
        with pytest.raises(SystemExit) as e:
            script.main(base + extra)
        assert e.value.code != 0
        assert "explicit --out-root and --ledger" in capsys.readouterr().err
    assert fake_run_arm == []


def test_cli_launch_returns_nonzero_when_the_budget_stops_it(tmp_path, fake_run_arm, monkeypatch):
    script = _load_script()
    monkeypatch.setattr(sweep.CostLedger, "check_can_launch",
                        lambda self, *a, **k: (_ for _ in ()).throw(sweep.BudgetExceeded("no money")))
    code = script.main(["launch", "--sweep", "ablation", "--data-root", "d", "--cache-root", "c", "--tiny",
                        "--out-root", str(tmp_path / "o"), "--ledger", str(tmp_path / "l.csv")])
    assert code == 1 and fake_run_arm == []


def test_cli_tiny_launch_does_not_reuse_the_real_pilot_runs(tmp_path, fake_run_arm, monkeypatch):
    script = _load_script()
    seen = {}
    monkeypatch.setattr(script.sweep, "launch", lambda *a, **k: seen.update(k) or sweep.LaunchResult())
    script.main(["launch", "--sweep", "ablation", "--data-root", "d", "--cache-root", "c", "--tiny",
                 "--out-root", str(tmp_path / "o"), "--ledger", str(tmp_path / "l.csv")])
    assert seen["pilot_root"] is None and seen["tiny"] is True


# --------------------------------------------------------------------------- end to end
@pytest.mark.slow
def test_tiny_launch_end_to_end(tmp_path, monkeypatch):
    """Two real tiny runs (ours, then ensemble, which reuses ours' cached Phases 0-1) through the launcher."""
    task, dataset = "fake_task", "medium"
    write_synthetic_dataset(tmp_path / "data" / "main" / task / dataset / "64px")
    cfg = replace(Config.tiny(), agent_steps=20, warmup_steps=15, refit_every=10, ckpt_every=10)
    monkeypatch.setattr(recalib, "N_SEGMENTS_TRAIN", 128)
    monkeypatch.setattr(recalib, "N_SEGMENTS_HELDOUT", 128)
    monkeypatch.setattr(recalib, "MATCH_BATCH", 64)
    monkeypatch.setattr(sweep, "SWEEPS", {"tiny": (((task, dataset),), ("ours", "ensemble"))})
    monkeypatch.setattr(sweep, "SEEDS", (0,))
    real = sweep.run_arm
    monkeypatch.setattr(sweep, "run_arm", lambda *a, **k: real(*a, env_factory=fake_env_factory, **k))
    ledger = CostLedger(tmp_path / "ledger.csv")

    t0 = time.perf_counter()
    result = sweep.launch(cfg, "tiny", tmp_path / "data", tmp_path / "cache", tmp_path / "out", ledger, tiny=True)
    assert result.exit_code == 0 and result.ran == [Run(task, dataset, "ours", 0), Run(task, dataset, "ensemble", 0)]
    for run in result.ran:
        assert pilot.is_complete(sweep.run_dir(tmp_path / "out", run), cfg.agent_steps)
    assert len(ledger.run_hours()) == 2 and ledger.total_usd() > 0

    # a second launch finds everything done, runs nothing, and the plan agrees
    again = sweep.launch(cfg, "tiny", tmp_path / "data", tmp_path / "cache", tmp_path / "out", ledger, tiny=True)
    assert again.ran == [] and again.already_done == result.ran and again.exit_code == 0
    assert "| todo |" not in sweep.plan(cfg, "tiny", tmp_path / "out", ledger, None)
    print(f"tiny sweep took {time.perf_counter() - t0:.1f}s")
