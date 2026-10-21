import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import write_synthetic_dataset
from test_eval import fake_env_factory

import bcwm.agent.recalib as recalib
from bcwm.config import Config

TASK, DATASET = "fake_task", "medium"


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "bench_timing.py"
    spec = importlib.util.spec_from_file_location("bench_timing_script", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bt = _load_script()


# --------------------------------------------------------------------------- step planning
def test_scaled_steps_is_ceil_of_the_fraction_with_a_floor_above_the_warmup():
    assert bt.scaled_steps(100_000, 0.01) == 1000
    assert bt.scaled_steps(250_000, 0.01) == 2500
    assert bt.scaled_steps(100_001, 0.01) == 1001  # ceil, never round down
    assert bt.scaled_steps(20, 0.01) == bt.WARM_STEPS + 4  # tiny configs still get a measurable slice
    assert bt.scaled_steps(100_000, 1.0) == 100_000


def test_scaled_steps_rejects_a_bad_fraction():
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="frac"):
            bt.scaled_steps(1000, bad)


# --------------------------------------------------------------------------- extrapolation
def test_slope_and_fixed_recovers_per_step_cost_and_cancels_the_fixed_part():
    # t = 40 s of compile / setup + 0.25 s per step
    slope = bt.slope_and_fixed(40 + 2 * 0.25, 2, 40 + 1000 * 0.25, 1000)
    assert slope.per_step == pytest.approx(0.25) and slope.fixed == pytest.approx(40.0)
    assert slope.clamped is False


def test_slope_and_fixed_clamps_a_noisy_negative_slope_to_zero_and_says_so():
    slope = bt.slope_and_fixed(5.0, 2, 4.0, 100)  # the longer run was faster: pure noise
    assert slope.per_step == 0.0 and slope.fixed == pytest.approx(5.0) and slope.clamped is True
    assert bt.slope_and_fixed(5.0, 2, 5.0, 100).clamped is True  # a zero slope is not a measurement either


def test_slope_and_fixed_needs_the_longer_run_to_have_more_steps():
    with pytest.raises(ValueError, match="steps"):
        bt.slope_and_fixed(1.0, 10, 2.0, 10)


def test_project_hours_scales_the_per_step_cost_and_adds_the_fixed_cost_once():
    assert bt.project_hours(0.036, 100_000) == pytest.approx(1.0)  # 3600 s
    assert bt.project_hours(0.036, 100_000, fixed_s=1800) == pytest.approx(1.5)
    assert bt.project_hours(0.0, 100_000) == 0.0


# --------------------------------------------------------------------------- phase-3 event counts
def _brute_force_events(cfg):
    """Replays the loop conditions of train_agent (bcwm/agent/td3bc.py) without any training."""
    n_real = n_img = n_refits = n_ckpts = 0
    for i in range(cfg.agent_steps):
        imagine = i >= cfg.warmup_steps
        if imagine and (i - cfg.warmup_steps) % cfg.refit_every == 0:
            n_refits += 1
        n_img += imagine
        n_real += not imagine
        done = i + 1
        if done % cfg.ckpt_every == 0 or done == cfg.agent_steps:
            n_ckpts += 1
    return bt.AgentEvents(n_real, n_img, n_refits, n_ckpts)


def test_default_config_phase3_event_counts_follow_from_the_config():
    cfg = Config.default()
    assert cfg.warmup_steps < cfg.agent_steps  # otherwise the Phase-3 projection has no imagined steps at all
    n_img = cfg.agent_steps - cfg.warmup_steps
    assert bt.agent_events(cfg) == bt.AgentEvents(
        n_real=cfg.warmup_steps, n_img=n_img,
        n_refits=math.ceil(n_img / cfg.refit_every), n_ckpts=math.ceil(cfg.agent_steps / cfg.ckpt_every))


@pytest.mark.parametrize("changes", [
    {},
    {"agent_steps": 2500, "warmup_steps": 100, "refit_every": 500, "ckpt_every": 250},
    {"agent_steps": 7, "warmup_steps": 0, "refit_every": 3, "ckpt_every": 10},      # last checkpoint is partial
    {"agent_steps": 7, "warmup_steps": 7, "refit_every": 3, "ckpt_every": 2},       # never imagines
    {"agent_steps": 5, "warmup_steps": 9, "refit_every": 1, "ckpt_every": 5},       # warm-up longer than the run
    {"agent_steps": 100, "warmup_steps": 10, "refit_every": 10**9, "ckpt_every": 10**9},
])
def test_agent_events_matches_a_replay_of_the_training_loop(changes):
    cfg = replace(Config.default(), **changes)
    assert bt.agent_events(cfg) == _brute_force_events(cfg)


def test_agent_hours_adds_each_event_class_at_its_own_cost():
    cfg = replace(Config.default(), agent_steps=1000, warmup_steps=100, refit_every=450, ckpt_every=500)
    # 100 real steps, 900 imagined steps, refits at i = 100 and 550, checkpoints at 500 and 1000
    hours = bt.agent_hours(cfg, t_real=0.01, t_img=0.02, t_refit=30.0, t_ckpt=60.0)
    assert hours == pytest.approx((100 * 0.01 + 900 * 0.02 + 2 * 30.0 + 2 * 60.0) / 3600)


# --------------------------------------------------------------------------- verdict and report
def test_verdict_passes_at_or_under_the_cap_and_fails_above():
    assert bt.verdict(7.99, 8.0)[0] is True
    assert bt.verdict(8.0, 8.0)[0] is True
    ok, line = bt.verdict(8.01, 8.0)
    assert ok is False and line.startswith("FAIL")
    ok, line = bt.verdict(3.5, 8.0)
    assert line.startswith("PASS") and "3.50" in line and "8.00" in line


def _arms(ours_h=4.75, ens_h=5.25):
    return {"ours": [bt.PhaseRow("phase0_teacher", 12.0, 1.25), bt.PhaseRow("phase3_agent", 30.0, ours_h - 1.25)],
            "ensemble": [bt.PhaseRow("phase0_teacher", 12.0, 1.25), bt.PhaseRow("phase2_ensemble", 1.0, 0.5),
                         bt.PhaseRow("phase3_agent", 31.0, ens_h - 1.75)]}


def test_report_prints_each_arm_with_its_own_total_and_ends_with_the_verdict():
    text = bt.format_report(_arms(), 8.0, notes=["a note"])
    assert "arm: ours" in text and "arm: ensemble" in text and "phase2_ensemble" in text
    assert "4.75" in text and "5.25" in text and "a note" in text
    last = text.rstrip().splitlines()[-1]
    assert last.startswith("PASS") and "5.25" in last and "worst arm: ensemble" in last


def test_judge_fails_when_either_arm_exceeds_the_cap():
    assert bt.judge({"ours": 4.0, "ensemble": 7.9}, 8.0)[0] == 0
    code, line = bt.judge({"ours": 4.0, "ensemble": 8.1}, 8.0)  # only the ensemble arm is over
    assert code == 1 and line.startswith("FAIL") and "ensemble" in line
    code, line = bt.judge({"ours": 8.1, "ensemble": 4.0}, 8.0)
    assert code == 1 and "ours" in line
    assert bt.format_report(_arms(ens_h=9.0), 8.0).rstrip().splitlines()[-1].startswith("FAIL")


def test_a_clamped_slope_makes_the_result_invalid_instead_of_passing():
    code, line = bt.judge({"ours": 0.1, "ensemble": 0.1}, 8.0, invalid=["phase3 ours imagined step"])
    assert code == 2 and line.startswith("INVALID") and "phase3 ours imagined step" in line
    text = bt.format_report(_arms(), 8.0, invalid=["phase1 world model"])
    assert text.rstrip().splitlines()[-1].startswith("INVALID")


def test_total_hours_sums_projected_hours():
    rows = [bt.PhaseRow("a", 1.0, 0.5), bt.PhaseRow("b", 2.0, 1.25)]
    assert bt.total_hours(rows) == pytest.approx(1.75)


# --------------------------------------------------------------------------- smoke: the real main path
@pytest.mark.slow
def test_main_path_runs_end_to_end_on_the_tiny_config(tmp_path, monkeypatch, capsys):
    write_synthetic_dataset(tmp_path / "main" / TASK / DATASET / "64px")
    monkeypatch.setattr(recalib, "N_SEGMENTS_TRAIN", 128)
    monkeypatch.setattr(recalib, "N_SEGMENTS_HELDOUT", 128)
    monkeypatch.setattr(recalib, "MATCH_BATCH", 64)
    monkeypatch.setattr(bt, "make_env", fake_env_factory)
    ledger = tmp_path / "ledger.csv"

    code = bt.main(["--task", TASK, "--dataset", DATASET, "--data-root", str(tmp_path), "--frac", "0.5",
                    "--tiny", "--ledger", str(ledger)])

    out = capsys.readouterr().out
    # Tiny CPU steps take well under a millisecond, so noise may legitimately clamp a slope (INVALID, 2);
    # otherwise the tiny projection is a negligible number of hours (PASS, 0). Never FAIL.
    assert code in (0, 2), out
    assert out.rstrip().splitlines()[-1].startswith("PASS" if code == 0 else "INVALID")
    assert "arm: ours" in out and "arm: ensemble" in out
    for phase in ("phase0_teacher", "phase1_world_model", "phase2_support", "phase2_ensemble", "phase3_agent"):
        assert phase in out
    assert out.count("phase3_agent") == 2  # one per arm
    assert "phase3 ensemble:" in out and "phase3 ours:" in out
    rows = ledger.read_text().splitlines()
    assert len(rows) == 2 and rows[1].split(",")[2] == "bench_timing"  # header + one spend row


def _fake_result(tmp_path, monkeypatch, arms, invalid=()):
    monkeypatch.setattr(bt, "run_benchmark", lambda *a, **k: bt.BenchResult(arms, 1.0, (), tuple(invalid)))
    return ["--task", TASK, "--dataset", DATASET, "--data-root", str(tmp_path)]


def test_main_exits_1_when_either_arm_projects_over_the_cap(monkeypatch, capsys, tmp_path):
    argv = _fake_result(tmp_path, monkeypatch, _arms(ours_h=4.0, ens_h=9.0))
    assert bt.main(argv) == 1
    assert capsys.readouterr().out.rstrip().splitlines()[-1].startswith("FAIL")


def test_main_exits_0_when_both_arms_fit(monkeypatch, capsys, tmp_path):
    assert bt.main(_fake_result(tmp_path, monkeypatch, _arms(4.0, 7.0))) == 0
    assert capsys.readouterr().out.rstrip().splitlines()[-1].startswith("PASS")


def test_main_exits_2_and_prints_invalid_when_a_slope_was_clamped(monkeypatch, capsys, tmp_path):
    argv = _fake_result(tmp_path, monkeypatch, _arms(1.0, 1.0), invalid=["phase1 world model"])
    assert bt.main(argv) == 2  # a low projection built on a clamped slope must not read as PASS
    assert capsys.readouterr().out.rstrip().splitlines()[-1].startswith("INVALID")
