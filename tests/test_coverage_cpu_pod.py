"""scripts/coverage_cpu_pod.py: the CPU-Pod wrapper around check_coverage.py. Its preflight names every missing
input before an episode is loaded, and what it runs is the held-out control (`--no-policy`) unless
`--with-policy` asks for the renderer-bound policy sets (see the script's docstring for why that is the
default rather than the only option).

No artifact here is ever loaded: the fixture's `ckpt_*.pkl` and world-model files are empty, because every test
stops at the preflight or replaces `check_coverage.main`. That keeps the file CPU-only and fast."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

from bcwm.config import Config, apply_overrides, parse_overrides
from bcwm.pipeline.run import cache_keys

TASK, DATASET, SEED, ARM = "fake_task", "medium", 1, "ours"
STEP = 10


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "coverage_cpu_pod.py"
    spec = importlib.util.spec_from_file_location("coverage_cpu_pod_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _wm_path(root: Path, cfg: Config) -> Path:
    return root / "cache" / "world_model" / f"{cache_keys(cfg, ARM, TASK, DATASET, SEED)['world_model']}.pkl"


@pytest.fixture
def pod(tmp_path):
    """A fake Pod layout that passes the preflight: a run dir with identity rows and one checkpoint, the
    dataset directory, and an (empty) world-model artifact at the key `check_coverage` would load."""
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "metrics.jsonl").write_text(json.dumps(
        {"task": TASK, "dataset": DATASET, "seed": SEED, "arm": ARM, "step": STEP, "config_stamp": "s"}) + "\n")
    (tmp_path / "run" / f"ckpt_{STEP:07d}.pkl").write_bytes(b"")
    (tmp_path / "data" / "main" / TASK / DATASET / "64px").mkdir(parents=True)
    wm = _wm_path(tmp_path, Config.tiny())
    wm.parent.mkdir(parents=True)
    wm.write_bytes(b"")
    return tmp_path


def _argv(root, *extra):
    return ["--run-dir", str(root / "run"), "--data-root", str(root / "data"),
            "--cache-root", str(root / "cache"), "--out-dir", str(root / "out"), "--tiny", *extra]


# --------------------------------------------------------------------------- the CPU / GPU choice
def test_dry_run_defaults_to_the_heldout_control_and_writes_nothing(pod, capsys):
    """The default: `--no-policy`, so no environment is constructed and no renderer is needed."""
    assert _script().main(_argv(pod, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "--no-policy" in out and "held-out control only" in out
    assert f"{TASK}/{DATASET} seed {SEED}, {ARM} (from the run's rows)" in out
    assert str(pod / "out" / f"{ARM}-s{SEED}.csv") in out
    assert "--eval-episodes" not in out            # not sized for a population it is not measuring
    assert not (pod / "out").exists()              # --dry-run reaches no filesystem write


def test_with_policy_drops_no_policy_and_warns_about_the_renderer(pod, capsys):
    """Lead's ruling: default off, but reachable. `policy` coverage well below `heldout` is the exchangeability
    failure the bound is exposed to, so the launcher must not hide it -- it only refuses to reach for it
    unasked. The renderer stays the operator's call: this never sets MUJOCO_GL."""
    assert _script().main(_argv(pod, "--dry-run", "--with-policy", "--eval-episodes", "30",
                                "--pool-from", "50")) == 0
    cap = capsys.readouterr()
    assert "--no-policy" not in cap.out
    assert "--eval-episodes 30" in cap.out and "--pool-from 50" in cap.out
    assert "MUJOCO_GL=osmesa" in cap.err and "MUJOCO_GL=egl" in cap.err
    assert "does not set it" in cap.err and "JAX_PLATFORMS" in cap.err


def test_policy_sizing_flags_need_with_policy(pod):
    """--eval-episodes / --pool-from size a population the default run does not measure, so asking for one
    without --with-policy is a mistake worth refusing rather than silently dropping."""
    for flag in ("--eval-episodes", "--pool-from"):
        with pytest.raises(SystemExit):
            _script().main(_argv(pod, "--dry-run", flag, "30"))


def test_the_inner_command_is_check_coverage_with_the_composed_argv(pod, monkeypatch, capsys):
    mod = _script()
    seen = {}

    def fake_main(argv):
        seen["argv"] = argv
        print("inner stdout")
        print("inner stderr", file=sys.stderr)
        return 0
    monkeypatch.setattr(mod.cc, "main", fake_main)
    assert mod.main(_argv(pod)) == 0
    argv = seen["argv"]
    assert "--no-policy" in argv
    for flag, value in (("--run-dir", str(pod / "run")), ("--data-root", str(pod / "data")),
                        ("--cache-root", str(pod / "cache")),
                        ("--csv", str(pod / "out" / f"{ARM}-s{SEED}.csv")),
                        ("--windows-per-episode", "64"), ("--n-boot", "2000")):
        assert argv[argv.index(flag) + 1] == value, flag
    log = (pod / "out" / f"{ARM}-s{SEED}.txt").read_text()
    assert "inner stdout" in log and "inner stderr" in log     # tee'd, as `2>&1 | tee` in the runbook
    assert "inner stdout" in capsys.readouterr().out           # and still on the terminal


def test_steps_name_and_overrides_reach_the_inner_command(pod, monkeypatch):
    mod = _script()
    cfg = apply_overrides(Config.tiny(), parse_overrides(["eval_episodes=3"]))
    wm = _wm_path(pod, cfg)                       # an override can move the world-model key
    wm.parent.mkdir(parents=True, exist_ok=True)
    wm.write_bytes(b"")
    seen = {}

    def fake_main(argv):
        seen["argv"] = argv
        return 0
    monkeypatch.setattr(mod.cc, "main", fake_main)
    assert mod.main(_argv(pod, "--steps", str(STEP), "--name", "g2", "--n-boot", "7",
                          "--windows-per-episode", "8", "--override", "eval_episodes=3")) == 0
    argv = seen["argv"]
    assert argv[argv.index("--steps") + 1] == str(STEP)
    assert argv[argv.index("--override") + 1] == "eval_episodes=3"
    assert argv[argv.index("--n-boot") + 1] == "7" and argv[argv.index("--windows-per-episode") + 1] == "8"
    assert argv[argv.index("--csv") + 1] == str(pod / "out" / "g2.csv")
    assert (pod / "out" / "g2.txt").is_file()


def test_import_defaults_jax_to_cpu(monkeypatch):
    """Nothing in the held-out path wants an accelerator, so the module sets the default before jax is imported.
    MUJOCO_GL is deliberately not set: `--no-policy` never touches the simulator."""
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    _script()
    assert os.environ["JAX_PLATFORMS"] == "cpu"


# --------------------------------------------------------------------------- preflight
def test_a_missing_world_model_is_reported_with_its_key_and_nothing_is_built(pod, capsys):
    """The expensive mistake this preflight exists to prevent: paying for Pod time, then finding the cache
    empty. It names the exact path, and builds nothing (`check_coverage` would refuse too, later)."""
    wm = _wm_path(pod, Config.tiny())
    wm.unlink()
    assert _script().main(_argv(pod)) == 2
    err = capsys.readouterr().err
    assert "world model not cached" in err and str(wm) in err
    assert not wm.is_file() and not (pod / "out").exists()


def test_a_missing_run_dir_says_the_checkpoints_are_on_the_volume(tmp_path, capsys):
    assert _script().main(_argv(tmp_path)) == 2
    err = capsys.readouterr().err
    assert "does not exist" in err and "on the volume" in err


def test_missing_rows_and_missing_checkpoints_are_both_exit_2(tmp_path, capsys):
    (tmp_path / "run").mkdir()
    (tmp_path / "data" / "main" / TASK / DATASET / "64px").mkdir(parents=True)
    assert _script().main(_argv(tmp_path)) == 2
    err = capsys.readouterr().err
    assert "no metrics.jsonl" in err and "not given and not recorded" in err   # identity is unknowable
    (tmp_path / "run" / "metrics.jsonl").write_text(json.dumps(
        {"task": TASK, "dataset": DATASET, "seed": SEED, "arm": ARM}) + "\n")
    assert _script().main(_argv(tmp_path)) == 2
    err = capsys.readouterr().err
    assert "no ckpt_*.pkl" in err and "a full Phase 3 run" in err


def test_a_requested_step_that_is_not_there_is_named(pod, capsys):
    assert _script().main(_argv(pod, "--steps", "999")) == 2
    assert "ckpt_0000999" in capsys.readouterr().err


def test_a_missing_dataset_directory_is_reported(pod, capsys):
    (pod / "data" / "main" / TASK / DATASET / "64px").rmdir()
    assert _script().main(_argv(pod)) == 2
    assert "no V-D4RL directory" in capsys.readouterr().err


def test_rows_that_mix_identities_are_refused(pod, capsys):
    (pod / "run" / "metrics.jsonl").write_text(
        json.dumps({"task": TASK, "dataset": DATASET, "seed": 0, "arm": ARM}) + "\n"
        + json.dumps({"task": TASK, "dataset": DATASET, "seed": 1, "arm": ARM}) + "\n")
    assert _script().main(_argv(pod)) == 2
    assert "mixes seed" in capsys.readouterr().err
