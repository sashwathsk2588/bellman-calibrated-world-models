"""scripts/check_coverage.py: empirical coverage of the calibrated Bellman bound for saved checkpoints, on
held-out dataset episodes (control) and the policy's own evaluation episodes, from cached artifacts."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from conftest import write_synthetic_dataset

from bcwm.agent import recalib
from bcwm.config import Config
from bcwm.pipeline.run import run_arm

TASK, DATASET, SEED = "fake_task", "medium", 1
EP_STEPS = 16  # > burn_in + H_max of Config.tiny(), so eval episodes hold a full window


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_coverage.py"
    spec = importlib.util.spec_from_file_location("check_coverage_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class LongFakeEnv:
    """Deterministic 64x64x3 uint8 frames, reward 0.5 per step, EP_STEPS steps."""
    action_dim = 2

    def __init__(self, task, seed, action_repeat=2):
        self.t = 0

    def _frame(self):
        return np.random.default_rng(100 + self.t).integers(0, 256, (64, 64, 3), dtype=np.uint8)

    def reset(self):
        self.t = 0
        return self._frame()

    def step(self, a):
        assert np.asarray(a).shape == (2,) and np.all(np.abs(a) <= 1.0)
        self.t += 1
        return self._frame(), 0.5, self.t == EP_STEPS


# --------------------------------------------------------------------------- pure helpers
def test_cluster_ci_brackets_the_pooled_rate():
    rng = np.random.default_rng(0)
    per_ep = rng.uniform(0.6, 1.0, size=(12, 3))  # [E, K]
    rate, lo, hi = _script().cluster_ci(per_ep, n_boot=500, seed=0)
    np.testing.assert_allclose(rate, per_ep.mean(axis=0))
    assert np.all(lo <= rate) and np.all(rate <= hi) and np.all(hi - lo > 0)


def test_cluster_ci_is_degenerate_for_one_episode():
    rate, lo, hi = _script().cluster_ci(np.array([[0.5, 1.0]]), n_boot=50, seed=0)
    np.testing.assert_allclose(rate, [0.5, 1.0])
    np.testing.assert_allclose(lo, rate)
    np.testing.assert_allclose(hi, rate)


def test_checkpoint_paths_selects_requested_steps_in_order(tmp_path):
    for s in (20, 10, 30):
        (tmp_path / f"ckpt_{s:07d}.pkl").write_bytes(b"")
    mod = _script()
    assert [p.name for p in mod.checkpoint_paths(tmp_path, None)] == [
        "ckpt_0000010.pkl", "ckpt_0000020.pkl", "ckpt_0000030.pkl"]
    assert [p.name for p in mod.checkpoint_paths(tmp_path, [30, 10])] == ["ckpt_0000010.pkl", "ckpt_0000030.pkl"]
    with pytest.raises(FileNotFoundError, match="ckpt_0000040"):
        mod.checkpoint_paths(tmp_path, [40])


# --------------------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A real tiny `ours` run: cached world model + support, checkpoints with a fitted head / calibrator."""
    tmp = tmp_path_factory.mktemp("cov")
    write_synthetic_dataset(tmp / "main" / TASK / DATASET / "64px")
    mp = pytest.MonkeyPatch()
    mp.setattr(recalib, "N_SEGMENTS_TRAIN", 128)
    mp.setattr(recalib, "N_SEGMENTS_HELDOUT", 128)
    mp.setattr(recalib, "MATCH_BATCH", 64)
    try:
        run_arm(Config.tiny(), "ours", TASK, DATASET, SEED, tmp, tmp / "cache", tmp / "out",
                env_factory=LongFakeEnv, expected_len=None)
    finally:
        mp.undo()
    return tmp


def _argv(root, *extra):
    return ["--task", TASK, "--dataset", DATASET, "--seed", str(SEED), "--data-root", str(root),
            "--cache-root", str(root / "cache"), "--run-dir", str(root / "out"), "--tiny",
            "--windows-per-episode", "8", "--n-boot", "50", *extra]


def _rows(csv: Path) -> list[dict]:
    lines = csv.read_text().strip().splitlines()
    return [dict(zip(lines[0].split(","), l.split(","))) for l in lines[1:]]


@pytest.mark.slow
def test_writes_a_coverage_row_per_checkpoint_set_and_horizon(run, capsys, tmp_path):
    mod = _script()
    csv = tmp_path / "cov.csv"
    code = mod.main(_argv(run, "--eval-episodes", "2", "--csv", str(csv)), env_factory=LongFakeEnv)
    out = capsys.readouterr().out
    assert code == 0, out
    assert csv.read_text().splitlines()[0].split(",") == list(mod.CSV_FIELDS)
    rows, cfg = _rows(csv), Config.tiny()
    steps = sorted({int(r["step"]) for r in rows})
    assert steps == [10, 20]
    for step in steps:
        for which in ("heldout", "policy"):
            sub = [r for r in rows if int(r["step"]) == step and r["set"] == which]
            assert [int(r["k"]) for r in sub] == list(range(1, cfg.H_max + 1))
            for r in sub:
                c, lo, hi = float(r["coverage"]), float(r["ci_lo"]), float(r["ci_hi"])
                assert 0.0 <= lo <= c <= hi <= 1.0
                assert float(r["target"]) == pytest.approx(1 - cfg.alpha)
                assert int(r["n_windows"]) == 8 * int(r["n_episodes"])
            if which == "policy":
                assert {int(r["n_episodes"]) for r in sub} == {2}
    assert "heldout" in out and "policy" in out


@pytest.mark.slow
def test_heldout_only_needs_no_environment(run, capsys, tmp_path):
    def no_env(*a, **k):
        raise AssertionError("--no-policy must not build an environment")
    csv = tmp_path / "cov.csv"
    assert _script().main(_argv(run, "--no-policy", "--steps", "20", "--csv", str(csv)), env_factory=no_env) == 0
    assert {(r["step"], r["set"]) for r in _rows(csv)} == {("20", "heldout")}


def test_refuses_to_build_missing_artifacts(tmp_path, capsys):
    write_synthetic_dataset(tmp_path / "main" / TASK / DATASET / "64px")
    (tmp_path / "out").mkdir()
    assert _script().main(_argv(tmp_path)) == 2
    assert "world_model" in capsys.readouterr().err
    assert not (tmp_path / "cache" / "world_model").exists()


@pytest.mark.slow
def test_missing_checkpoint_is_exit_code_2(run, capsys):
    assert _script().main(_argv(run, "--steps", "999")) == 2
    assert "ckpt_0000999" in capsys.readouterr().err
