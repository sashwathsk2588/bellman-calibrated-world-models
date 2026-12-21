"""scripts/check_coverage.py: empirical coverage of the calibrated Bellman bound for saved checkpoints, on
held-out dataset episodes (control) and the policy's own evaluation episodes, from cached artifacts."""
import importlib.util
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest

from conftest import write_synthetic_dataset

from bcwm.agent import recalib
from bcwm.config import Config
from bcwm.pipeline.artifacts import ArtifactCache
from bcwm.pipeline.run import METRICS_FILE, cache_keys, run_arm, run_stamp

TASK, DATASET, SEED = "fake_task", "medium", 1
EP_STEPS = 16  # > burn_in + H_max of Config.tiny(), so eval episodes hold a full window


# alternate episodes flipped: with two policy episodes, one lands in each half of the split
FAKE_FLIPS = (lambda eps: np.arange(len(eps)) % 2 == 0, lambda ep: "reward")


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


# --------------------------------------------------------------------------- fake run directory
def fake_run(root: Path, mean_len_steps=(10, 20), ensemble=True, headless_steps=()) -> list[str]:
    """A run directory with checkpoints at steps 10 and 20 and `mean_len` rows only for `mean_len_steps`, stamped
    with Config.tiny()'s stamp, plus placeholder world-model / support / (ensemble) pickles at the `ours` cache keys.
    Returns the `--dry-run` argv. A step in `headless_steps` gets `head` and `calib` None (before the first refit)."""
    cfg = Config.tiny()
    write_synthetic_dataset(root / "main" / TASK / DATASET / "64px")
    cache = ArtifactCache(root / "cache")
    keys = cache_keys(cfg, "ours", TASK, DATASET, SEED)
    for group in ("world_model", "support") + (("ensemble",) if ensemble else ()):
        path = cache.path(group, keys[group])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps({"placeholder": group}))
    out = root / "out"
    out.mkdir()
    stamp = run_stamp(cfg)
    with open(out / METRICS_FILE, "w") as f:
        for step in mean_len_steps:
            f.write(json.dumps({"task": TASK, "dataset": DATASET, "seed": SEED, "arm": "ours", "step": step,
                                "config_stamp": stamp, "mean_len": 1.5}) + "\n")
    for step in (10, 20):
        part = None if step in headless_steps else "placeholder"
        (out / f"ckpt_{step:07d}.pkl").write_bytes(pickle.dumps(
            {"step": step, "agent": "placeholder", "head": part, "calib": part, "threshold": 0.0}))
    return ["--task", TASK, "--dataset", DATASET, "--seed", str(SEED), "--data-root", str(root),
            "--cache-root", str(root / "cache"), "--run-dir", str(out), "--tiny", "--dry-run"]


# --------------------------------------------------------------------------- dry run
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


def test_dry_run_corrupt_checkpoint_is_exit_2(tmp_path, capsys):
    mod = _script()
    argv = fake_run(tmp_path / "r")
    (tmp_path / "r" / "out" / "ckpt_0000020.pkl").write_bytes(b"\x80")
    assert mod.main(argv) == 2
    assert "ckpt_0000020.pkl" in capsys.readouterr().err


def test_checkpoint_usability_splits_on_head_and_calib(tmp_path):
    mod = _script()
    fake_run(tmp_path / "r", headless_steps=(10,))
    usable, unusable = mod.checkpoint_usability(mod.checkpoint_paths(tmp_path / "r" / "out", None))
    assert [p.name for p in usable] == ["ckpt_0000020.pkl"]
    assert [p.name for p in unusable] == ["ckpt_0000010.pkl"]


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
    mod.MIN_EPISODES_CI = 1  # tiny sets: exercise the CI path (the n<10 path has its own test)
    csv = tmp_path / "cov.csv"
    code = mod.main(_argv(run, "--eval-episodes", "2", "--pool-from", "10", "--csv", str(csv)),
                    env_factory=LongFakeEnv, flip_fns=FAKE_FLIPS)
    out = capsys.readouterr().out
    assert code == 0, out
    assert csv.read_text().splitlines()[0].split(",") == list(mod.CSV_FIELDS)
    rows, cfg = _rows(csv), Config.tiny()
    per_ckpt = [r for r in rows if not r["set"].endswith("_pooled")]
    steps = sorted({int(r["step"]) for r in per_ckpt})
    assert steps == [10, 20]
    pooled = [r for r in rows if r["set"].endswith("_pooled")]
    assert {r["set"] for r in pooled} == {f"{s}_pooled" for s in mod.POLICY_SETS}
    assert {int(r["n_episodes"]) for r in pooled if r["set"] == "policy_pooled"} == {4}  # 2 checkpoints x 2 eps
    rows = per_ckpt
    for step in steps:
        for which in mod.SETS:
            sub = [r for r in rows if int(r["step"]) == step and r["set"] == which]
            assert [int(r["k"]) for r in sub] == list(range(1, cfg.H_max + 1))
            for r in sub:
                c, lo, hi = float(r["coverage"]), float(r["ci_lo"]), float(r["ci_hi"])
                assert 0.0 <= lo <= c <= hi <= 1.0
                assert float(r["target"]) == pytest.approx(1 - cfg.alpha)
                assert int(r["n_windows"]) == 8 * int(r["n_episodes"])
            if which == "policy":
                assert {int(r["n_episodes"]) for r in sub} == {2}
            elif which != "heldout":
                assert {int(r["n_episodes"]) for r in sub} == {1}
            assert all(r["under"] == str(int(float(r["ci_hi"]) < float(r["target"]))) for r in sub)
    assert "heldout" in out and "policy_flipped" in out and "1 flipped [reward]" in out
    lines = out.splitlines()
    summary = next(i for i, l in enumerate(lines) if l.startswith("SUMMARY"))
    assert {l.split()[0] for l in lines[summary + 1:]} == set(mod.SETS)


@pytest.mark.slow
def test_small_sets_get_no_ci_and_no_under_target_call(run, capsys, tmp_path):
    """Below MIN_EPISODES_CI episodes only the point rate is reported: empty CI and `under` in the CSV, and the
    SUMMARY lists the checkpoint as not tested rather than as under target."""
    mod = _script()
    assert mod.MIN_EPISODES_CI == 10
    csv = tmp_path / "cov.csv"
    assert mod.main(_argv(run, "--eval-episodes", "2", "--steps", "20", "--csv", str(csv)),
                    env_factory=LongFakeEnv, flip_fns=FAKE_FLIPS) == 0
    out = capsys.readouterr().out
    for r in _rows(csv):
        assert int(r["n_episodes"]) < 10 and r["ci_lo"] == r["ci_hi"] == r["under"] == ""
        assert 0.0 <= float(r["coverage"]) <= 1.0
    assert "CI n/a (n<10)" in out
    summary = out[out.index("SUMMARY"):]
    flipped_line = next(l for l in summary.splitlines() if l.strip().startswith("policy_flipped "))
    assert "none; not tested: step      20" in flipped_line


@pytest.mark.slow
def test_flip_split_partitions_the_policy_episodes(run, tmp_path):
    """flipped and unflipped subset the policy episodes' own rates: their episode-weighted mean is the policy rate."""
    csv = tmp_path / "cov.csv"
    assert _script().main(_argv(run, "--eval-episodes", "2", "--steps", "20", "--csv", str(csv)),
                          env_factory=LongFakeEnv, flip_fns=FAKE_FLIPS) == 0
    by = {(r["set"], int(r["k"])): r for r in _rows(csv)}
    for k in range(1, Config.tiny().H_max + 1):
        f, u, p = (by[(s, k)] for s in ("policy_flipped", "policy_unflipped", "policy"))
        nf, nu = int(f["n_episodes"]), int(u["n_episodes"])
        assert nf + nu == int(p["n_episodes"])
        assert (nf * float(f["coverage"]) + nu * float(u["coverage"])) / (nf + nu) == pytest.approx(
            float(p["coverage"]), abs=1e-5)


@pytest.mark.slow
def test_config_stamp_mismatch_is_exit_code_2(run, capsys):
    """An --override the run did not use changes run_stamp, so the script refuses rather than score the wrong bound."""
    assert _script().main(_argv(run, "--no-policy", "--override", "eval_episodes=3")) == 2
    assert "config_stamp" in capsys.readouterr().err


def test_run_dir_stamps_skips_torn_and_unstamped_rows(tmp_path):
    mod = _script()
    assert mod.run_dir_stamps(tmp_path) == set()
    (tmp_path / "metrics.jsonl").write_text('{"config_stamp": "a"}\n{"step": 2}\n{"config_st')  # torn last line
    assert mod.run_dir_stamps(tmp_path) == {"a"}
    (tmp_path / "metrics.jsonl").write_text('{"config_stamp": "a"}\n{"config_stamp": "b"}\n')
    assert mod.run_dir_stamps(tmp_path) == {"a", "b"}


def test_mixed_stamps_are_exit_code_2(tmp_path, capsys):
    write_synthetic_dataset(tmp_path / "main" / TASK / DATASET / "64px")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "metrics.jsonl").write_text('{"config_stamp": "a"}\n{"config_stamp": "b"}\n')
    assert _script().main(_argv(tmp_path)) == 2
    assert "mixes config_stamps" in capsys.readouterr().err


@pytest.mark.slow
def test_heldout_only_needs_no_environment(run, capsys, tmp_path):
    def no_env(*a, **k):
        raise AssertionError("--no-policy must not build an environment")
    csv = tmp_path / "cov.csv"
    assert _script().main(_argv(run, "--no-policy", "--steps", "20", "--csv", str(csv)), env_factory=no_env,
                          flip_fns=(None, None)) == 0
    assert {(r["step"], r["set"]) for r in _rows(csv)} == {("20", "heldout")}


@pytest.mark.slow
def test_run_dir_alone_is_enough_identity_comes_from_the_rows(run, capsys, tmp_path):
    """As on the Runpod volume: only --run-dir (plus roots); task / dataset / seed / arm are read from metrics.jsonl
    and give the same rows as the explicit flags."""
    bare = ["--data-root", str(run), "--cache-root", str(run / "cache"), "--run-dir", str(run / "out"), "--tiny",
            "--windows-per-episode", "8", "--n-boot", "50", "--no-policy", "--steps", "20"]
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    assert _script().main(bare + ["--csv", str(a)], flip_fns=(None, None)) == 0, capsys.readouterr().err
    assert _script().main(_argv(run, "--no-policy", "--steps", "20", "--csv", str(b)), flip_fns=(None, None)) == 0
    assert a.read_text() == b.read_text()
    assert {(r["task"], r["dataset"], r["seed"], r["arm"]) for r in _rows(a)} == {(TASK, DATASET, str(SEED), "ours")}


@pytest.mark.slow
def test_identity_contradicting_the_rows_is_exit_code_2(run, capsys):
    argv = _argv(run, "--no-policy")
    argv[argv.index("--seed") + 1] = str(SEED + 1)
    assert _script().main(argv) == 2
    assert "--seed 2 contradicts" in capsys.readouterr().err


def test_identity_missing_everywhere_or_mixed_is_exit_code_2(tmp_path, capsys):
    mod = _script()
    (tmp_path / "out").mkdir()
    bare = ["--data-root", str(tmp_path), "--cache-root", str(tmp_path / "cache"), "--run-dir", str(tmp_path / "out")]
    assert mod.main(bare) == 2
    assert "--task not given" in capsys.readouterr().err
    (tmp_path / "out" / "metrics.jsonl").write_text(
        '{"task": "t", "dataset": "d", "seed": 0, "arm": "ours"}\n{"task": "t", "dataset": "d", "seed": 1, "arm": "ours"}\n')
    assert mod.main(bare) == 2
    assert "mixes seed" in capsys.readouterr().err
    assert mod.main(bare[:-1] + [str(tmp_path / "nope")]) == 2
    assert "does not exist" in capsys.readouterr().err


@pytest.mark.slow
def test_without_the_flips_module_the_split_is_skipped_not_fatal(run, capsys, tmp_path, monkeypatch):
    mod = _script()
    monkeypatch.setattr(mod, "_default_flip_fns", lambda: (None, None))
    mod.MIN_EPISODES_CI = 1
    csv = tmp_path / "cov.csv"
    assert mod.main(_argv(run, "--eval-episodes", "2", "--pool-from", "10", "--csv", str(csv)),
                    env_factory=LongFakeEnv) == 0
    cap = capsys.readouterr()
    assert "flipped / unflipped split skipped" in cap.err
    assert {r["set"] for r in _rows(csv)} == {"heldout", "policy", "policy_pooled"}
    summary = cap.out.splitlines()[[l.startswith("SUMMARY") for l in cap.out.splitlines()].index(True) + 1:]
    assert {l.split()[0] for l in summary} == {"heldout", "policy"}


def test_refuses_to_build_missing_artifacts(tmp_path, capsys):
    write_synthetic_dataset(tmp_path / "main" / TASK / DATASET / "64px")
    (tmp_path / "out").mkdir()
    assert _script().main(_argv(tmp_path)) == 2
    assert "world_model" in capsys.readouterr().err
    assert not (tmp_path / "cache" / "world_model").exists()


@pytest.mark.slow
def test_missing_checkpoint_is_exit_code_2(run, capsys):
    assert _script().main(_argv(run, "--steps", "999"), flip_fns=FAKE_FLIPS) == 2
    assert "ckpt_0000999" in capsys.readouterr().err


# --------------------------------------------------------------------------- real simulator
@pytest.mark.sim
@pytest.mark.slow
def test_end_to_end_on_the_real_simulator(tmp_path, capsys):
    """Config.tiny() artifacts built by run_arm against real cheetah_run, then the script with the real env and
    the real flip detector (bcwm.eval.flips): every set and horizon reported, exit 0."""
    task = "cheetah_run"
    write_synthetic_dataset(tmp_path / "main" / task / DATASET / "64px", action_dim=6)
    mp = pytest.MonkeyPatch()
    mp.setattr(recalib, "N_SEGMENTS_TRAIN", 128)
    mp.setattr(recalib, "N_SEGMENTS_HELDOUT", 128)
    mp.setattr(recalib, "MATCH_BATCH", 64)
    try:
        run_arm(Config.tiny(), "ours", task, DATASET, SEED, tmp_path, tmp_path / "cache", tmp_path / "out",
                expected_len=None)
    finally:
        mp.undo()
    csv = tmp_path / "cov.csv"
    argv = _argv(tmp_path, "--steps", "20", "--csv", str(csv))
    argv[argv.index(TASK)] = task
    assert _script().main(argv) == 0, capsys.readouterr().out
    rows = _rows(csv)
    sets = {r["set"] for r in rows}
    assert {"heldout", "policy"} <= sets and sets <= set(_script().SETS)
    assert {int(r["n_episodes"]) for r in rows if r["set"] == "policy"} == {1}  # tiny eval_episodes
    out = capsys.readouterr().out
    if importlib.util.find_spec("bcwm.eval.flips") is not None:
        assert "[torso]" in out  # the real env records torso_zz, so the canonical detector is used
    else:  # flips work not merged here: the split is skipped, policy still reported
        assert "no flip split" in out and not sets & {"policy_flipped", "policy_unflipped"}
