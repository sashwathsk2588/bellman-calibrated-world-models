"""scripts/diag_flips.py end to end on a real tiny run: rows rebuilt from saved checkpoints reproduce the run's
own pre-registered columns, carry the flip columns, and the report separates pre-registered from post-hoc."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import write_synthetic_dataset

from bcwm.agent import recalib
from bcwm.config import Config
from bcwm.eval.diagnostic import COVERAGE_KEYS, KEYS, UNFLIPPED_KEYS
from bcwm.eval.flips import FLIP_COLUMNS
from bcwm.pipeline.flip_report import VIEWS
from bcwm.pipeline.run import FLIP_REPORT_FILE, FLIP_SUMMARY_FILE, run_arm, write_flip_report

TASK, DATASET, SEED = "fake_task", "medium", 0
EP_STEPS = 16


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "diag_flips.py"
    spec = importlib.util.spec_from_file_location("diag_flips_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FlippingEnv:
    """Fake env with torso_zz(): every second episode (per env instance) ends on its back from step 4, with
    zero reward after it; the others stay upright at reward 1."""
    action_dim = 2

    def __init__(self, task, seed, action_repeat=2):
        self.t, self.episode = 0, -1

    def _frame(self):
        return np.random.default_rng(100 + self.t).integers(0, 256, (64, 64, 3), dtype=np.uint8)

    def _down(self):
        return self.episode % 2 == 1 and self.t >= 4

    def reset(self):
        self.t, self.episode = 0, self.episode + 1
        return self._frame()

    def torso_zz(self):
        return -1.0 if self._down() else 0.95

    def step(self, a):
        self.t += 1
        return self._frame(), 0.0 if self._down() else 1.0, self.t == EP_STEPS


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("flips")
    write_synthetic_dataset(tmp / "main" / TASK / DATASET / "64px")
    mp = pytest.MonkeyPatch()
    mp.setattr(recalib, "N_SEGMENTS_TRAIN", 128)
    mp.setattr(recalib, "N_SEGMENTS_HELDOUT", 128)
    mp.setattr(recalib, "MATCH_BATCH", 64)
    try:
        run_arm(Config.tiny(), "ours", TASK, DATASET, SEED, tmp, tmp / "cache", tmp / "out" / "ours" / f"s{SEED}",
                env_factory=FlippingEnv, expected_len=None)
    finally:
        mp.undo()
    return tmp


def _rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _argv(root, *extra):
    return ["--out-root", str(root / "out"), "--task", TASK, "--dataset", DATASET, "--arms", "ours",
            "--seeds", str(SEED), "--n-boot", "50", *extra]


@pytest.mark.slow
def test_run_arm_rows_carry_flip_columns(run):
    rows = _rows(run / "out" / "ours" / f"s{SEED}" / "metrics.jsonl")
    cfg = Config.tiny()
    for r in rows:
        assert set(FLIP_COLUMNS) <= set(r) and set(KEYS) <= set(r) and set(UNFLIPPED_KEYS) <= set(r)
        assert all(isinstance(r[k], float) for k in UNFLIPPED_KEYS)   # episode 0 of each eval is upright
        if r["n_flipped"] == 0:          # same key and windows as the oracle KEYS: bit-identical
            assert r["oracle_bellman_err_unflipped"] == r["oracle_bellman_err"]
            assert r["oracle_latent_err_unflipped"] == r["oracle_latent_err"]
        assert r["flip_source"] == "torso" and r["n_eval_episodes"] == cfg.eval_episodes
        assert r["n_flipped"] == cfg.eval_episodes // 2      # odd episodes flip
    rdir = run / "out" / "ours" / f"s{SEED}"                  # the inline report, rewritten every checkpoint
    summary = json.loads((rdir / FLIP_SUMMARY_FILE).read_text())
    assert set(summary["views"]) == set(VIEWS) and summary["views"]["all"]["n"] == len(rows)
    assert "POST-HOC" in (rdir / FLIP_REPORT_FILE).read_text()


def test_write_flip_report_survives_os_errors(tmp_path, monkeypatch, caplog):
    from test_flip_report import flip_driven_rows

    def full_disk(self, *a, **k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(Path, "write_text", full_disk)
    write_flip_report(tmp_path, flip_driven_rows(n_runs=2, per_run=5), "t", n_boot=20)   # must not raise
    write_flip_report(tmp_path / "vanished", flip_driven_rows(n_runs=2, per_run=5), "t", n_boot=20)
    assert "could not write" in caplog.text and "No space left" in caplog.text


def test_unflipped_errors_use_the_checkpoint_metrics_windows(monkeypatch):
    """With no flipped episode, `unflipped_oracle_metrics` must call the sampler on the same episodes, with the
    same rng state and error key that `checkpoint_metrics` derives for its oracle population."""
    import jax
    from bcwm.eval import diagnostic

    seen = {}

    def fake(cfg, wm, agent, ctx, eps, rng, key):
        seen.update(eps=eps, draw=rng.integers(0, 2 ** 31), key=np.asarray(key))
        return {"pixel_err": 0.0, "latent_err": 1.0, "bellman_err": 2.0, "pred_err": 0.0}
    monkeypatch.setattr(diagnostic, "_one_step_metrics", fake)
    key = jax.random.fold_in(jax.random.PRNGKey(0), 3)
    eps = [{"id": 0}, {"id": 1}]
    out = diagnostic.unflipped_oracle_metrics(None, None, None, None, eps, [False, False], key)
    k_rng, k_oracle, *_ = jax.random.split(key, 5)                      # checkpoint_metrics' derivation
    want = np.random.default_rng(int(jax.random.randint(k_rng, (), 0, 2 ** 31 - 1))).integers(0, 2 ** 31)
    assert seen["eps"] == eps and seen["draw"] == want
    assert np.array_equal(seen["key"], np.asarray(k_oracle))
    assert out == {"oracle_bellman_err_unflipped": 2.0, "oracle_latent_err_unflipped": 1.0}
    nan = diagnostic.unflipped_oracle_metrics(None, None, None, None, eps, [True, True], key)
    assert all(np.isnan(v) for v in nan.values())


def test_write_flip_report_never_raises(tmp_path, monkeypatch):
    import bcwm.pipeline.run as run_mod

    def boom(*a, **k):
        raise RuntimeError("synthetic failure")
    monkeypatch.setattr(run_mod, "flip_summary", boom)
    write_flip_report(tmp_path, [{"arm": "ours", "seed": 0}], "t")
    assert "flip report failed after 1 rows" in (tmp_path / FLIP_REPORT_FILE).read_text()
    assert not (tmp_path / FLIP_SUMMARY_FILE).exists()


_POST_HOC = {"flip_columns": FLIP_COLUMNS, "unflipped_oracle_metrics": UNFLIPPED_KEYS,
             "coverage_metrics": COVERAGE_KEYS}


@pytest.mark.parametrize("target", sorted(_POST_HOC))
def test_checkpoint_row_survives_a_failing_post_hoc_group(monkeypatch, caplog, target):
    """Review A1: an exception in one exploratory column group is logged and fills that group with NaN (null in
    the strict-JSON row); every other column is still written."""
    import logging
    from types import SimpleNamespace

    import bcwm.pipeline.run as run_mod
    from bcwm.eval.evaluate import EvalResult

    result = EvalResult(score=0.5, gap=1.0, episodes=[{"id": 0}], start_q=2.0, episode_gaps=(1.0,))
    monkeypatch.setattr(run_mod, "evaluate", lambda *a, **k: result)
    monkeypatch.setattr(run_mod, "checkpoint_metrics", lambda *a, **k: dict.fromkeys(KEYS, 1.0))
    monkeypatch.setattr(run_mod.recalib, "value_scale", lambda *a, **k: 1.0)
    monkeypatch.setattr(run_mod, "flip_labels", lambda eps: np.zeros(len(eps), bool))
    for name, keys in _POST_HOC.items():
        monkeypatch.setattr(run_mod, name, lambda *a, _keys=keys, **k: dict.fromkeys(_keys, 0.0))

    def boom(*a, **k):
        raise RuntimeError("synthetic failure")
    monkeypatch.setattr(run_mod, target, boom)
    ctx = SimpleNamespace(mean_len=1.0, zero_len_frac=0.0, threshold=None, metrics={"warnings": ["agent warning"]})
    cfg = Config.tiny()
    with caplog.at_level(logging.WARNING, logger=run_mod.__name__):
        row = run_mod.checkpoint_row(cfg, "ours", "t", "medium", 0, cfg.ckpt_every, None, None, ctx, None, [], None,
                                     None, "stamp")
    assert "synthetic failure" in caplog.text
    group = {"flip_columns": "flip columns", "unflipped_oracle_metrics": "unflipped oracle errors",
             "coverage_metrics": "coverage"}[target]
    # review adv-4: the failure is visible from metrics.jsonl alone, after the agent's own warnings
    assert row["warnings"] == ["agent warning", f"{group} failed at step {cfg.ckpt_every}: RuntimeError"]
    assert ctx.metrics["warnings"] == ["agent warning"]              # the agent's list is not mutated
    json.dumps(row, allow_nan=False)                                 # still strict JSON
    assert all(row[k] == 1.0 for k in KEYS) and row["config_stamp"] == "stamp"
    for name, keys in _POST_HOC.items():
        for k in keys:
            if name == target:
                assert k in row and row[k] is None and k in row["nonfinite"], k
            else:
                assert row[k] == 0.0, k


@pytest.mark.slow
def test_rebuilt_rows_reproduce_the_runs_preregistered_columns(run, tmp_path, capsys):
    out = tmp_path / "rows.jsonl"
    report = tmp_path / "flips.md"
    code = _script().main(_argv(run, "--data-root", str(run), "--cache-root", str(run / "cache"), "--tiny",
                                "--rows-out", str(out), "--report", str(report),
                                "--summary-json", str(tmp_path / "flips.json")), env_factory=FlippingEnv)
    assert code == 0
    orig = _rows(run / "out" / "ours" / f"s{SEED}" / "metrics.jsonl")
    new = _rows(out)
    assert [r["step"] for r in new] == [r["step"] for r in orig]
    for a, b in zip(orig, new):
        for k in ("score", "gap", "start_q", "v_scale", *KEYS, *FLIP_COLUMNS, *UNFLIPPED_KEYS):
            if a[k] is None or b[k] is None:
                assert a[k] is None and b[k] is None, k
            elif isinstance(a[k], str):
                assert a[k] == b[k], k
            else:
                assert b[k] == pytest.approx(a[k], rel=1e-5, abs=1e-6), k
        assert b["mean_len"] is None and b["config_stamp"] == a["config_stamp"]   # not in a checkpoint
    summary = json.loads((tmp_path / "flips.json").read_text())
    assert set(summary["views"]) == {"all", "unflipped", "covariate", "strat_none", "strat_some", "gap_only"}
    text = report.read_text()
    assert text.index("PRE-REGISTERED") < text.index("POST-HOC") and text in capsys.readouterr().out
    assert _script().main(_argv(run, "--rows-in", str(out), "--exclude-steps", str(new[0]["step"]))) == 0
    assert f"{len(new) - 1} checkpoint rows from 1 runs" in capsys.readouterr().out   # CPU re-report from rows


@pytest.mark.slow
def test_from_rows_mode_needs_no_artifacts_and_excludes_steps(run, capsys):
    steps = [r["step"] for r in _rows(run / "out" / "ours" / f"s{SEED}" / "metrics.jsonl")]
    assert _script().main(_argv(run, "--from-rows", "--exclude-steps", str(steps[0]))) == 0
    out = capsys.readouterr().out
    assert f"excluding steps [{steps[0]}]" in out and f"{len(steps) - 1} checkpoint rows from 1 runs" in out


def test_missing_runs_and_artifacts_exit_2(tmp_path):
    mod = _script()
    assert mod.main(["--out-root", str(tmp_path), "--from-rows", "--arms", "ours", "--seeds", "0"]) == 2
    write_synthetic_dataset(tmp_path / "main" / TASK / DATASET / "64px")
    (tmp_path / "ours" / "s0").mkdir(parents=True)
    argv = ["--out-root", str(tmp_path), "--task", TASK, "--dataset", DATASET, "--arms", "ours", "--seeds", "0",
            "--data-root", str(tmp_path), "--cache-root", str(tmp_path / "cache"), "--tiny"]
    assert mod.main(argv, env_factory=FlippingEnv) == 2        # world model not cached
    with pytest.raises(SystemExit):
        mod.main(["--out-root", str(tmp_path)])               # rebuild mode needs --data-root / --cache-root
