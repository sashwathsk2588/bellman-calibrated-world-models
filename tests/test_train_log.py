"""Training diagnostics (final review C1): the Phase 0 / 1 / ensemble loops log metrics to JSONL every
LOG_EVERY steps (and at the last step) and raise FloatingPointError on a non-finite value."""
import json
import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import bcwm.train_log as train_log
from bcwm.config import Config
from bcwm.data.vd4rl import load_episodes
from bcwm.stopping import train_dyn_ensemble
from bcwm.teacher.iql import train_teacher
from bcwm.world_model.rssm import wm_init
from bcwm.world_model.train import train_world_model


def _eps(synthetic_dataset):
    return load_episodes(synthetic_dataset, 2, expected_len=None)


def _rows(path):
    return [json.loads(l, parse_constant=lambda c: pytest.fail(f"bare {c} in JSON"))
            for l in path.read_text().splitlines()]


# --------------------------------------------------------------------------- helper
def test_log_steps_every_interval_and_always_the_last():
    assert [s for s in range(1, 21) if train_log.should_log(s, 20, every=5)] == [5, 10, 15, 20]
    assert [s for s in range(1, 8) if train_log.should_log(s, 7, every=1000)] == [7]  # tiny: the step count


def test_log_metrics_appends_jsonl_rows_with_phase_and_step(tmp_path):
    path = tmp_path / "sub" / "x.log.jsonl"
    train_log.log_metrics(path, "teacher", 5, {"q_loss": jnp.float32(1.5), "v_mean": np.float64(-2.0)})
    train_log.log_metrics(path, "teacher", 10, {"q_loss": 0.5, "v_mean": 1.0})
    rows = _rows(path)
    assert rows == [{"phase": "teacher", "step": 5, "q_loss": 1.5, "v_mean": -2.0, "nonfinite": []},
                    {"phase": "teacher", "step": 10, "q_loss": 0.5, "v_mean": 1.0, "nonfinite": []}]


def test_log_metrics_without_a_path_still_checks_finiteness():
    assert train_log.log_metrics(None, "wm", 1, {"loss": 1.0}) == {"loss": 1.0}
    with pytest.raises(FloatingPointError, match="wm.*step 3.*loss"):
        train_log.log_metrics(None, "wm", 3, {"loss": jnp.float32(np.nan)})


def test_log_metrics_writes_the_diverged_row_before_raising(tmp_path):
    path = tmp_path / "x.log.jsonl"
    with pytest.raises(FloatingPointError):
        train_log.log_metrics(path, "ensemble", 7, {"loss": math.inf, "ok": 1.0})
    (row,) = _rows(path)
    assert row["loss"] is None and row["nonfinite"] == ["loss"] and row["ok"] == 1.0


# --------------------------------------------------------------------------- the three loops
def test_teacher_logs_every_interval_and_at_the_end(synthetic_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(train_log, "LOG_EVERY", 2)
    cfg = replace(Config.tiny(), teacher_steps=5)
    train_teacher(cfg, _eps(synthetic_dataset), jax.random.PRNGKey(0), log_path=tmp_path / "t.jsonl")
    rows = _rows(tmp_path / "t.jsonl")
    assert [r["step"] for r in rows] == [2, 4, 5] and {r["phase"] for r in rows} == {"teacher"}
    assert {"q_loss", "v_loss", "q_mean", "v_mean"} <= set(rows[0])


def test_world_model_logs_and_raises_mid_run_on_nan(synthetic_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(train_log, "LOG_EVERY", 2)
    cfg = replace(Config.tiny(), wm_steps=3)
    eps = _eps(synthetic_dataset)
    train_world_model(cfg, eps, jax.random.PRNGKey(0), log_path=tmp_path / "wm.jsonl")
    rows = _rows(tmp_path / "wm.jsonl")
    assert [r["step"] for r in rows] == [2, 3] and "loss" in rows[0] and "reward_mse" in rows[0]
    for e in eps:
        e["reward"] = np.full_like(e["reward"], np.nan)
    cfg = replace(cfg, wm_steps=50)
    with pytest.raises(FloatingPointError, match="step 2"):  # stops at the first log, not after 50 steps
        train_world_model(cfg, eps, jax.random.PRNGKey(0), log_path=tmp_path / "bad.jsonl")


def test_ensemble_logs_its_loss_and_raises_on_nan(synthetic_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(train_log, "LOG_EVERY", 2)
    cfg = replace(Config.tiny(), ens_steps=4)
    eps = _eps(synthetic_dataset)
    wm = wm_init(cfg, jax.random.PRNGKey(0), 2)
    train_dyn_ensemble(cfg, wm, eps, jax.random.PRNGKey(1), log_path=tmp_path / "e.jsonl")
    rows = _rows(tmp_path / "e.jsonl")
    assert [r["step"] for r in rows] == [2, 4] and rows[0]["phase"] == "ensemble"
    assert rows[0]["loss"] > 0
    for e in eps:
        e["action"] = np.full_like(e["action"], np.nan)
    with pytest.raises(FloatingPointError, match="ensemble"):
        train_dyn_ensemble(cfg, wm, eps, jax.random.PRNGKey(1))  # no log path: still checked


def test_loops_keep_their_old_positional_signatures(synthetic_dataset):
    eps = _eps(synthetic_dataset)
    cfg = replace(Config.tiny(), teacher_steps=1, wm_steps=1)
    train_teacher(cfg, eps, jax.random.PRNGKey(0))
    train_world_model(cfg, eps, jax.random.PRNGKey(0), None)
