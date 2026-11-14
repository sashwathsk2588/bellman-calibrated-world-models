"""scripts/bc_frozen_latents.py: pure BC on frozen latents over a feature-noise sweep, with a flip metric."""
import csv
import importlib.util
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import write_synthetic_dataset

from bcwm.agent.td3bc import init_train_state
from bcwm.config import Config
from bcwm.pipeline.artifacts import ArtifactCache, atomic_pickle
from bcwm.pipeline.run import cache_keys
from bcwm.world_model.rssm import wm_init

TASK, DATASET, SEED = "fake_task", "medium", 1
EP_STEPS = 12


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "bc_frozen_latents.py"
    spec = importlib.util.spec_from_file_location("bc_frozen_latents_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ZZFakeEnv:
    """Deterministic frames, reward 0.5 per step, EP_STEPS steps; every other episode is on its back."""
    action_dim = 2

    def __init__(self, task, seed, action_repeat=2):
        self.t, self.ep = 0, -1

    def _frame(self):
        return np.random.default_rng(100 + self.t).integers(0, 256, (64, 64, 3), dtype=np.uint8)

    def reset(self):
        self.t, self.ep = 0, self.ep + 1
        return self._frame()

    def step(self, a):
        assert np.asarray(a).shape == (2,) and np.all(np.abs(a) <= 1.0)
        self.t += 1
        return self._frame(), 0.5, self.t == EP_STEPS

    def torso_zz(self):
        return -0.9 if self.ep % 2 else 0.95


# --------------------------------------------------------------------------- flip metric
def test_flipped_episode_uses_the_tail_median():
    mod = _script()
    assert mod.flipped_episode([1.0] * 100 + [-0.8] * 60, 0.5) == (True, True)       # flipped onto its back
    assert mod.flipped_episode([1.0] * 100 + [0.07] * 60, 0.5) == (True, False)      # stuck rear-vertical
    assert mod.flipped_episode([1.0] * 120 + [-0.5] * 10 + [1.0] * 40, 0.5) == (False, False)  # recovered dip
    with pytest.raises(ValueError):
        mod.flipped_episode([], 0.5)


def test_summarize_splits_scores_by_flip():
    mod = _script()
    s = mod.summarize([50.0, 10.0, 52.0, 8.0], [(False, False), (True, True), (False, False), (True, False)])
    assert s["n_episodes"] == 4 and s["flip_rate"] == 0.5 and s["on_back_rate"] == 0.25
    assert s["score"] == 30.0 and s["score_unflipped"] == 51.0 and s["score_flipped"] == 9.0 and s["n_unflipped"] == 2
    none = mod.summarize([50.0], [(False, False)])
    assert none["flip_rate"] == 0.0 and math.isnan(none["score_flipped"])
    with pytest.raises(ValueError):
        mod.summarize([1.0, 2.0], [(False, False)])


def test_zz_recorder_records_one_list_per_episode():
    rec = _script().ZZRecorder(ZZFakeEnv(TASK, 0))
    for _ in range(2):
        rec.reset()
        done = False
        while not done:
            done = rec.step(np.zeros(2))[2]
    assert [len(e) for e in rec.episodes] == [EP_STEPS, EP_STEPS]
    assert set(rec.episodes[0]) == {0.95} and set(rec.episodes[1]) == {-0.9}


# --------------------------------------------------------------------------- BC step
def test_bc_step_lowers_the_bc_loss_and_noise_changes_the_update():
    mod, cfg = _script(), Config.tiny()
    rng = np.random.default_rng(0)
    feat = jnp.asarray(rng.normal(size=(64, 6)).astype(np.float32))
    action = jnp.asarray(np.tanh(rng.normal(size=(64, 2))).astype(np.float32))
    actor0 = init_train_state(cfg, jax.random.PRNGKey(0), 6, 2).params.actor
    out = {}
    for sigma in (0.0, 0.3):
        tx, step = mod.make_bc_step(cfg, sigma, 2, 64)
        actor, opt, losses = actor0, tx.init(actor0), []
        for i in range(200):
            actor, opt, loss = step(actor, opt, feat, action, jax.random.PRNGKey(i))
            losses.append(float(loss))
        assert np.mean(losses[-20:]) < np.mean(losses[:20]), sigma
        out[sigma] = actor
    assert not np.allclose(jax.tree_util.tree_leaves(out[0.0])[0], jax.tree_util.tree_leaves(out[0.3])[0])


# --------------------------------------------------------------------------- end to end
@pytest.fixture
def root(tmp_path):
    """Synthetic dataset plus a random-init world model at the `ours` world-model cache key of Config.tiny()."""
    write_synthetic_dataset(tmp_path / "main" / TASK / DATASET / "64px")
    cfg = Config.tiny()
    key = cache_keys(cfg, "ours", TASK, DATASET, SEED)["world_model"]
    atomic_pickle(ArtifactCache(tmp_path / "cache").path("world_model", key),
                  jax.device_get(wm_init(cfg, jax.random.PRNGKey(0), 2)))
    return tmp_path


def _argv(root, *extra):
    return ["--task", TASK, "--dataset", DATASET, "--seed", str(SEED), "--data-root", str(root),
            "--cache-root", str(root / "cache"), "--csv", str(root / "out" / "bc.csv"), "--tiny", *extra]


def test_writes_a_row_per_sigma_and_checkpoint(root, capsys):
    mod = _script()
    code = mod.main(_argv(root, "--feat-noise", "0", "0.3", "--steps", "6", "3", "--eval-episodes", "4",
                          "--save-dir", str(root / "out" / "actors"), "--ledger", str(root / "ledger.csv")),
                    env_factory=ZZFakeEnv)
    assert code == 0, capsys.readouterr().out
    with open(root / "out" / "bc.csv") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == list(mod.CSV_FIELDS)
    assert [(float(r["feat_noise"]), int(r["step"])) for r in rows] == [(0.0, 3), (0.0, 6), (0.3, 3), (0.3, 6)]
    for r in rows:
        assert int(r["n_episodes"]) == 4
        assert float(r["flip_rate"]) == 0.5 and float(r["on_back_rate"]) == 0.5  # every other fake episode
        assert float(r["score"]) == pytest.approx(EP_STEPS * 0.5 / 10)
        assert all(np.isfinite(float(r[k])) for k in ("bc_loss", "train_bc_mse", "held_bc_mse"))
    by = {(float(r["feat_noise"]), int(r["step"])): r for r in rows}
    assert by[(0.0, 6)]["train_bc_mse"] != by[(0.3, 6)]["train_bc_mse"]  # the noise reached the actor update
    assert len(list((root / "out" / "actors").glob("bc_sigma*_*.pkl"))) == 4
    zz = np.load(root / "out" / "actors" / "zz_sigma0.3_0000006.npz")
    assert sorted(zz.files) == ["ep0000", "ep0001", "ep0002", "ep0003", "score"]
    assert zz["ep0000"].shape == (EP_STEPS,) and set(zz["ep0001"]) == {np.float32(-0.9)}
    scales = json.loads((root / "out" / "bc.scales.json").read_text())
    cfg = Config.tiny()
    assert scales["deter_dim"] == cfg.deter and scales["probs_dim"] == cfg.stoch * cfg.classes
    assert all(np.isfinite(v) and v >= 0 for v in scales.values())
    assert scales["deter_resample_rms"] + scales["probs_resample_rms"] > 0  # a different sampling key moves the latents
    ledger = (root / "ledger.csv").read_text().splitlines()
    assert len(ledger) == 2 and ",bc_frozen_latents," in ledger[1]


def test_refuses_to_build_a_missing_world_model(tmp_path, capsys):
    write_synthetic_dataset(tmp_path / "main" / TASK / DATASET / "64px")
    assert _script().main(_argv(tmp_path)) == 2
    assert "never builds" in capsys.readouterr().err


def test_rejects_negative_noise(root):
    with pytest.raises(SystemExit):
        _script().main(_argv(root, "--feat-noise", "-0.1"))
