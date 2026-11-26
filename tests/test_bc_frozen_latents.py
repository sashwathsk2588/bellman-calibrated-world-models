"""scripts/bc_frozen_latents.py: pure BC on frozen latents over a feature-noise sweep, with a flip metric."""
import csv
import importlib.util
import json
import math
from dataclasses import replace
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
def test_episode_flags_use_the_shared_flip_rule():
    """The shared `bcwm.eval.flips` rule (median torso zz < 0.3 over the last 100 entries), not the script's old
    one (< 0.5 over the last 50). Two cases pin it against drift in either constant: the [0.4] * 100 tail is a
    flip only under the old threshold, and the [0.2] * 50 tail only under a 50-entry tail."""
    mod = _script()
    ep = {"reward": np.ones(160, np.float32)}
    assert mod.episode_flags(ep, [1.0] * 60 + [-0.8] * 100) == (True, True)        # flipped onto its back
    assert mod.episode_flags(ep, [1.0] * 60 + [0.07] * 100) == (True, False)       # stuck rear-vertical
    assert mod.episode_flags(ep, [1.0] * 60 + [0.4] * 100) == (False, False)       # the old rule said flipped
    assert mod.episode_flags(ep, [1.0] * 110 + [0.2] * 50) == (False, False)       # a 50-entry tail would too
    assert mod.episode_flags(ep, [1.0] * 80 + [-0.5] * 20 + [1.0] * 60) == (False, False)  # recovered dip
    nan_zz = mod.episode_flags({"reward": np.zeros(160, np.float32)}, [math.nan] * 160)
    assert nan_zz == (True, False)  # no usable zz: the shared rule falls back to the reward proxy
    with pytest.raises(ValueError):
        mod.episode_flags(ep, [])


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
        assert r["flip_rule"] == mod.flips.FLIP_RULE and r["flip_rule"]  # the rule rides in the row, not just the log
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


# --------------------------------------------------------------------------- held-out curve (G1) and R15 freeze point
def test_held_every_logs_a_curve_without_changing_training(root, capsys):
    """--held-every 2 writes {stem}.curve.csv at every 2nd BC update, every R15 check point and every --steps
    checkpoint, and leaves the main CSV rows and the saved actor params identical to --held-every 0."""
    mod = _script()
    out = {}
    for every in (0, 2):
        d = root / f"out{every}"
        argv = _argv(root, "--feat-noise", "0", "0.3", "--steps", "3", "6", "--eval-episodes", "2",
                     "--save-dir", str(d / "actors"), "--held-every", str(every))
        argv[argv.index("--csv") + 1] = str(d / "bc.csv")
        assert mod.main(argv, env_factory=ZZFakeEnv) == 0, capsys.readouterr().out
        with open(d / "bc.csv") as f:
            rows = list(csv.DictReader(f))
        params = {p.name: p.read_bytes() for p in sorted((d / "actors").glob("bc_sigma*.pkl"))}
        out[every] = (rows, params, d)
    assert out[0][0] == out[2][0]  # main CSV rows, every column
    assert out[0][1] == out[2][1] and len(out[0][1]) == 4  # actor params at every checkpoint, bit for bit
    assert not (out[0][2] / "bc.curve.csv").exists()  # --held-every 0: no curve file, behaviour unchanged
    with open(out[2][2] / "bc.curve.csv") as f:
        curve = list(csv.DictReader(f))
    assert list(curve[0]) == list(mod.CURVE_FIELDS) == ["task", "dataset", "seed", "arm", "feat_noise", "step",
                                                        "train_bc_mse", "held_bc_mse"]
    es_every = Config.tiny().actor_es_every // Config.tiny().policy_delay  # R15 check points, in BC updates
    want = sorted({s for s in range(1, 7) if s % 2 == 0 or s % es_every == 0} | {3, 6})
    for sigma in ("0.0", "0.3"):
        assert [int(r["step"]) for r in curve if r["feat_noise"] == sigma] == want
    main_rows = {(r["feat_noise"], r["step"]): r for r in out[2][0]}
    for r in curve:  # the same function and latents as the main CSV columns
        assert all(np.isfinite(float(r[k])) and float(r[k]) >= 0 for k in ("train_bc_mse", "held_bc_mse"))
        if (r["feat_noise"], r["step"]) in main_rows:
            m = main_rows[(r["feat_noise"], r["step"])]
            assert (r["train_bc_mse"], r["held_bc_mse"]) == (m["train_bc_mse"], m["held_bc_mse"])
    assert "R15" in capsys.readouterr().out  # the freeze-point summary is printed per sigma


def test_rejects_negative_held_every(root, capsys):
    with pytest.raises(SystemExit):
        _script().main(_argv(root, "--held-every", "-1"))
    assert "--held-every must be >= 0" in capsys.readouterr().err  # the option exists; the value is rejected


@pytest.mark.parametrize("values, patience, frozen_idx, best_idx", [
    ([1.0, 0.5, 0.498, 0.7], 2, 3, 2),             # test_td3bc's rising sequence: freeze at the 4th check
    ([1.0, 0.991, 0.982, 0.975, 0.976], 2, 4, 3),  # test_td3bc's sub-1% creep: freeze at the 5th check
    ([1.0, 0.9, 0.8, 0.7], 2, None, 3),            # always improving: no freeze, best is the last
])
def test_r15_freeze_point_reuses_the_agent_rule(values, patience, frozen_idx, best_idx):
    """`r15_freeze` replays a held-out curve through td3bc's own early-stop update (the agent's rule, not a copy)."""
    mod = _script()
    steps = [1_250 * (k + 1) for k in range(len(values))]
    res = mod.r15_freeze(steps, values, patience)
    assert res["frozen_at"] == (None if frozen_idx is None else steps[frozen_idx])
    assert res["best_step"] == steps[best_idx] and res["best_mse"] == pytest.approx(values[best_idx])
    assert res["n_checks"] == (len(values) if frozen_idx is None else frozen_idx + 1)


def test_r15_freeze_uses_td3bc_constants_and_update():
    import bcwm.agent.td3bc as td3bc
    mod = _script()
    assert mod.actor_es_update is td3bc.actor_es_update and mod.ACTOR_ES_MIN_GAIN is td3bc.ACTOR_ES_MIN_GAIN
    d = Config.default()
    assert mod.r15_check_every(d) == d.actor_es_every // d.policy_delay == 1_250
    assert mod.R15_PATIENCE == 4


def test_curve_points_on_the_g1_grid_include_every_r15_check():
    """G1's real grid, which tiny (check every 1 update) cannot exercise: the 500 grid misses 1_250-multiples."""
    pts = _script().curve_points(500, 1_250, [1_000, 2_500, 5_000, 10_000, 20_000])
    assert {1_250, 3_750, 6_250, 20_000} <= pts
    assert set(range(500, 20_001, 500)) <= pts and set(range(1_250, 20_001, 1_250)) <= pts
    assert pts == set(range(500, 20_001, 500)) | set(range(1_250, 20_001, 1_250))
    assert _script().curve_points(0, 1_250, [1_000]) == set()


def test_r15_summary_uses_only_the_r15_check_points():
    """A hand-built curve at every = 1_250 (default cfg). The 500-only rows carry values that would trigger an early
    freeze if read (rising at 500 / 1_000 / 1_500); at the check points the mse falls, so R15 never freezes."""
    mod = _script()
    cfg = Config.default()
    held = {500: 0.1, 1_000: 0.9, 1_250: 0.50, 1_500: 0.95, 2_000: 0.99, 2_500: 0.40, 3_000: 0.999, 3_750: 0.30,
            4_000: 0.9999, 5_000: 0.20}
    curve = [{"feat_noise": 0.0, "step": s, "held_bc_mse": v} for s, v in held.items()]
    curve.append({"feat_noise": 0.3, "step": 1_250, "held_bc_mse": 0.0})  # another sigma: ignored
    line = mod.r15_summary(cfg, 0.0, curve)
    assert "no freeze by BC step 5000 (4 checks)" in line and "BC step 5000 (held mse 0.2000)" in line
    rising = [{"feat_noise": 0.0, "step": 1_250 * k, "held_bc_mse": 0.5 + 0.1 * k} for k in range(1, 7)]
    line = mod.r15_summary(cfg, 0.0, rising + [{"feat_noise": 0.0, "step": 500, "held_bc_mse": 0.01}])
    assert "freezes at BC step 6250 (~agent step 12500, check 5)" in line and "restoring BC step 1250" in line


def test_bad_r15_interval_fails_before_loading_anything(tmp_path, monkeypatch, capsys):
    """--held-every > 0 with actor_es_every not a multiple of policy_delay is a usage error, raised before the world
    model is looked up (here none is cached: without the early check the script would exit 2 'never builds')."""
    mod = _script()
    monkeypatch.setattr(mod.Config, "tiny", classmethod(lambda cls: replace(cls(), actor_es_every=3)))
    with pytest.raises(SystemExit) as e:
        mod.main(_argv(tmp_path, "--held-every", "1"))
    assert e.value.code == 2 and "not a multiple of policy_delay" in capsys.readouterr().err
