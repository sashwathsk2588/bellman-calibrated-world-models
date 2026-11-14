"""bcwm.eval.flips: the flip detector, the per-checkpoint flip columns, and the torso signal that
bcwm.eval.evaluate records (synthetic episodes; the real-physics readout is a `sim` test)."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import bcwm.eval.evaluate as evaluate_mod
from bcwm.config import Config
from bcwm.eval.evaluate import evaluate
from bcwm.eval.flips import (FLIP_COLUMNS, FLIP_RULE, FLIP_TAIL, REWARD_TAIL_MAX, TORSO_KEY, ZZ_MAX, flip_columns,
                             flip_labels, flip_onset, flip_source, is_flipped, proxy_labels)
from bcwm.world_model.rssm import wm_init

N = 501  # entries of a 1000-env-step episode at action_repeat 2


def ep(reward, zz=None):
    e = {"reward": np.asarray(reward, np.float32)}
    if zz is not None:
        e[TORSO_KEY] = np.asarray(zz, np.float32)
    return e


def running(n=N):
    return np.full(n, 1.0)


def stuck_after(t, n=N, value=-1.0):
    zz = np.full(n, 0.95)
    zz[t:] = value
    return zz


# --------------------------------------------------------------------------- torso rule
def test_upright_episode_is_not_flipped():
    e = ep(running(), np.full(N, 0.95))
    assert flip_source(e) == "torso" and not is_flipped(e) and flip_onset(e) is None


def test_ending_on_its_back_is_flipped_with_onset_at_the_flip():
    e = ep(running(), stuck_after(340))
    assert is_flipped(e) and flip_onset(e) == 340


def test_reared_vertical_counts_as_flipped():
    # impl-a's dataset case: rooty ~ -1.5 gives zz ~ +0.07, above 0 but below ZZ_MAX
    e = ep(running(), stuck_after(340, value=0.07))
    assert 0 < 0.07 < ZZ_MAX and is_flipped(e) and flip_onset(e) == 340


def test_a_flip_that_recovers_before_the_tail_is_unflipped():
    zz = np.full(N, 0.95)
    zz[100:250] = -1.0
    assert not is_flipped(ep(running(), zz))


def test_median_ignores_transient_dips_in_the_tail():
    zz = np.full(N, 0.95)
    zz[-FLIP_TAIL::5] = -1.0          # 20% of the tail dips (a galloping cheetah pitching)
    assert not is_flipped(ep(running(), zz))
    zz = stuck_after(N - FLIP_TAIL)
    zz[-FLIP_TAIL::5] = 0.95          # stuck, with 20% upright readings
    assert is_flipped(ep(running(), zz))


def test_torso_decides_even_when_reward_disagrees():
    # stalled upright: reward ~0 but zz ~1 -> the canonical signal says unflipped, the proxy says flipped
    e = ep(np.zeros(N), np.full(N, 0.95))
    assert not is_flipped(e) and proxy_labels([e]).tolist() == [True]


# --------------------------------------------------------------------------- reward proxy
def test_proxy_is_used_without_torso_and_finds_the_flat_tail():
    r = running()
    r[300:] = 0.01
    e = ep(r)
    assert flip_source(e) == "reward" and is_flipped(e) and flip_onset(e) == 300
    assert not is_flipped(ep(running()))


def test_proxy_threshold_sits_between_the_observed_modes():
    # observations, not thresholds (impl-a): lowest healthy 50-step mean 0.49, stuck episode 0.01-0.02
    assert not is_flipped(ep(np.full(N, 0.49)))
    assert is_flipped(ep(np.full(N, 0.02)))
    assert 0.02 < REWARD_TAIL_MAX < 0.49


def test_non_finite_torso_falls_back_to_the_proxy():
    e = ep(np.zeros(N), np.full(N, np.nan))       # PixelDMC.torso_zz on a domain without a torso
    assert flip_source(e) == "reward" and is_flipped(e)
    assert flip_source(ep(running(), np.zeros(0))) == "reward"


def test_short_episodes_use_all_their_entries():
    assert is_flipped(ep(np.ones(10), np.full(10, -1.0)))
    assert not is_flipped(ep(np.zeros(10), np.full(10, 0.9)))


def test_flip_labels_is_one_bool_per_episode():
    eps = [ep(running(), np.full(N, 0.95)), ep(running(), stuck_after(10)), ep(np.zeros(N))]
    out = flip_labels(eps)
    assert out.dtype == bool and out.tolist() == [False, True, True]


# --------------------------------------------------------------------------- per-checkpoint columns
def test_flip_columns_separate_the_gap():
    eps = [ep(running(), np.full(N, 0.95)), ep(running(), stuck_after(10)), ep(running(), np.full(N, 0.95)),
           ep(running(), stuck_after(200))]
    cols = flip_columns(eps, [1.0, 40.0, 3.0, 30.0])
    assert tuple(cols) == FLIP_COLUMNS
    assert cols["flip_rate"] == 0.5 and cols["n_flipped"] == 2 and cols["n_eval_episodes"] == 4
    assert cols["gap_unflipped"] == pytest.approx(2.0)
    assert cols["flip_source"] == "torso" and cols["flip_rule"] == FLIP_RULE


def test_flip_columns_all_flipped_gives_nan_gap_and_mixed_source():
    cols = flip_columns([ep(running(), stuck_after(0)), ep(np.zeros(N))], [5.0, 6.0])
    assert cols["flip_rate"] == 1.0 and math.isnan(cols["gap_unflipped"]) and cols["flip_source"] == "mixed"


def test_flip_columns_need_one_gap_per_episode():
    with pytest.raises(ValueError, match="one gap per episode"):
        flip_columns([ep(running())], [1.0, 2.0])
    with pytest.raises(ValueError):
        flip_columns([], [])


# --------------------------------------------------------------------------- evaluate records the signal
class TorsoEnv:
    """6-step fake env exposing torso_zz(): upright, then on its back from env step 3."""
    action_dim = 2

    def __init__(self, task, seed, action_repeat=2):
        self.t = 0

    def _frame(self):
        return np.full((64, 64, 3), self.t, np.uint8)

    def reset(self):
        self.t = 0
        return self._frame()

    def torso_zz(self):
        return 0.9 if self.t < 3 else -1.0

    def step(self, a):
        self.t += 1
        return self._frame(), 1.0, self.t == 6


class NoTorsoEnv(TorsoEnv):
    torso_zz = None


@pytest.fixture(scope="module")
def tiny():
    cfg = Config.tiny()
    return cfg, wm_init(cfg, jax.random.PRNGKey(0), 2)


@pytest.fixture
def stub_policy(monkeypatch):
    monkeypatch.setattr(evaluate_mod, "act", lambda agent, f: jnp.zeros(f.shape[:-1] + (2,)))
    monkeypatch.setattr(evaluate_mod, "q_min", lambda agent, f, a: jnp.full(f.shape[:-1], agent))


def test_evaluate_records_torso_per_entry_and_per_episode_gaps(tiny, stub_policy):
    cfg, wm = tiny
    res = evaluate(cfg, "fake", wm, jnp.float32(2.0), seed=0, n_episodes=3, env_factory=TorsoEnv)
    for e in res.episodes:
        np.testing.assert_allclose(e[TORSO_KEY], [0.9, 0.9, 0.9, -1.0, -1.0, -1.0, -1.0])
        assert e[TORSO_KEY].shape == e["reward"].shape and e[TORSO_KEY].dtype == np.float32
    assert len(res.episode_gaps) == 3 and np.mean(res.episode_gaps) == pytest.approx(res.gap)
    assert flip_labels(res.episodes).tolist() == [True] * 3


def test_evaluate_without_torso_adds_no_key(tiny, stub_policy):
    cfg, wm = tiny
    res = evaluate(cfg, "fake", wm, jnp.float32(2.0), seed=0, n_episodes=1, env_factory=NoTorsoEnv)
    assert TORSO_KEY not in res.episodes[0] and flip_source(res.episodes[0]) == "reward"


@pytest.mark.sim
def test_pixel_dmc_torso_reads_upright_and_flipped_cheetah():
    from bcwm.envs.dmc import make_env
    env = make_env("cheetah_run", 0)
    env.reset()
    assert env.torso_zz() > 0.9
    physics = env._env.physics
    with physics.reset_context():
        physics.named.data.qpos["rooty"] = np.pi
    assert env.torso_zz() == pytest.approx(-1.0, abs=1e-6)
    with physics.reset_context():
        physics.named.data.qpos["rooty"] = -1.5     # reared vertical
    assert 0 < env.torso_zz() < ZZ_MAX
    cart = make_env("cartpole_swingup", 0)
    cart.reset()
    assert math.isnan(cart.torso_zz())
