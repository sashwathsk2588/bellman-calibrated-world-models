import numpy as np
import pytest

from bcwm.envs.dmc import make_env, normalized_score


def test_normalized_score_divides_by_ten():
    assert normalized_score(734.0) == pytest.approx(73.4)


@pytest.mark.sim
def test_reset_returns_64x64_uint8():
    env = make_env("walker_walk", seed=0)
    obs = env.reset()
    assert obs.shape == (64, 64, 3)
    assert obs.dtype == np.uint8
    assert env.action_dim == 6


@pytest.mark.sim
def test_zero_action_episode_is_500_agent_steps():
    env = make_env("cheetah_run", seed=0)
    env.reset()
    zero = np.zeros(env.action_dim, np.float32)
    for i in range(500):
        obs, reward, done = env.step(zero)
        assert obs.shape == (64, 64, 3) and obs.dtype == np.uint8
        assert isinstance(reward, float)
        assert done == (i == 499)


@pytest.mark.sim
def test_same_seed_same_actions_same_return():
    def rollout(seed):
        env = make_env("walker_walk", seed=seed)
        env.reset()
        rng = np.random.default_rng(7)
        total = 0.0
        for _ in range(30):
            _, r, _ = env.step(rng.uniform(-1, 1, env.action_dim))
            total += r
        return total

    assert rollout(3) == rollout(3)
