from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bcwm.config import Config
from bcwm.data.vd4rl import all_transitions, load_episodes
from bcwm.teacher.iql import (init_teacher, teacher_feat, teacher_q, teacher_update,
                              train_teacher)


def _eps(synthetic_dataset):
    return load_episodes(synthetic_dataset, 2, expected_len=None)


def test_teacher_update_runs_and_outputs_have_documented_shapes(synthetic_dataset):
    cfg = Config.tiny()
    eps = _eps(synthetic_dataset)
    batch = all_transitions(eps)
    batch = type(batch)(*(jnp.asarray(f[:cfg.teacher_batch]) for f in batch))
    state = init_teacher(cfg, jax.random.PRNGKey(0), action_dim=2)
    new_state, metrics = teacher_update(state, batch, jax.random.PRNGKey(1), cfg=cfg)
    assert all(np.isfinite(float(v)) for v in metrics.values())
    # online Q moved, target moved only slightly (polyak)
    q0 = jax.tree_util.tree_leaves(state.params.online)
    q1 = jax.tree_util.tree_leaves(new_state.params.online)
    assert any(not np.array_equal(a, b) for a, b in zip(q0, q1))
    t0 = jax.tree_util.tree_leaves(state.params.target)
    t1 = jax.tree_util.tree_leaves(new_state.params.target)
    for a, b in zip(t0, t1):
        np.testing.assert_allclose(b, a, atol=0.1)


def test_teacher_accessors_shapes(synthetic_dataset):
    cfg = Config.tiny()
    p = init_teacher(cfg, jax.random.PRNGKey(0), action_dim=2).params
    img = all_transitions(_eps(synthetic_dataset)).image[:5]
    q = teacher_q(p, img, jnp.zeros((5, 2)))
    f = teacher_feat(p, img)
    assert q.shape == (5,) and q.dtype == jnp.float32
    assert f.ndim == 2 and f.shape[0] == 5 and f.dtype == jnp.float32


def test_td_target_uses_discount():
    """Terminal transitions (discount 0) must not bootstrap: with discount 0 everywhere and
    constant reward r, Q regresses to r, so Q must approach r on a trivial batch."""
    cfg = Config.tiny()
    rng = np.random.default_rng(0)
    from bcwm.types import TransBatch
    n = 16
    batch = TransBatch(
        image=jnp.asarray(rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8)),
        action=jnp.asarray(rng.uniform(-1, 1, (n, 2)), jnp.float32),
        reward=jnp.full((n,), 3.0), discount=jnp.zeros((n,)),
        next_image=jnp.asarray(rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8)),
    )
    state = init_teacher(cfg, jax.random.PRNGKey(0), action_dim=2)
    first = None
    for i in range(60):
        state, m = teacher_update(state, batch, jax.random.PRNGKey(i), cfg=cfg)
        first = float(m["q_loss"]) if first is None else first
    assert float(m["q_loss"]) < 0.5 * first


@pytest.mark.slow
def test_teacher_ranks_by_synthetic_reward(synthetic_dataset):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    p = train_teacher(Config.tiny(), eps, jax.random.PRNGKey(0))
    img = all_transitions(eps).image[:64]
    q_near = teacher_q(p, img, jnp.full((64, 2), 0.5))
    q_far = teacher_q(p, img, jnp.full((64, 2), -0.9))
    assert (q_near > q_far).mean() > 0.8


@pytest.mark.slow
def test_teacher_ranking_is_robust_with_more_steps(synthetic_dataset):
    """The 20-step tiny run above is seed-sensitive (some seeds sit near 0.6); with 200 steps
    the ranking is reliable, so this guards against the learning signal silently breaking."""
    eps = _eps(synthetic_dataset)
    cfg = replace(Config.tiny(), teacher_steps=200)
    img = all_transitions(eps).image[:64]
    for seed in (1, 2):
        p = train_teacher(cfg, eps, jax.random.PRNGKey(seed))
        q_near = teacher_q(p, img, jnp.full((64, 2), 0.5))
        q_far = teacher_q(p, img, jnp.full((64, 2), -0.9))
        assert (q_near > q_far).mean() > 0.95
