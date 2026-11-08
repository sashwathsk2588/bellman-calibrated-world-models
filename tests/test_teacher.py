from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bcwm.config import Config
from bcwm.data.vd4rl import all_transitions, load_episodes
from bcwm.teacher.iql import (ENC_DEPTH, expectile_loss, init_teacher, q_loss_fn, td_target, teacher_feat,
                              teacher_q, teacher_q_from_feat, teacher_update, train_teacher, v_loss_fn)


def _eps(synthetic_dataset):
    return load_episodes(synthetic_dataset, 2, expected_len=None)


def _batch(cfg, n=None, seed=0):
    from bcwm.types import TransBatch
    n = n or cfg.teacher_batch
    rng = np.random.default_rng(seed)
    return TransBatch(
        image=jnp.asarray(rng.integers(0, 256, (n, 64, 64, 3 * cfg.frame_stack), dtype=np.uint8)),
        action=jnp.asarray(rng.uniform(-1, 1, (n, 2)), jnp.float32),
        reward=jnp.asarray(rng.normal(size=n), jnp.float32), discount=jnp.ones((n,), jnp.float32),
        next_image=jnp.asarray(rng.integers(0, 256, (n, 64, 64, 3 * cfg.frame_stack), dtype=np.uint8)),
    )


def test_teacher_update_runs_and_outputs_have_documented_shapes(synthetic_dataset):
    cfg = Config.tiny()
    eps = _eps(synthetic_dataset)
    batch = all_transitions(eps, cfg.frame_stack)
    batch = type(batch)(*(jnp.asarray(f[:cfg.teacher_batch]) for f in batch))
    state = init_teacher(cfg, jax.random.PRNGKey(0), action_dim=2)
    new_state, metrics = teacher_update(state, batch, jax.random.PRNGKey(1), cfg=cfg)
    assert all(np.isfinite(float(v)) for v in metrics.values())
    assert any(not np.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves(state.params.online),
                                                        jax.tree_util.tree_leaves(new_state.params.online)))


def test_teacher_update_folds_unfolded_stacks_on_device():
    """An unfolded [B, k, H, W, 3] batch (what train_teacher feeds) gives the same update as the host-folded
    [B, H, W, 3k] batch: bit-identical on CPU, and to float32 rounding on a GPU, where the two layouts compile to
    differently fused kernels whose summation order differs even at full matmul precision."""
    cfg = replace(Config.tiny(), frame_stack=3)
    folded = _batch(cfg, n=8)
    unfolded = folded._replace(**{f: jnp.moveaxis(getattr(folded, f).reshape(8, 64, 64, 3, 3), 3, 1)
                                  for f in ("image", "next_image")})
    assert unfolded.image.shape == (8, 3, 64, 64, 3)
    state = init_teacher(cfg, jax.random.PRNGKey(0), action_dim=2)
    s1, m1 = teacher_update(state, folded, jax.random.PRNGKey(1), cfg=cfg)
    s2, m2 = teacher_update(state, unfolded, jax.random.PRNGKey(1), cfg=cfg)
    exact = jax.default_backend() == "cpu"
    same = np.testing.assert_array_equal if exact else partial(np.testing.assert_allclose, rtol=1e-5, atol=1e-6)
    for a, b in zip(jax.tree_util.tree_leaves(s1.params), jax.tree_util.tree_leaves(s2.params)):
        same(a, b)
    assert m1.keys() == m2.keys()
    for k in m1:
        same(float(m1[k]), float(m2[k]))


def test_target_is_polyak_average_of_new_online():
    cfg = replace(Config.tiny(), teacher_tau=0.25)
    batch = _batch(cfg)
    state = init_teacher(cfg, jax.random.PRNGKey(0), action_dim=2)
    for k in state.params.target:  # target starts identical to online
        jax.tree_util.tree_map(np.testing.assert_array_equal, state.params.target[k], state.params.online[k])
    new_state, _ = teacher_update(state, batch, jax.random.PRNGKey(1), cfg=cfg)
    changed = False
    for k in state.params.target:
        expected = jax.tree_util.tree_map(
            lambda t, o: (1 - cfg.teacher_tau) * t + cfg.teacher_tau * o,
            state.params.target[k], new_state.params.online[k])
        jax.tree_util.tree_map(lambda e, a: np.testing.assert_allclose(a, e, atol=1e-6, rtol=1e-6),
                               expected, new_state.params.target[k])
        changed |= any(not np.array_equal(a, b) for a, b in zip(
            jax.tree_util.tree_leaves(state.params.target[k]),
            jax.tree_util.tree_leaves(new_state.params.target[k])))
    assert changed


def test_teacher_accessors_shapes(synthetic_dataset):
    cfg = Config.tiny()
    p = init_teacher(cfg, jax.random.PRNGKey(0), action_dim=2).params
    img = all_transitions(_eps(synthetic_dataset), cfg.frame_stack).image[:5]
    q = teacher_q(p, img, jnp.zeros((5, 2)))
    f = teacher_feat(p, img)
    assert q.shape == (5,) and q.dtype == jnp.float32
    assert f.ndim == 2 and f.shape[0] == 5 and f.dtype == jnp.float32


def test_teacher_feat_accepts_stacked_images():
    cfg = Config.tiny()
    assert cfg.frame_stack == 3
    p = init_teacher(cfg, jax.random.PRNGKey(0), action_dim=2).params
    img = np.random.default_rng(0).integers(0, 256, (4, 64, 64, 9), dtype=np.uint8)
    f = teacher_feat(p, img)
    assert f.shape == (4, 32 * ENC_DEPTH) and f.dtype == jnp.float32
    assert teacher_q(p, img, jnp.zeros((4, 2))).shape == (4,)


def test_teacher_q_from_feat_equals_teacher_q(synthetic_dataset):
    cfg = Config.tiny()
    p = init_teacher(cfg, jax.random.PRNGKey(3), action_dim=2).params
    img = all_transitions(_eps(synthetic_dataset), cfg.frame_stack).image[:6]
    a = jnp.asarray(np.random.default_rng(0).uniform(-1, 1, (6, 2)), jnp.float32)
    np.testing.assert_array_equal(np.asarray(teacher_q_from_feat(p, teacher_feat(p, img), a)),
                                  np.asarray(teacher_q(p, img, a)))


def test_td_target_formula():
    r = jnp.array([1.0, -2.0, 0.5])
    v = jnp.array([100.0, 50.0, -30.0])
    np.testing.assert_array_equal(td_target(r, jnp.zeros(3), v, 0.99), r)
    np.testing.assert_allclose(td_target(r, jnp.ones(3), v, 0.99), r + 0.99 * v, rtol=1e-6)
    np.testing.assert_allclose(td_target(r, jnp.array([1.0, 0.0, 1.0]), v, 0.9),
                               jnp.array([1.0 + 90.0, -2.0, 0.5 - 27.0]), rtol=1e-6)


def test_expectile_loss_hand_computed():
    diff = jnp.array([2.0, -1.0, 0.5, -3.0])
    # tau=0.7: positive diffs weighted 0.7, negative 0.3 -> mean(0.7*4, 0.3*1, 0.7*0.25, 0.3*9)
    expected = (0.7 * 4 + 0.3 * 1 + 0.7 * 0.25 + 0.3 * 9) / 4
    np.testing.assert_allclose(expectile_loss(diff, 0.7), expected, rtol=1e-6)
    np.testing.assert_allclose(expectile_loss(diff, 0.5), 0.5 * jnp.mean(diff ** 2), rtol=1e-6)


def _grad_keys(grads):
    """Per-top-level-key max |grad|."""
    return {k: max(float(jnp.abs(x).max()) for x in jax.tree_util.tree_leaves(v)) for k, v in grads.items()}


def test_v_and_q_losses_update_disjoint_networks():
    cfg = Config.tiny()
    batch = _batch(cfg)
    state = init_teacher(cfg, jax.random.PRNGKey(0), action_dim=2)
    online, target = state.params.online, state.params.target
    gv = jax.grad(lambda o: v_loss_fn(o, target, batch.image, batch.action, cfg)[0])(online)
    gq = jax.grad(lambda o: q_loss_fn(o, batch.reward, batch.image, batch.action)[0])(online)
    gv, gq = _grad_keys(gv), _grad_keys(gq)
    assert gv["v_enc"] > 0 and gv["v_head"] > 0
    assert gv["q_enc"] == gv["q_head_0"] == gv["q_head_1"] == 0
    assert gq["q_enc"] > 0 and gq["q_head_0"] > 0 and gq["q_head_1"] > 0
    assert gq["v_enc"] == gq["v_head"] == 0


def test_v_loss_regresses_toward_min_target_q():
    cfg = Config.tiny()
    batch = _batch(cfg)
    state = init_teacher(cfg, jax.random.PRNGKey(0), action_dim=2)
    online, target = state.params.online, state.params.target
    loss, v = v_loss_fn(online, target, batch.image, batch.action, cfg)
    from bcwm.teacher.iql import _NET, _TeacherNet
    qs = _NET.apply({"params": target}, batch.image, batch.action, method=_TeacherNet.q)
    np.testing.assert_allclose(loss, expectile_loss(qs.min(axis=0) - v, cfg.expectile), rtol=1e-5)
    # descending this loss (V networks only) pulls V toward the target and lowers the loss
    import optax
    tx = optax.adam(1e-2)
    opt, cur = tx.init(online), online
    for _ in range(30):
        g = jax.grad(lambda o: v_loss_fn(o, target, batch.image, batch.action, cfg)[0])(cur)
        upd, opt = tx.update(g, opt, cur)
        cur = optax.apply_updates(cur, upd)
    assert float(v_loss_fn(cur, target, batch.image, batch.action, cfg)[0]) < 0.5 * float(loss)


def test_train_teacher_raises_on_nonfinite_loss(synthetic_dataset):
    eps = _eps(synthetic_dataset)
    eps[0]["reward"] = eps[0]["reward"].copy()
    eps[0]["reward"][:] = np.nan
    cfg = replace(Config.tiny(), teacher_steps=3, teacher_batch=64)
    with pytest.raises(FloatingPointError):
        train_teacher(cfg, eps, jax.random.PRNGKey(0))


def test_q_fits_constant_reward_on_terminal_batch():
    """Terminal transitions (discount 0) must not bootstrap: with discount 0 everywhere and
    constant reward r, Q regresses to r, so Q must approach r on a trivial batch."""
    cfg = Config.tiny()
    rng = np.random.default_rng(0)
    from bcwm.types import TransBatch
    n = 16
    batch = TransBatch(
        image=jnp.asarray(rng.integers(0, 256, (n, 64, 64, 3 * cfg.frame_stack), dtype=np.uint8)),
        action=jnp.asarray(rng.uniform(-1, 1, (n, 2)), jnp.float32),
        reward=jnp.full((n,), 3.0), discount=jnp.zeros((n,)),
        next_image=jnp.asarray(rng.integers(0, 256, (n, 64, 64, 3 * cfg.frame_stack), dtype=np.uint8)),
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
    cfg = Config.tiny()
    p = train_teacher(cfg, eps, jax.random.PRNGKey(0))
    img = all_transitions(eps, cfg.frame_stack).image[:64]
    q_near = teacher_q(p, img, jnp.full((64, 2), 0.5))
    q_far = teacher_q(p, img, jnp.full((64, 2), -0.9))
    assert (q_near > q_far).mean() > 0.8


@pytest.mark.slow
def test_teacher_ranking_is_robust_with_more_steps(synthetic_dataset):
    """The 20-step tiny run above is seed-sensitive (some seeds sit near 0.6); with 200 steps
    the ranking is reliable, so this guards against the learning signal silently breaking."""
    eps = _eps(synthetic_dataset)
    cfg = replace(Config.tiny(), teacher_steps=200)
    img = all_transitions(eps, cfg.frame_stack).image[:64]
    for seed in (1, 2):
        p = train_teacher(cfg, eps, jax.random.PRNGKey(seed))
        q_near = teacher_q(p, img, jnp.full((64, 2), 0.5))
        q_far = teacher_q(p, img, jnp.full((64, 2), -0.9))
        assert (q_near > q_far).mean() > 0.95
