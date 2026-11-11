from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bcwm.config import Config
from bcwm.data.vd4rl import load_episodes, sample_sequences
from bcwm.types import RSSMState, SeqBatch
from bcwm.world_model.rssm import (agent_feat, decode, feat, img_step, obs_step, observe, q_head, reward_head,
                                   wm_init, wm_loss)
from bcwm.world_model.train import train_world_model

ACTION_DIM = 2


def _eps(synthetic_dataset):
    return load_episodes(synthetic_dataset, 2, expected_len=None)


def _batch(cfg, seed=0):
    eps_rng = np.random.default_rng(seed)
    B, T = cfg.wm_batch, cfg.seq_len
    action = eps_rng.uniform(-1, 1, (B, T, ACTION_DIM)).astype(np.float32)
    is_first = np.zeros((B, T), bool)
    is_first[:, 0] = True
    return SeqBatch(
        image=eps_rng.integers(0, 256, (B, T, 64, 64, 3), dtype=np.uint8), action=action,
        reward=-np.sum((action - 0.5) ** 2, axis=-1).astype(np.float32),
        discount=np.ones((B, T), np.float32), is_first=is_first, is_last=np.zeros((B, T), bool))


@pytest.fixture(scope="module")
def cfg():
    return Config.tiny()


@pytest.fixture(scope="module")
def params(cfg):
    return wm_init(cfg, jax.random.PRNGKey(0), ACTION_DIM)


def test_observe_shapes_and_feat_dim(cfg, params):
    batch = _batch(cfg)
    post, prior = jax.jit(observe)(params, batch, jax.random.PRNGKey(1))
    B, T = cfg.wm_batch, cfg.seq_len
    for s in (post, prior):
        assert s.deter.shape == (B, T, cfg.deter)
        assert s.logits.shape == (B, T, cfg.stoch, cfg.classes)
        assert s.stoch.shape == (B, T, cfg.stoch, cfg.classes)
    f = feat(post)
    assert f.shape == (B, T, cfg.deter + cfg.stoch * cfg.classes)
    # straight-through samples are one-hot per stochastic variable in the forward pass
    np.testing.assert_allclose(np.asarray(post.stoch.sum(-1)), 1.0, atol=1e-5)
    assert reward_head(params, f).shape == (B, T)
    assert decode(params, f[:1, :2]).shape == (1, 2, 64, 64, 3)
    assert q_head(params, f, jnp.asarray(batch.action)).shape == (B, T)


def test_is_first_resets_state(cfg, params):
    """With is_first[:, 3], the data before t=3 must not influence states at t >= 3."""
    batch = _batch(cfg, seed=0)
    first = batch.is_first.copy()
    first[:, 3] = True
    a = batch._replace(is_first=first)
    other = _batch(cfg, seed=7)
    # different history before t=3, identical from t=3 on
    b = SeqBatch(*(np.concatenate([o[:, :3], x[:, 3:]], axis=1) for o, x in zip(other, a)))
    b = b._replace(is_first=first)
    key = jax.random.PRNGKey(2)
    post_a, prior_a = jax.jit(observe)(params, a, key)
    post_b, prior_b = jax.jit(observe)(params, b, key)
    for sa, sb in ((post_a, post_b), (prior_a, prior_b)):
        for x, y in zip(sa, sb):
            np.testing.assert_array_equal(np.asarray(x[:, 3:]), np.asarray(y[:, 3:]))
    # and the pre-reset segments really differ (the check above is not vacuous)
    assert not np.array_equal(np.asarray(post_a.deter[:, 1:3]), np.asarray(post_b.deter[:, 1:3]))


def test_state_at_reset_equals_fresh_start(cfg, params):
    """The state at a reset step equals the state of a sequence that starts there."""
    batch = _batch(cfg)
    first = batch.is_first.copy()
    first[:, 3] = True
    full = batch._replace(is_first=first)
    sub = SeqBatch(*(x[:, 3:] for x in full))
    key = jax.random.PRNGKey(3)
    post_full, prior_full = jax.jit(observe)(params, full, key)
    post_sub, prior_sub = jax.jit(observe)(params, sub, key)
    for x, y in ((post_full.deter, post_sub.deter), (post_full.logits, post_sub.logits),
                 (prior_full.deter, prior_sub.deter), (prior_full.logits, prior_sub.logits)):
        np.testing.assert_allclose(np.asarray(x[:, 3]), np.asarray(y[:, 0]), atol=1e-6)


def test_img_step_deterministic_for_fixed_key(cfg, params):
    post, _ = jax.jit(observe)(params, _batch(cfg), jax.random.PRNGKey(1))
    state = jax.tree_util.tree_map(lambda x: x[:, 4], post)
    action = jnp.asarray(_batch(cfg).action[:, 5])
    step = jax.jit(img_step)
    s1 = step(params, state, action, jax.random.PRNGKey(9))
    s2 = step(params, state, action, jax.random.PRNGKey(9))
    s3 = step(params, state, action, jax.random.PRNGKey(10))
    for x, y in zip(s1, s2):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    np.testing.assert_array_equal(np.asarray(s1.deter), np.asarray(s3.deter))  # key only affects the sample
    assert not np.array_equal(np.asarray(s1.stoch), np.asarray(s3.stoch))


def test_wm_loss_is_finite_and_differentiable(cfg, params):
    batch = _batch(cfg)
    (loss, metrics), grads = jax.jit(jax.value_and_grad(wm_loss, has_aux=True))(
        params, batch, jax.random.PRNGKey(4))
    assert np.isfinite(float(loss))
    assert all(np.isfinite(float(v)) for v in metrics.values())
    assert all(np.all(np.isfinite(g)) for g in jax.tree_util.tree_leaves(grads))
    assert float(sum(jnp.abs(g).sum() for g in jax.tree_util.tree_leaves(grads))) > 0


def test_loss_components_follow_the_formula(cfg, params):
    """loss = w_image * image + w_reward * reward + balanced, free-bit-clipped KL."""
    batch = _batch(cfg)
    key = jax.random.PRNGKey(4)
    loss, m = jax.jit(wm_loss)(params, batch, key)
    kl_lhs, kl_rhs = float(m["kl_prior_loss"]), float(m["kl_post_loss"])
    assert kl_lhs >= cfg.kl_free and kl_rhs >= cfg.kl_free  # each term clipped below at kl_free
    expected = (cfg.w_image * float(m["image_sse"]) + cfg.w_reward * float(m["reward_mse"])
                + cfg.kl_balance * kl_lhs + (1 - cfg.kl_balance) * kl_rhs)
    np.testing.assert_allclose(float(loss), expected, rtol=1e-5)


def test_kl_terms_clip_at_kl_free(cfg):
    """With kl_free huge, both KL terms equal the clip value and contribute exactly zero gradient."""
    big = wm_init(replace(cfg, kl_free=1e6, w_image=0.0, w_reward=0.0), jax.random.PRNGKey(0), ACTION_DIM)
    batch = _batch(cfg)
    (loss, m), grads = jax.jit(jax.value_and_grad(wm_loss, has_aux=True))(big, batch, jax.random.PRNGKey(4))
    np.testing.assert_allclose(float(m["kl_prior_loss"]), 1e6)
    np.testing.assert_allclose(float(m["kl_post_loss"]), 1e6)
    # image and reward terms are off, so a clipped KL leaves nothing to differentiate
    assert all(float(jnp.abs(g).max()) == 0.0 for g in jax.tree_util.tree_leaves(grads))
    # non-vacuous: the same loss with the clip removed has gradient
    free0 = big.replace(cfg=replace(big.cfg, kl_free=0.0))
    g0 = jax.jit(jax.grad(lambda p: wm_loss(p, batch, jax.random.PRNGKey(4))[0]))(free0)
    assert any(float(jnp.abs(g).max()) > 0.0 for g in jax.tree_util.tree_leaves(g0))


def _prior_head_grads(cfg, params, kl_balance):
    """Gradient of the KL-only loss wrt the prior head, for a given balance."""
    p = params.replace(cfg=replace(cfg, kl_balance=kl_balance, kl_free=0.0, w_image=0.0, w_reward=0.0))
    grads = jax.jit(jax.grad(lambda q: wm_loss(q, _batch(cfg), jax.random.PRNGKey(4))[0]))(p)
    return [g for k in ("prior_hid", "prior_norm", "prior_out") for g in jax.tree_util.tree_leaves(grads.net[k])]


def test_post_kl_term_does_not_train_the_prior(cfg, params):
    """KL(post || sg(prior)) must give the prior head exactly zero gradient; KL(sg(post) || prior) trains it."""
    only_post_term = _prior_head_grads(cfg, params, kl_balance=0.0)
    assert only_post_term and all(float(jnp.abs(g).max()) == 0.0 for g in only_post_term)
    only_prior_term = _prior_head_grads(cfg, params, kl_balance=1.0)
    assert any(float(jnp.abs(g).max()) > 0.0 for g in only_prior_term)


def test_straight_through_gradient_reaches_posterior_head(cfg, params):
    """A downstream head's gradient must flow through the sampled latent into the posterior logits.
    One step only, so the straight-through sample is the sole path from post_out to the output."""
    batch = SeqBatch(*(x[:, :1] for x in _batch(cfg)))

    def head_out(net):
        p = params.replace(net=net)
        post, _ = observe(p, batch, jax.random.PRNGKey(6))
        return reward_head(p, feat(post)).sum()

    grads = jax.jit(jax.grad(head_out))(params.net)
    for name in ("post_out", "post_hid"):
        assert any(float(jnp.abs(g).max()) > 0.0 for g in jax.tree_util.tree_leaves(grads[name])), name


def test_action_and_image_alignment(cfg, params):
    """Posterior at t is built from action[t] and image[t]: action[k] reaches deter[k] (not earlier),
    image[k] reaches the posterior logits at k and the deter only from k + 1 on."""
    k = 4
    batch = _batch(cfg)
    obs = jax.jit(observe)
    key = jax.random.PRNGKey(8)
    base, _ = obs(params, batch, key)

    action = batch.action.copy()
    action[:, k] += 1.0
    pert, _ = obs(params, batch._replace(action=action), key)
    np.testing.assert_array_equal(np.asarray(pert.deter[:, :k]), np.asarray(base.deter[:, :k]))
    assert not np.allclose(np.asarray(pert.deter[:, k]), np.asarray(base.deter[:, k]))

    image = batch.image.copy()
    image[:, k] = 255 - image[:, k]
    pert, _ = obs(params, batch._replace(image=image), key)
    np.testing.assert_array_equal(np.asarray(pert.deter[:, :k + 1]), np.asarray(base.deter[:, :k + 1]))
    np.testing.assert_array_equal(np.asarray(pert.logits[:, :k]), np.asarray(base.logits[:, :k]))
    assert not np.allclose(np.asarray(pert.logits[:, k]), np.asarray(base.logits[:, k]))
    assert not np.allclose(np.asarray(pert.deter[:, k + 1]), np.asarray(base.deter[:, k + 1]))


def test_rank_fn_hook_adds_constant_with_weight_w_rank(cfg, params):
    batch = _batch(cfg)
    key = jax.random.PRNGKey(5)
    seen = {}

    def rank_fn(p, post_feat, b, k):
        seen["shape"] = post_feat.shape
        return jnp.float32(3.0)

    base, _ = jax.jit(wm_loss)(params, batch, key)
    with_rank, m = jax.jit(lambda p, b, k: wm_loss(p, b, k, rank_fn))(params, batch, key)
    assert seen["shape"] == (cfg.wm_batch, cfg.seq_len, cfg.deter + cfg.stoch * cfg.classes)
    np.testing.assert_allclose(float(with_rank - base), cfg.w_rank * 3.0, rtol=1e-5)
    assert float(m["rank"]) == 3.0
    # w_rank actually scales the term
    p2 = wm_init(replace(cfg, w_rank=2.5), jax.random.PRNGKey(0), ACTION_DIM)
    base2, _ = jax.jit(wm_loss)(p2, batch, key)
    with2, _ = jax.jit(lambda p, b, k: wm_loss(p, b, k, rank_fn))(p2, batch, key)
    np.testing.assert_allclose(float(with2 - base2), 2.5 * 3.0, rtol=1e-5)


def test_rank_fn_gradient_reaches_world_model_params(cfg, params):
    """A rank term that reads post_feat must backpropagate into the encoder/RSSM."""
    batch = _batch(cfg)

    def rank_fn(p, post_feat, b, k):
        return post_feat.mean()

    g_with = jax.jit(jax.grad(lambda p: wm_loss(p, batch, jax.random.PRNGKey(5), rank_fn)[0]))(params)
    g_without = jax.jit(jax.grad(lambda p: wm_loss(p, batch, jax.random.PRNGKey(5))[0]))(params)
    diff = jax.tree_util.tree_map(lambda a, b: jnp.abs(a - b).sum(), g_with, g_without)
    assert float(sum(jax.tree_util.tree_leaves(diff))) > 0


def test_q_head_is_untouched_by_base_loss(cfg, params):
    batch = _batch(cfg)
    grads = jax.jit(jax.grad(lambda p: wm_loss(p, batch, jax.random.PRNGKey(4))[0]))(params)
    q_grads = [g for path, g in jax.tree_util.tree_leaves_with_path(grads.net)
               if "q_mlp" in jax.tree_util.keystr(path)]
    assert q_grads and all(float(jnp.abs(g).sum()) == 0.0 for g in q_grads)


def test_train_world_model_accepts_rank_fn(synthetic_dataset):
    cfg = replace(Config.tiny(), wm_steps=2)
    calls = []

    def rank_fn(p, post_feat, b, k):
        calls.append(post_feat.shape)  # runs at trace time under jit
        return jnp.float32(1.0)

    p = train_world_model(cfg, _eps(synthetic_dataset), jax.random.PRNGKey(0), rank_fn=rank_fn)
    assert calls and calls[0] == (cfg.wm_batch, cfg.seq_len, cfg.deter + cfg.stoch * cfg.classes)
    assert p.cfg == cfg


@pytest.mark.slow
def test_training_halves_reward_mse(synthetic_dataset):
    cfg = replace(Config.tiny(), wm_steps=200)
    eps = _eps(synthetic_dataset)
    probe = sample_sequences(eps, cfg.wm_batch, cfg.seq_len, np.random.default_rng(99))
    p0 = wm_init(cfg, jax.random.PRNGKey(0), ACTION_DIM)
    loss_fn = jax.jit(wm_loss)
    before = float(loss_fn(p0, probe, jax.random.PRNGKey(1))[1]["reward_mse"])
    trained = train_world_model(cfg, eps, jax.random.PRNGKey(0))
    after = float(loss_fn(trained, probe, jax.random.PRNGKey(1))[1]["reward_mse"])
    assert after <= 0.5 * before, (before, after)
    # beyond fitting the mean: the model must use the action to predict reward
    var = float(np.var(probe.reward))
    assert after < var, (after, var)


def test_obs_step_iterated_reproduces_observe(cfg, params):
    """Iterating `obs_step` with the per-step keys `observe` derives gives the same posterior and prior."""
    batch = _batch(cfg)
    B, T = cfg.wm_batch, cfg.seq_len
    key = jax.random.PRNGKey(5)
    post_ref, prior_ref = jax.jit(observe)(params, batch, key)
    step = jax.jit(obs_step)
    state = RSSMState(jnp.zeros((B, cfg.deter)), jnp.zeros((B, cfg.stoch, cfg.classes)),
                      jnp.zeros((B, cfg.stoch, cfg.classes)))
    prev_action = jnp.zeros((B, ACTION_DIM))
    posts, priors = [], []
    for t, k in enumerate(jax.random.split(key, T)):  # observe's scan uses split(key, T)
        if t > 0:  # is_first only at t = 0: the zero state / zero action stand in for the reset
            state, prev_action = posts[-1], jnp.asarray(batch.action[:, t])
        post, prior = step(params, state, prev_action, batch.image[:, t], k)
        posts.append(post)
        priors.append(prior)
    for ref, got in ((post_ref, posts), (prior_ref, priors)):
        for name in RSSMState._fields:
            x = np.stack([np.asarray(getattr(s, name)) for s in got], axis=1)
            np.testing.assert_allclose(x, np.asarray(getattr(ref, name)), atol=1e-4, err_msg=name)


def test_agent_feat_is_deter_plus_class_probabilities_and_ignores_the_sample(cfg, params):
    """The agent's input: `deter` and the softmax of the logits, never the sampled one-hot code. Two filtering
    steps that differ only in the sampling key give different `feat` but the same `agent_feat`."""
    batch = _batch(cfg)
    B = cfg.wm_batch
    zero = RSSMState(jnp.zeros((B, cfg.deter)), jnp.zeros((B, cfg.stoch, cfg.classes)),
                     jnp.zeros((B, cfg.stoch, cfg.classes)))
    a0 = jnp.zeros((B, ACTION_DIM))
    p1, _ = obs_step(params, zero, a0, batch.image[:, 0], jax.random.PRNGKey(1))
    p2, _ = obs_step(params, zero, a0, batch.image[:, 0], jax.random.PRNGKey(2))
    f = np.asarray(agent_feat(p1))
    assert f.shape == (B, cfg.deter + cfg.stoch * cfg.classes) == np.asarray(feat(p1)).shape
    np.testing.assert_allclose(f[:, :cfg.deter], np.asarray(p1.deter))
    probs = np.asarray(jax.nn.softmax(p1.logits, -1)).reshape(B, -1)
    np.testing.assert_allclose(f[:, cfg.deter:], probs, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(f, np.asarray(agent_feat(p2)))
    assert not np.array_equal(np.asarray(feat(p1)), np.asarray(feat(p2)))  # the sample does differ
