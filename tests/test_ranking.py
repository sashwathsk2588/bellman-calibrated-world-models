from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bcwm.config import Config
from bcwm.data.vd4rl import all_transitions, load_episodes
from bcwm.support.knn import KnnSupport
from bcwm.teacher.iql import init_teacher, teacher_feat
from bcwm.types import SeqBatch
from bcwm.world_model import ranking
from bcwm.world_model.ranking import (fit_teacher_support, make_rank_fn, pairwise_rank_loss,
                                      sample_candidates)
from bcwm.world_model.rssm import feat, observe, wm_init, wm_loss
from bcwm.world_model.train import train_world_model

ACTION_DIM = 2


def _eps(synthetic_dataset):
    return load_episodes(synthetic_dataset, 2, expected_len=None)


def _batch(cfg, seed=0):
    rng = np.random.default_rng(seed)
    B, T = cfg.wm_batch, cfg.seq_len
    action = rng.uniform(-1, 1, (B, T, ACTION_DIM)).astype(np.float32)
    is_first = np.zeros((B, T), bool)
    is_first[:, 0] = True
    return SeqBatch(
        image=rng.integers(0, 256, (B, T, 64, 64, 3), dtype=np.uint8), action=action,
        reward=-np.sum((action - 0.5) ** 2, axis=-1).astype(np.float32),
        discount=np.ones((B, T), np.float32), is_first=is_first, is_last=np.zeros((B, T), bool))


@pytest.fixture(scope="module")
def cfg():
    return Config.tiny()


@pytest.fixture(scope="module")
def teacher(cfg):
    return init_teacher(cfg, jax.random.PRNGKey(10), ACTION_DIM).params


@pytest.fixture(scope="module")
def wm(cfg):
    return wm_init(cfg, jax.random.PRNGKey(0), ACTION_DIM)


@pytest.fixture(scope="module")
def support(cfg, teacher):
    """Support over teacher keys of one synthetic batch (every key has the right width)."""
    b = _batch(cfg, seed=3)
    img = jnp.asarray(b.image.reshape(-1, 64, 64, 3))
    keys = np.concatenate([np.asarray(teacher_feat(teacher, img)), b.action.reshape(-1, ACTION_DIM)], -1)
    return KnnSupport.fit(keys[::2], keys[1::2], cfg.pca_dim, cfg.knn_k, cfg.quantile)


# ---- pairwise_rank_loss -------------------------------------------------------------------------

def test_rank_loss_low_when_orders_agree():
    q_t = jnp.array([[3., 2., 1.]])
    m = jnp.ones((1, 3), bool)
    assert pairwise_rank_loss(q_t * 10, q_t, m, 0., 1.) < 1e-3


def test_rank_loss_high_when_orders_disagree():
    q_t = jnp.array([[3., 2., 1.]])
    m = jnp.ones((1, 3), bool)
    assert pairwise_rank_loss(-q_t * 10, q_t, m, 0., 1.) > 10.0


def test_rank_loss_masks_unsupported():
    q_t = jnp.array([[3., 2., 1.]])
    q_w = jnp.array([[1., 2., 3.]])
    m = jnp.array([[True, False, False]])
    assert pairwise_rank_loss(q_w, q_t, m, 0., 1.) == 0.


def test_rank_loss_value_matches_hand_computation():
    # teacher order 0 > 1 > 2; supported {0, 2} only -> the single pair (0, 2)
    q_t = jnp.array([[3., 2., 1.]])
    q_w = jnp.array([[0.5, 9., -0.5]])
    m = jnp.array([[True, False, True]])
    expected = np.log1p(np.exp(-(0.5 - -0.5) / 2.0))
    np.testing.assert_allclose(float(pairwise_rank_loss(q_w, q_t, m, 0., 2.)), expected, rtol=1e-6)


def test_rank_loss_margin_excludes_close_pairs():
    q_t = jnp.array([[1.0, 0.9, 0.0]])
    q_w = jnp.array([[0.0, 5.0, 0.0]])  # the (0, 1) pair is discordant; (0, 2), (1, 2) are not
    m = jnp.ones((1, 3), bool)
    with_close = float(pairwise_rank_loss(q_w, q_t, m, 0.0, 1.0))
    without = float(pairwise_rank_loss(q_w, q_t, m, 0.5, 1.0))  # (0, 1) gap 0.1 <= margin: dropped
    assert with_close > without
    # remaining pairs: (0, 2) wm diff 0 -> log 2; (1, 2) wm diff 5 -> softplus(-5)
    expected = (np.log(2.0) + np.log1p(np.exp(-5.0))) / 2.0
    np.testing.assert_allclose(without, expected, rtol=1e-6)


def test_rank_loss_ties_are_not_pairs():
    q_t = jnp.array([[1., 1., 1.]])
    assert pairwise_rank_loss(jnp.array([[0., 1., 2.]]), q_t, jnp.ones((1, 3), bool), 0., 1.) == 0.


def test_rank_loss_is_mean_over_valid_pairs_across_batch():
    q_t = jnp.array([[2., 1.], [2., 1.]])
    q_w = jnp.array([[1., 0.], [0., 1.]])
    m = jnp.array([[True, True], [True, True]])
    expected = (np.log1p(np.exp(-1.0)) + np.log1p(np.exp(1.0))) / 2.0
    np.testing.assert_allclose(float(pairwise_rank_loss(q_w, q_t, m, 0., 1.)), expected, rtol=1e-6)


def _discordant(q_w, q_t):
    d_t = q_t[:, :, None] - q_t[:, None, :]
    d_w = q_w[:, :, None] - q_w[:, None, :]
    return int(jnp.sum((d_t > 0) & (d_w < 0)))


def test_gradient_moves_toward_teacher_order():
    """One SGD step on a linear q_w reduces the number of discordant pairs."""
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((4, 6, 5)), jnp.float32)
    q_t = x @ jnp.asarray(rng.standard_normal(5), jnp.float32)
    m = jnp.ones((4, 6), bool)
    w = -jnp.asarray(np.random.default_rng(1).standard_normal(5), jnp.float32)  # a poor start
    loss = lambda w_: pairwise_rank_loss(x @ w_, q_t, m, 0., 1.)
    before = _discordant(x @ w, q_t)
    assert before > 0
    w2 = w - 0.5 * jax.grad(loss)(w)
    assert loss(w2) < loss(w)
    assert _discordant(x @ w2, q_t) < before


def test_no_valid_pairs_gives_zero_loss_and_zero_gradient():
    q_t = jnp.array([[3., 2., 1.]])
    m = jnp.zeros((1, 3), bool)
    g = jax.grad(lambda q: pairwise_rank_loss(q, q_t, m, 0., 1.))(jnp.array([[1., 2., 3.]]))
    assert float(jnp.abs(g).max()) == 0.0


# ---- sample_candidates --------------------------------------------------------------------------

def test_candidates_index0_is_logged():
    a = jnp.asarray(np.random.default_rng(0).uniform(-1, 1, (5, 3)), jnp.float32)
    c = sample_candidates(a, 8, 0.3, jax.random.PRNGKey(0))
    assert c.shape == (5, 9, 3)
    np.testing.assert_array_equal(np.asarray(c[:, 0]), np.asarray(a))
    assert not np.array_equal(np.asarray(c[:, 1]), np.asarray(a))  # perturbed, not copies


def test_candidates_are_clipped_and_logged_action_is_not_perturbed_at_the_edge():
    a = jnp.ones((64, 2))
    c = sample_candidates(a, 4, 5.0, jax.random.PRNGKey(1))
    assert float(c.max()) <= 1.0 and float(c.min()) >= -1.0
    np.testing.assert_array_equal(np.asarray(c[:, 0]), np.asarray(a))
    assert float(c[:, 1:].min()) < 1.0  # large sigma really moves them


def test_candidate_noise_scale_matches_sigma():
    a = jnp.zeros((4000, 1))
    c = sample_candidates(a, 4, 0.2, jax.random.PRNGKey(2))
    np.testing.assert_allclose(float(c[:, 1:].std()), 0.2, rtol=0.05)


# ---- alignment ---------------------------------------------------------------------------------

def test_alignment_logged_action_for_state_t_is_action_t_plus_1(cfg, wm, teacher, monkeypatch):
    """Pins the Dreamer convention: the action taken at image[t] is action[t+1]. Spies on every
    consumer of (state, candidate) and checks each sees the t-th state with candidate 0 = action[t+1]."""
    batch = _batch(cfg)
    B, T = cfg.wm_batch, cfg.seq_len
    N = cfg.n_candidates + 1
    assert not np.array_equal(batch.action[:, 1:], batch.action[:, :-1])  # shift matters
    seen = {}

    def spy_q(p, f, action):
        seen["q_feat"], seen["q_action"] = np.asarray(f), np.asarray(action)
        return jnp.zeros(f.shape[0])

    def spy_feat(p, image):  # three identifying pixels per image, so the Q input can be traced back
        seen["feat_image"] = np.asarray(image)
        return jnp.asarray(image.reshape(image.shape[0], -1)[:, :3], jnp.float32)

    class SpySupport:
        def in_support(self, x):
            seen["key"] = np.asarray(x)
            return jnp.ones(x.shape[0], bool)

    def spy_qhead(p, f, a):
        seen["wm_feat"], seen["wm_action"] = np.asarray(f), np.asarray(a)
        return jnp.zeros(f.shape[:-1])

    monkeypatch.setattr(ranking, "teacher_q_from_feat", spy_q)
    monkeypatch.setattr(ranking, "teacher_feat", spy_feat)
    monkeypatch.setattr(ranking, "q_head", spy_qhead)
    post, _ = observe(wm, batch, jax.random.PRNGKey(1))
    f = feat(post)
    make_rank_fn(teacher, SpySupport(), cfg)(wm, f, batch, jax.random.PRNGKey(2))

    logged = batch.action[:, 1:]  # [B, T-1, A]
    cand = seen["q_action"].reshape(B, T - 1, N, ACTION_DIM)
    np.testing.assert_array_equal(cand[:, :, 0], logged)
    np.testing.assert_array_equal(seen["wm_action"].reshape(B, T - 1, N, ACTION_DIM), cand)
    np.testing.assert_array_equal(seen["key"].reshape(B, T - 1, N, -1)[..., 3:], cand)  # support key tail
    # the state side: image[t], t = 0..T-2, and posterior feat at t (last step dropped)
    imgs = batch.image[:, :-1]
    np.testing.assert_array_equal(seen["feat_image"].reshape(B, T - 1, 64, 64, 3), imgs)
    # the teacher Q reuses the state features (no re-encoding per candidate): candidate k of state t
    # gets the features of image[t]
    img_feat = imgs.reshape(B, T - 1, -1)[..., :3].astype(np.float32)
    for k in range(N):
        np.testing.assert_array_equal(seen["q_feat"].reshape(B, T - 1, N, 3)[:, :, k], img_feat)
    np.testing.assert_allclose(seen["wm_feat"].reshape(B, T - 1, N, -1)[:, :, 5], np.asarray(f[:, :-1]))


# ---- fit_teacher_support ------------------------------------------------------------------------

def test_fit_teacher_support_uses_teacher_features_of_transitions(cfg, teacher, synthetic_dataset):
    eps = _eps(synthetic_dataset)
    train, held = eps[:5], eps[5:]
    sup = fit_teacher_support(teacher, train, held, cfg)
    tb = all_transitions(train)
    f_dim = teacher_feat(teacher, jnp.asarray(tb.image[:2])).shape[-1]
    assert isinstance(sup, KnnSupport)
    assert sup.train_proj.shape[0] == len(tb.action)
    assert sup.mean.shape == (f_dim + ACTION_DIM,)
    assert sup.train_proj.shape[1] == cfg.pca_dim
    # C2: the action columns carry the balanced weight sqrt(F / A); the feature columns are unweighted
    np.testing.assert_allclose(np.asarray(sup.scale[-ACTION_DIM:]), np.sqrt(f_dim / ACTION_DIM), rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(sup.scale[:-ACTION_DIM]), 1.0)
    unweighted = fit_teacher_support(teacher, train, held, replace(cfg, support_action_weight=1.0))
    np.testing.assert_array_equal(np.asarray(unweighted.scale), 1.0)
    # a train key is in support of itself
    key = jnp.concatenate([teacher_feat(teacher, jnp.asarray(tb.image[:8])), jnp.asarray(tb.action[:8])], -1)
    assert bool(sup.in_support(key).all())


def test_fit_teacher_support_is_independent_of_feature_chunk_size(cfg, teacher, synthetic_dataset):
    eps = _eps(synthetic_dataset)
    a = fit_teacher_support(teacher, eps[:5], eps[5:], cfg, chunk=7)  # 7 does not divide 100
    b = fit_teacher_support(teacher, eps[:5], eps[5:], cfg, chunk=4096)
    np.testing.assert_allclose(np.asarray(a.mean), np.asarray(b.mean), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(float(a.threshold), float(b.threshold), rtol=1e-4)


# ---- make_rank_fn -------------------------------------------------------------------------------

def test_rank_fn_is_finite_scalar_and_jit_safe_inside_wm_loss(cfg, wm, teacher, support):
    batch = _batch(cfg)
    rank_fn = make_rank_fn(teacher, support, cfg)
    loss, m = jax.jit(lambda p, b, k: wm_loss(p, b, k, rank_fn))(wm, batch, jax.random.PRNGKey(4))
    base, _ = jax.jit(wm_loss)(wm, batch, jax.random.PRNGKey(4))
    assert np.isfinite(float(m["rank"])) and float(m["rank"]) >= 0.0
    np.testing.assert_allclose(float(loss - base), cfg.w_rank * float(m["rank"]), rtol=1e-4)


def test_rank_gradient_reaches_q_head_and_world_model_but_not_teacher(cfg, wm, teacher, support):
    batch = _batch(cfg)
    key = jax.random.PRNGKey(4)
    rank_only = lambda p, t: make_rank_fn(t, support, cfg)(p, feat(observe(p, batch, key)[0]), batch, key)
    g_wm, g_teacher = jax.jit(jax.grad(rank_only, argnums=(0, 1)))(wm, teacher)
    q_leaves = [g for path, g in jax.tree_util.tree_leaves_with_path(g_wm.net)
                if "q_mlp" in jax.tree_util.keystr(path)]
    assert any(float(jnp.abs(g).max()) > 0 for g in q_leaves)
    enc = jax.tree_util.tree_leaves(g_wm.net["encoder"])
    assert any(float(jnp.abs(g).max()) > 0 for g in enc)
    assert all(float(jnp.abs(g).max()) == 0.0 for g in jax.tree_util.tree_leaves(g_teacher))


def test_rank_fn_with_nothing_supported_except_logged_gives_zero(cfg, wm, teacher):
    class NoneSupported:
        def in_support(self, x):
            return jnp.zeros(x.shape[0], bool)  # only the always-True logged action survives

    batch = _batch(cfg)
    post, _ = observe(wm, batch, jax.random.PRNGKey(1))
    r = make_rank_fn(teacher, NoneSupported(), cfg)(wm, feat(post), batch, jax.random.PRNGKey(2))
    assert float(r) == 0.0  # a single supported candidate forms no pair


def test_train_world_model_runs_with_ranking(cfg, teacher, synthetic_dataset):
    c = replace(cfg, wm_steps=2)
    eps = _eps(synthetic_dataset)
    sup = fit_teacher_support(teacher, eps[:5], eps[5:], c)
    p = train_world_model(c, eps[:5], jax.random.PRNGKey(0), rank_fn=make_rank_fn(teacher, sup, c))
    assert p.cfg == c
