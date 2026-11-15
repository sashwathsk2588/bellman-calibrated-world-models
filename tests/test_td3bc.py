import math
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from conftest import write_synthetic_dataset

import bcwm.agent.latents as latents_mod
import bcwm.agent.recalib as recalib
import bcwm.agent.td3bc as td3bc
from bcwm.agent.latents import LatentData, encode_episodes, take
from bcwm.agent.rollout import ImaginedBatch, imagine_truncated
from bcwm.agent.td3bc import (ARMS, AgentContext, AgentParams, ArmSpec, act, actor_loss,
                              critic_loss, init_train_state, q_min, real_batch, target_value,
                              train_agent, train_step)
from bcwm.calib.estimator import ConformalCalibrator, HeadParams, predict_error
from bcwm.config import Config
from bcwm.data.vd4rl import load_episodes, split_episodes
from bcwm.stopping import StopSignal, train_dyn_ensemble
from bcwm.support.knn import KnnSupport, support_key
from bcwm.types import SeqBatch
from bcwm.world_model.rssm import agent_feat, feat, observe, wm_init

ACTION_DIM = 2
KEY = jax.random.PRNGKey


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Tiny random-init WM on the synthetic dataset (6 episodes, 2 held out), plus the Phase-2
    support index (fit on LatentData, as Task 13 will) and a tiny dynamics ensemble."""
    cfg = Config.tiny()
    eps = load_episodes(write_synthetic_dataset(tmp_path_factory.mktemp("data")), cfg.action_repeat,
                        expected_len=None)
    train, held = split_episodes(eps, 1 / 3, seed=0)
    wm = wm_init(cfg, KEY(0), ACTION_DIM)
    tr, ho = encode_episodes(wm, train, KEY(1)), encode_episodes(wm, held, KEY(2))
    support = KnnSupport.fit(support_key(tr.feat, tr.action), support_key(ho.feat, ho.action),
                             cfg.pca_dim, cfg.knn_k, cfg.quantile)
    ens = train_dyn_ensemble(cfg, wm, train, KEY(3))
    return SimpleNamespace(cfg=cfg, train=train, held=held, wm=wm, train_lat=tr, held_lat=ho,
                           support=support, ens=ens, D=tr.feat.shape[-1])


@pytest.fixture
def small_calib(monkeypatch):
    """Scale the calibration / matching batch sizes down for CPU tests."""
    monkeypatch.setattr(recalib, "N_SEGMENTS_TRAIN", 128)
    monkeypatch.setattr(recalib, "N_SEGMENTS_HELDOUT", 128)
    monkeypatch.setattr(recalib, "MATCH_BATCH", 64)


def _state(world, seed=0):
    return init_train_state(world.cfg, KEY(seed), world.D, ACTION_DIM)


def _real(world, n=8, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(world.train_lat.reward), n)
    return real_batch(world.train_lat, idx)


def _starts(world, n=8, seed=1):
    idx = np.random.default_rng(seed).integers(0, len(world.train_lat.reward), n)
    return take(world.train_lat, idx).start


# --------------------------------------------------------------------------- presets
def test_arm_presets_are_exactly_the_brief():
    assert ARMS == {
        "base": ArmSpec("base", False, "fixed", ranked=False),
        "ours": ArmSpec("ours", True, "calibrated_bellman"),
        "ensemble": ArmSpec("ensemble", True, "ensemble"),
        "pixel": ArmSpec("pixel", True, "calibrated_pixel"),
        "fixed": ArmSpec("fixed", True, "horizon"),
        "no_support": ArmSpec("no_support", False, "calibrated_bellman"),
        "no_calib": ArmSpec("no_calib", True, "raw_bellman"),
        "no_rank": ArmSpec("no_rank", True, "calibrated_bellman", ranked=False),
    }


# --------------------------------------------------------------------------- latents
def test_encode_episodes_flattens_dreamer_transitions(world):
    lat, eps = world.train_lat, world.train
    n_trans = [len(e["action"]) - 1 for e in eps]
    assert isinstance(lat, LatentData) and lat.feat.shape == (sum(n_trans), world.D)
    np.testing.assert_allclose(lat.feat, np.asarray(agent_feat(lat.start)), rtol=1e-6)  # never the sample
    # episode order then time order; next_feat[t] is feat[t + 1] inside an episode
    off = 0
    for e, n in zip(eps, n_trans):
        np.testing.assert_allclose(lat.action[off:off + n], e["action"][1:])
        np.testing.assert_allclose(lat.reward[off:off + n], e["reward"][1:])
        np.testing.assert_allclose(lat.discount[off:off + n], e["discount"][1:])
        np.testing.assert_allclose(lat.next_feat[off:off + n - 1], lat.feat[off + 1:off + n], rtol=1e-6)
        off += n
    # the posterior of a full-episode observe pass; deterministic given the key
    again = encode_episodes(world.wm, eps, KEY(1))
    for x, y in zip(jax.tree_util.tree_leaves(lat), jax.tree_util.tree_leaves(again)):
        np.testing.assert_array_equal(x, y)


def test_encode_matches_observe_on_the_full_episode(world, monkeypatch):
    monkeypatch.setattr(latents_mod, "ENCODE_CHUNK", 1)  # one episode per observe call
    e = world.train[0]
    lat = encode_episodes(world.wm, [e], KEY(7))
    seq = jax.tree_util.tree_map(lambda x: x[None], {k: e[k] for k in
                                                       ("image", "action", "reward", "discount", "is_first", "is_last")})
    post, _ = observe(world.wm, SeqBatch(**seq), jax.random.fold_in(KEY(7), 0))
    f = np.asarray(agent_feat(post))[0]
    np.testing.assert_allclose(lat.feat, f[:-1], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(lat.next_feat, f[1:], rtol=1e-5, atol=1e-6)


def test_ensemble_pairs_and_calibration_inputs_use_agent_features(world):
    """The ensemble and the error head are queried with the rollout's agent features, so they are trained on
    agent features too: `_pairs` maps agent_feat(post[t]) to agent_feat(post[t+1]), and the error head's
    first input is agent_feat of the start posterior."""
    import bcwm.stopping.ensemble as ens_mod
    from bcwm.calib.errors import open_loop_errors_all
    from bcwm.data.vd4rl import sample_sequences
    cfg, K, b = world.cfg, 2, world.cfg.burn_in
    segs = sample_sequences(world.train, 2, b + K + 1, np.random.default_rng(0))
    x, y = ens_mod._pairs(world.wm, segs, KEY(4))
    post, _ = observe(world.wm, segs, KEY(4))
    f = np.asarray(agent_feat(post))
    np.testing.assert_allclose(np.asarray(y), f[:, 1:], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(x)[..., :world.D], f[:, :-1], rtol=1e-5, atol=1e-6)
    inputs, _ = open_loop_errors_all(world.wm, lambda f: jnp.zeros(f.shape[0]), segs, K, KEY(5), burn_in=b)
    post, _ = observe(world.wm, segs, jax.random.split(KEY(5))[0])
    np.testing.assert_allclose(np.asarray(inputs.feat_prev[:, 0]), np.asarray(agent_feat(post))[:, b],
                               rtol=1e-5, atol=1e-6)


# --------------------------------------------------------------------------- nets
def test_act_bounded_and_q_min_is_min_of_twins(world):
    p = _state(world).params
    assert isinstance(p, AgentParams)
    f = jnp.asarray(world.train_lat.feat[:16])
    a = act(p, f)
    assert a.shape == (16, ACTION_DIM) and bool((jnp.abs(a) <= 1).all())
    q = q_min(p, f, a)
    assert q.shape == (16,)
    np.testing.assert_allclose(q, td3bc._twin(p.critic, f, a).min(0))
    v = target_value(p, f)  # targets start as copies of the online nets
    np.testing.assert_allclose(v, q, rtol=1e-6)


# --------------------------------------------------------------------------- losses
def test_critic_loss_is_real_mean_plus_weighted_imagined(world):
    p = _state(world).params
    real = _real(world, 6)
    y = jnp.linspace(-1.0, 1.0, 6)
    f0 = jnp.asarray(world.train_lat.feat[10:13])
    img = ImaginedBatch(f0, act(p, f0), jnp.array([1.0, 2.0, 3.0]), jnp.array([2, 0, 1]),
                        jnp.array([1.0, 0.0, 1.0]))
    loss, _ = critic_loss(p.critic, real, y, img)
    td_real = ((td3bc._twin(p.critic, real.feat, real.action) - y) ** 2).sum(0)
    td_img = ((td3bc._twin(p.critic, img.feat0, img.action0) - img.target) ** 2).sum(0)
    np.testing.assert_allclose(loss, td_real.mean() + (td_img[0] + td_img[2]) / 2.0, rtol=1e-6)
    dead = img._replace(weight=jnp.zeros(3), length=jnp.zeros(3, jnp.int32))
    np.testing.assert_allclose(critic_loss(p.critic, real, y, dead)[0], td_real.mean(), rtol=1e-6)


def test_actor_objective_is_td3bc_with_stop_gradient_lambda(world):
    cfg, p = world.cfg, _state(world).params
    real = _real(world, 8)

    def manual(actor, lam):
        pi = jnp.tanh(td3bc._actor_net(ACTION_DIM).apply({"params": actor}, real.feat))
        q = td3bc._twin(p.critic, real.feat, pi)[0]
        return -(lam * q.mean()) + jnp.mean((pi - real.action) ** 2)

    pi = act(p, real.feat)
    lam = cfg.bc_alpha / jnp.abs(td3bc._twin(p.critic, real.feat, pi)[0]).mean()
    np.testing.assert_allclose(actor_loss(p.actor, p.critic, real, cfg, ACTION_DIM), manual(p.actor, lam), rtol=1e-6)
    g = jax.grad(actor_loss)(p.actor, p.critic, real, cfg, ACTION_DIM)
    g_const = jax.grad(manual)(p.actor, lam)  # lambda held constant
    for x, y in zip(jax.tree_util.tree_leaves(g), jax.tree_util.tree_leaves(g_const)):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-7)


def test_actor_bc_term_is_the_element_mean_over_batch_and_action_dims(world):
    """Pin the BC normalization: with bc_alpha = 0 the actor loss is the BC term alone, which must be
    mean over batch AND action dims of (pi - a)^2 (the reference F.mse_loss), not a per-sample sum."""
    p = _state(world).params
    last = f"Dense_{td3bc.AGENT_LAYERS}"  # MLP's output layer: zero kernel, bias = arctanh(c) => pi(f) = c
    c = np.array([0.5, -0.25], np.float32)
    actor = {**p.actor, last: {"kernel": jnp.zeros_like(p.actor[last]["kernel"]), "bias": jnp.arctanh(c)}}
    real = _real(world, 3)._replace(action=jnp.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]))
    np.testing.assert_allclose(td3bc._pi(actor, ACTION_DIM, real.feat), np.broadcast_to(c, (3, 2)), rtol=1e-6)
    expected = np.mean((c - np.asarray(real.action)) ** 2)  # 6 elements; a per-sample sum would be 2x this
    got = actor_loss(actor, p.critic, real, replace(world.cfg, bc_alpha=0.0), ACTION_DIM)
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def _pre_noise_actor_loss(actor, critic, real, cfg, action_dim):
    """`actor_loss` as it was before `actor_feat_noise` existed (commit 9773b5f), verbatim."""
    pi = td3bc._pi(actor, action_dim, real.feat)
    q = td3bc._twin(critic, real.feat, pi)[0]
    lam = cfg.bc_alpha / jax.lax.stop_gradient(jnp.maximum(jnp.abs(q).mean(), td3bc.LAMBDA_FLOOR))
    return -(lam * q.mean()) + jnp.mean((pi - real.action) ** 2)


@partial(jax.jit, static_argnames=("cfg", "imagine"))
def _pre_noise_train_step(state, wm, real, start, signal, threshold, support, key, *, cfg, imagine):
    """`train_step` as it was at commit 9773b5f (before `actor_feat_noise`), verbatim but for module prefixes.
    A frozen copy, so a later change to the key split or the actor loss shows up as a mismatch."""
    p = state.params
    k_noise, k_img = jax.random.split(key)
    y = td3bc.real_td_target(p, real, k_noise, cfg)
    img = None
    if imagine:
        img = imagine_truncated(wm, partial(act, p), partial(target_value, p), signal, threshold, support,
                                start, cfg.H_max, cfg.gamma, k_img)
    tx = optax.adam(cfg.agent_lr)
    (c_loss, (real_td, img_td)), g = jax.value_and_grad(critic_loss, has_aux=True)(p.critic, real, y, img)
    updates, critic_opt = tx.update(g, state.critic_opt, p.critic)
    critic = optax.apply_updates(p.critic, updates)

    a_loss, g = jax.value_and_grad(_pre_noise_actor_loss)(p.actor, critic, real, cfg, p.action_dim)
    updates, actor_opt = tx.update(g, state.actor_opt, p.actor)
    actor = optax.apply_updates(p.actor, updates)
    delayed = AgentParams(actor, critic, optax.incremental_update(actor, p.actor_targ, cfg.agent_tau),
                          optax.incremental_update(critic, p.critic_targ, cfg.agent_tau), p.action_dim)
    held = AgentParams(p.actor, critic, p.actor_targ, p.critic_targ, p.action_dim)
    do_actor = (state.step + 1) % cfg.policy_delay == 0
    pick = lambda new, old: jax.tree_util.tree_map(lambda n, o: jnp.where(do_actor, n, o), new, old)
    new_state = td3bc.TrainState(pick(delayed, held), critic_opt, pick(actor_opt, state.actor_opt), state.step + 1)

    metrics = {"critic_loss": c_loss, "actor_loss": a_loss, "real_td": real_td, "img_td": img_td,
               "td_target_mean": y.mean(), "mean_len": jnp.zeros(()), "zero_len_frac": jnp.zeros(())}
    if imagine:
        metrics["mean_len"] = img.length.astype(jnp.float32).mean()
        metrics["zero_len_frac"] = (img.length == 0).astype(jnp.float32).mean()
    return new_state, metrics


def _leaves_equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(la, lb))


@pytest.mark.parametrize("imagine", [False, True])
def test_zero_actor_feat_noise_is_bit_identical_to_the_pre_noise_step(world, imagine):
    """Default sigma = 0 is the unchanged step: two updates (the 2nd updates the actor, policy_delay = 2) give the
    same params, optimiser state and metrics, bit for bit, as the frozen pre-noise copy of `train_step`."""
    cfg, state, real = world.cfg, _state(world), _real(world)
    assert cfg.actor_feat_noise == 0.0 == Config.default().actor_feat_noise
    if imagine:
        rest = (world.wm, real, _starts(world), StopSignal(kind="ensemble", ens=world.ens), jnp.float32(0.5),
                world.support)
    else:
        rest = (world.wm, real, None, None, jnp.float32(0.0), None)
    s_new, s_ref = state, state
    for i in range(2):
        s_new, m_new = train_step(s_new, *rest, KEY(11 + i), cfg=cfg, imagine=imagine)
        s_ref, m_ref = _pre_noise_train_step(s_ref, *rest, KEY(11 + i), cfg=cfg, imagine=imagine)
        assert _leaves_equal(s_new, s_ref) and _leaves_equal(m_new, m_ref), i
    assert not _leaves_equal(s_new.params.actor, state.params.actor)  # the comparison covers an actor update


def test_actor_feat_noise_reaches_the_actor_input_only(world):
    """sigma > 0: the actor acts on f + sigma * N(0, 1) drawn from fold_in(key, 2); the critic scores Q_1(f, pi) at
    the clean f; the critic update (TD target, critic loss) is untouched; and the actor update changes."""
    sigma = 0.3
    cfg0 = world.cfg
    cfg = replace(cfg0, actor_feat_noise=sigma)
    p, real = _state(world).params, _real(world, 8)
    k = KEY(4)
    eps = jax.random.normal(k, real.feat.shape, real.feat.dtype)
    pi = td3bc._pi(p.actor, ACTION_DIM, real.feat + sigma * eps)
    q = td3bc._twin(p.critic, real.feat, pi)[0]
    expect = -(cfg.bc_alpha / jnp.abs(q).mean() * q.mean()) + jnp.mean((pi - real.action) ** 2)
    np.testing.assert_allclose(actor_loss(p.actor, p.critic, real, cfg, ACTION_DIM, k), expect, rtol=1e-6)
    assert not np.allclose(actor_loss(p.actor, p.critic, real, cfg, ACTION_DIM, k),
                           actor_loss(p.actor, p.critic, real, cfg0, ACTION_DIM))

    state, rb = _state(world), _real(world)
    s0, m0 = train_step(state, world.wm, rb, None, None, jnp.float32(0.0), None, KEY(3), cfg=cfg0, imagine=False)
    s1, m1 = train_step(state, world.wm, rb, None, None, jnp.float32(0.0), None, KEY(3), cfg=cfg, imagine=False)
    assert _leaves_equal(s0.params.critic, s1.params.critic) and _leaves_equal(s0.critic_opt, s1.critic_opt)
    for name in ("critic_loss", "real_td", "td_target_mean"):
        assert np.asarray(m0[name]).tobytes() == np.asarray(m1[name]).tobytes(), name
    s0, _ = train_step(s0, world.wm, rb, None, None, jnp.float32(0.0), None, KEY(4), cfg=cfg0, imagine=False)
    s1, _ = train_step(s1, world.wm, rb, None, None, jnp.float32(0.0), None, KEY(4), cfg=cfg, imagine=False)
    assert not _leaves_equal(s0.params.actor, s1.params.actor)
    # train_step derives the actor's noise key as fold_in(step key, 2): its actor_loss metric is the loss at that key
    k_actor = jax.random.fold_in(KEY(5), 2)
    for k_used in jax.random.split(KEY(5)):  # (k_noise, k_img): the noise key must be neither
        assert not np.array_equal(jax.random.key_data(k_actor), jax.random.key_data(k_used))
    _, m = train_step(s1, world.wm, rb, None, None, jnp.float32(0.0), None, KEY(5), cfg=cfg, imagine=False)
    s2, _ = train_step(s1, world.wm, rb, None, None, jnp.float32(0.0), None, KEY(5), cfg=cfg, imagine=False)
    want = actor_loss(s1.params.actor, s2.params.critic, rb, cfg, ACTION_DIM, k_actor)
    np.testing.assert_allclose(m["actor_loss"], want, rtol=1e-6)
    assert not np.allclose(m["actor_loss"], actor_loss(s1.params.actor, s2.params.critic, rb, cfg, ACTION_DIM, KEY(5)))


def test_actor_input_validates_sigma_and_key():
    f = jnp.ones((2, 3))
    assert td3bc.actor_input(f, 0.0, None) is f
    with pytest.raises(ValueError, match=">= 0"):
        td3bc.actor_input(f, -0.1, KEY(0))
    with pytest.raises(ValueError, match="PRNG key"):
        td3bc.actor_input(f, 0.1, None)
    out = td3bc.actor_input(f, 0.1, KEY(0))
    assert out.shape == f.shape and not np.allclose(out, f)


def test_all_truncated_rollouts_give_the_real_only_critic_loss(world):
    cfg, state = world.cfg, _state(world)
    real, start = _real(world), _starts(world)
    real_only, m0 = train_step(state, world.wm, real, None, None, 0.0, None, KEY(5), cfg=cfg, imagine=False)
    truncated, m1 = train_step(state, world.wm, real, start, StopSignal(kind="fixed"), -jnp.inf,
                               world.support, KEY(5), cfg=cfg, imagine=True)
    assert float(m1["mean_len"]) == 0.0 and float(m1["zero_len_frac"]) == 1.0
    assert float(m1["img_td"]) == 0.0 and np.isfinite(float(m1["critic_loss"]))
    np.testing.assert_allclose(m1["critic_loss"], m0["critic_loss"], rtol=1e-6)
    for x, y in zip(jax.tree_util.tree_leaves(truncated.params), jax.tree_util.tree_leaves(real_only.params)):
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-7)


def test_actor_and_targets_update_only_every_policy_delay_steps(world):
    cfg, state = world.cfg, _state(world)
    assert cfg.policy_delay == 2
    real = _real(world)
    s1, _ = train_step(state, world.wm, real, None, None, 0.0, None, KEY(1), cfg=cfg, imagine=False)
    same = lambda a, b: all(np.array_equal(x, y) for x, y in zip(jax.tree_util.tree_leaves(a),
                                                                    jax.tree_util.tree_leaves(b)))
    assert not same(s1.params.critic, state.params.critic)
    assert same(s1.params.actor, state.params.actor) and same(s1.params.critic_targ, state.params.critic_targ)
    s2, _ = train_step(s1, world.wm, real, None, None, 0.0, None, KEY(2), cfg=cfg, imagine=False)
    assert not same(s2.params.actor, s1.params.actor)
    assert not same(s2.params.actor_targ, s1.params.actor_targ)
    assert not same(s2.params.critic_targ, s1.params.critic_targ)


# --------------------------------------------------------------------------- recalibration pieces
def test_rollout_scores_reproduce_imagine_truncated_lengths(world):
    cfg, p = world.cfg, _state(world).params
    start, sig, key = _starts(world, 32), StopSignal(kind="ensemble", ens=world.ens), KEY(9)
    scores = np.asarray(recalib.rollout_scores(world.wm, act, p, sig, start, key, cfg.H_max))
    assert scores.shape == (32, cfg.H_max)
    for t in np.quantile(scores, [0.0, 0.3, 0.6, 1.0]):
        got = np.asarray(recalib.rollout_lengths(world.wm, act, target_value, p, sig, t, None, start, key, cfg))
        np.testing.assert_array_equal(got, np.cumprod(scores <= t, axis=1).sum(1))


def test_matched_threshold_hits_target_and_uses_max_finite_score():
    rng = np.random.default_rng(0)
    scores = rng.uniform(0, 2, (2000, 5))
    scores[0, 0] = np.inf  # ignored when choosing hi
    len_fn = lambda t: np.cumprod(scores <= t, axis=1).sum(1)
    thr, warning = recalib.matched_threshold(len_fn, 2.0, scores)
    assert warning is None and abs(len_fn(thr).mean() - 2.0) <= 0.05
    assert 0.0 <= thr <= 1.01 * 2.0


def test_matched_threshold_falls_back_to_closest_endpoint_with_warning():
    scores = np.ones((10, 3))
    thr, warning = recalib.matched_threshold(lambda t: np.full(10, 3.0) * (t > 0.5), 5.0, scores)
    assert thr == pytest.approx(1.01) and "fell back" in warning  # hi gives 3.0, closest to 5.0
    thr, warning = recalib.matched_threshold(lambda t: np.full(10, 3.0), -1.0, np.zeros((10, 3)))
    assert thr == 0.0 and "fell back" in warning  # degenerate all-zero scores: lo = 0 is the answer


@pytest.mark.slow  # ~80 s on CPU: default segment counts (4096 / 2048) plus 2048 fresh segments
def test_refit_head_covers_heldout_errors_at_k1(world):
    """End to end: the refit at step warmup_steps uses the params of the checkpoint just before it,
    and the context of the next checkpoint carries that refit. Coverage of the calibrated bound on
    fresh held-out segments (same value_fn) must reach 1 - alpha - 0.03."""
    cfg = replace(world.cfg, agent_steps=12, warmup_steps=6, refit_every=1000, ckpt_every=6)
    seen = []
    train_agent(cfg, ARMS["ours"], world.wm, world.train, world.held, world.support, None, KEY(4),
                lambda s, p, c: seen.append((s, p, c)))
    (s0, p_refit, c0), (s1, _, c1) = seen
    assert (s0, s1) == (6, 12) and c0.head is None and c0.calib is None
    assert isinstance(c1.head, HeadParams) and isinstance(c1.calib, ConformalCalibrator)
    assert np.isfinite(float(c1.calib.q[0]))
    fresh = recalib.sample_segments(world.held, 2048, cfg.H_max, np.random.default_rng(123), cfg.burn_in)
    inputs, err = recalib.segment_errors(world.wm, target_value, p_refit, fresh, cfg.H_max, "bellman", KEY(77),
                                          cfg.burn_in)
    upper = c1.calib.upper(predict_error(c1.head, inputs.feat_prev[:, 0], inputs.action[:, 0], 1), 1)
    coverage = float(np.mean(np.asarray(err[:, 0]) <= np.asarray(upper)))
    assert coverage >= 1 - cfg.alpha - 0.03


@pytest.mark.parametrize("name", ["ensemble", "pixel", "no_calib"])
def test_matched_arms_reproduce_the_ours_mean_length(world, small_calib, monkeypatch, name):
    """With a random WM the real err_threshold truncates everything (target 0, trivially matched), so pin
    err_threshold at the median calibrated-Bellman score: the `ours` target is then strictly between 0
    and H_max, and each matched arm must reproduce it on the same start batch."""
    # mean length moves in steps of 1/MATCH_BATCH (more where scores tie); with the 64 of `small_calib` a
    # single step can exceed the 0.05 matching tolerance for some start batches, so use a larger batch
    monkeypatch.setattr(recalib, "MATCH_BATCH", 256)
    cfg, p = world.cfg, _state(world).params
    lat = (world.train, world.held, world.train_lat, world.held_lat)
    ours = td3bc._refit(cfg, ARMS["ours"], world.wm, p, *lat, world.support, world.ens,
                        np.random.default_rng(0), KEY(3))
    scores = recalib.rollout_scores(world.wm, act, p, ours.signal, _starts(world, 256), KEY(4), cfg.H_max)
    monkeypatch.setattr(recalib, "err_threshold", lambda *a: float(np.median(np.asarray(scores))))
    gate = td3bc._refit(cfg, ARMS[name], world.wm, p, *lat, world.support, world.ens,
                        np.random.default_rng(0), KEY(3))
    np.testing.assert_array_equal(gate.calib.q, ours.calib.q)  # same Bellman pair as the ours refit
    target = gate.info["target_mean_len"]
    assert 0.0 < target < cfg.H_max and gate.info["warnings"] == []
    assert abs(gate.info["matched_mean_len"] - target) <= 0.05
    assert gate.signal.kind == {"ensemble": "ensemble", "pixel": "calibrated_pixel", "no_calib": "raw_bellman"}[name]


# --------------------------------------------------------------------------- train_agent
def test_checkpoints_fire_every_ckpt_every_and_at_the_end(world, small_calib):
    cfg = replace(world.cfg, agent_steps=25, warmup_steps=12, refit_every=10, ckpt_every=10)
    seen = []
    out = train_agent(cfg, ARMS["base"], world.wm, world.train, world.held, world.support, None, KEY(0),
                      lambda s, p, c: seen.append((s, p, c)))
    assert [s for s, _, _ in seen] == [10, 20, 25]
    assert isinstance(out, AgentParams)
    for x, y in zip(jax.tree_util.tree_leaves(out), jax.tree_util.tree_leaves(seen[-1][1])):
        np.testing.assert_array_equal(x, y)
    first, second = seen[0][2], seen[1][2]
    assert isinstance(first, AgentContext)
    assert first.head is None and first.calib is None and first.threshold is None
    assert first.mean_len == 0.0 and first.zero_len_frac == 0.0  # no imagination before warmup
    # every arm fits the Bellman pair; base gates nothing (fixed signal, threshold +inf, no support)
    assert isinstance(second.head, HeadParams) and isinstance(second.calib, ConformalCalibrator)
    assert second.threshold == math.inf and second.mean_len == cfg.H_max and second.zero_len_frac == 0.0
    assert np.isfinite(second.metrics["critic_loss"]) and second.metrics["err_threshold"] >= 0.0


def test_arm_requirements_raise_clear_errors(world):
    cfg = replace(world.cfg, agent_steps=1)
    noop = lambda *a: None
    with pytest.raises(ValueError, match="ens"):
        train_agent(cfg, ARMS["ensemble"], world.wm, world.train, world.held, world.support, None, KEY(0), noop)
    with pytest.raises(ValueError, match="support"):
        train_agent(cfg, ARMS["ours"], world.wm, world.train, world.held, None, None, KEY(0), noop)
    with pytest.raises(ValueError, match="signal_kind"):
        train_agent(cfg, ArmSpec("bad", False, "nope"), world.wm, world.train, world.held, None, None, KEY(0), noop)


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(ARMS))
def test_every_arm_trains_300_steps_with_finite_losses(world, small_calib, name):
    # warmup at 50, refits at 50 and 250, checkpoints at 100, 200, 300
    cfg = replace(world.cfg, agent_steps=300, warmup_steps=50, refit_every=200, ckpt_every=100)
    seen = []
    train_agent(cfg, ARMS[name], world.wm, world.train, world.held, world.support, world.ens, KEY(0),
                lambda s, p, c: seen.append((s, p, c)))
    assert [s for s, _, _ in seen] == [100, 200, 300]
    for _, p, ctx in seen:
        assert all(bool(jnp.isfinite(x).all()) for x in jax.tree_util.tree_leaves(p))
        assert np.isfinite(ctx.metrics["critic_loss"]) and np.isfinite(ctx.metrics["actor_loss"])
        assert isinstance(ctx.head, HeadParams) and isinstance(ctx.calib, ConformalCalibrator)
        assert 0.0 <= ctx.mean_len <= cfg.H_max and 0.0 <= ctx.zero_len_frac <= 1.0
        assert ctx.threshold is not None and not math.isnan(ctx.threshold)
        if name == "base":
            assert ctx.threshold == math.inf
        if name == "fixed":
            assert 0.0 <= ctx.threshold <= 1.01 * cfg.H_max and "target_mean_len" in ctx.metrics
        if name in ("ours", "no_support"):
            assert ctx.threshold == pytest.approx(ctx.metrics["err_threshold"])
        if name in ("ensemble", "pixel", "no_calib"):
            assert math.isfinite(ctx.threshold) and "target_mean_len" in ctx.metrics


# --------------------------------------------------------------------------- pipeline hooks (Task 13)
def test_train_agent_uses_given_latents_and_does_not_re_encode(world, monkeypatch):
    """With `latents=` the frozen encodings are used as is: encode_episodes is never called."""
    calls = []
    monkeypatch.setattr(td3bc, "encode_episodes", lambda *a, **k: calls.append(1) or pytest.fail("re-encoded"))
    cfg = replace(world.cfg, agent_steps=3, warmup_steps=100, ckpt_every=3)
    seen = []
    train_agent(cfg, ARMS["base"], world.wm, world.train, world.held, world.support, None, KEY(0),
                lambda s, p, c: seen.append(s), latents=(world.train_lat, world.held_lat))
    assert not calls and seen == [3]


def test_train_agent_encodes_when_latents_are_not_given(world, monkeypatch):
    calls = []
    real = td3bc.encode_episodes
    monkeypatch.setattr(td3bc, "encode_episodes", lambda *a, **k: calls.append(1) or real(*a, **k))
    cfg = replace(world.cfg, agent_steps=1, warmup_steps=100, ckpt_every=1)
    train_agent(cfg, ARMS["base"], world.wm, world.train, world.held, world.support, None, KEY(0),
                lambda *a: None)
    assert len(calls) == 2  # train + held-out


def test_recalib_burn_in_is_a_required_argument(world):
    rng = np.random.default_rng(0)
    with pytest.raises(TypeError):
        recalib.sample_segments(world.train, 4, 2, rng)
    segs = recalib.sample_segments(world.train, 4, 2, rng, 3)
    with pytest.raises(TypeError):
        recalib.segment_errors(world.wm, target_value, _state(world).params, segs, 2, "bellman", KEY(0))


@pytest.mark.slow
def test_same_seed_arms_draw_identical_real_batches(world, small_calib, monkeypatch):
    """The matched `ensemble` arm draws extra start states at every refit; those must not shift the
    real-batch stream, so `ours` and `ensemble` see the same real batches over 300 steps."""
    cfg = replace(world.cfg, agent_steps=300, warmup_steps=50, refit_every=100, ckpt_every=100)
    streams = {}
    real = td3bc.real_batch
    for name in ("ours", "ensemble"):
        idx_seen = []
        with monkeypatch.context() as m:  # a plain undo() would also revert the small_calib patches
            m.setattr(td3bc, "real_batch",
                      lambda lat, idx, _s=idx_seen: (_s.append(np.array(idx)), real(lat, idx))[1])
            train_agent(cfg, ARMS[name], world.wm, world.train, world.held, world.support, world.ens, KEY(0),
                        lambda *a: None, latents=(world.train_lat, world.held_lat))
        streams[name] = idx_seen
    assert len(streams["ours"]) == len(streams["ensemble"]) == 300
    for a, b in zip(streams["ours"], streams["ensemble"]):
        np.testing.assert_array_equal(a, b)


def _tiny_cfg(world):
    return replace(world.cfg, agent_steps=30, warmup_steps=12, refit_every=10, ckpt_every=10)


def test_fixed_arm_logs_match_quality(world, small_calib):
    seen = []
    train_agent(_tiny_cfg(world), ARMS["fixed"], world.wm, world.train, world.held, world.support, None, KEY(0),
                lambda s, p, c: seen.append((s, c)), latents=(world.train_lat, world.held_lat))
    ctx = seen[-1][1]
    assert "target_mean_len" in ctx.metrics and "matched_mean_len" in ctx.metrics
    assert ctx.threshold is not None and math.isfinite(ctx.threshold)
    assert abs(ctx.metrics["matched_mean_len"] - ctx.metrics["target_mean_len"]) <= 0.05 or ctx.metrics["warnings"]


def test_fixed_arm_refit_matches_the_ours_mean_length(world, small_calib, monkeypatch):
    """As for the other matched arms, with err_threshold pinned at the median calibrated score so the
    target is interior; the horizon threshold is then a continuous t with that mean length."""
    monkeypatch.setattr(recalib, "MATCH_BATCH", 256)
    cfg, p = world.cfg, _state(world).params
    lat = (world.train, world.held, world.train_lat, world.held_lat)
    ours = td3bc._refit(cfg, ARMS["ours"], world.wm, p, *lat, world.support, world.ens,
                        np.random.default_rng(0), KEY(3))
    scores = recalib.rollout_scores(world.wm, act, p, ours.signal, _starts(world, 256), KEY(4), cfg.H_max)
    monkeypatch.setattr(recalib, "err_threshold", lambda *a: float(np.median(np.asarray(scores))))
    gate = td3bc._refit(cfg, ARMS["fixed"], world.wm, p, *lat, world.support, world.ens,
                        np.random.default_rng(0), KEY(3))
    assert gate.signal.kind == "horizon"
    target = gate.info["target_mean_len"]
    assert 0.0 < target < cfg.H_max and gate.info["warnings"] == []
    assert abs(gate.info["matched_mean_len"] - target) <= 0.05
    assert 0.0 < gate.threshold < 1.01 * cfg.H_max


def test_base_arm_still_runs_full_horizon(world, small_calib):
    seen = []
    train_agent(_tiny_cfg(world), ARMS["base"], world.wm, world.train, world.held, world.support, None, KEY(0),
                lambda s, p, c: seen.append(c), latents=(world.train_lat, world.held_lat))
    assert ARMS["base"].signal_kind == "fixed" and ARMS["base"].use_support is False
    ctx = seen[-1]
    assert ctx.threshold == math.inf and ctx.mean_len == world.cfg.H_max and ctx.zero_len_frac == 0.0


def test_horizon_draws_do_not_shift_real_batches(world, small_calib, monkeypatch):
    """The `fixed` arm draws per-rollout horizon jitter every imagined step and start states at every
    refit; none of that may touch the shared `rng`, so `fixed` and `ours` see identical real batches."""
    cfg = _tiny_cfg(world)
    streams = {}
    real = td3bc.real_batch
    for name in ("ours", "fixed"):
        idx_seen = []
        with monkeypatch.context() as m:  # a plain undo() would also revert the small_calib patches
            m.setattr(td3bc, "real_batch",
                      lambda lat, idx, _s=idx_seen: (_s.append(np.array(idx)), real(lat, idx))[1])
            train_agent(cfg, ARMS[name], world.wm, world.train, world.held, world.support, world.ens, KEY(0),
                        lambda *a: None, latents=(world.train_lat, world.held_lat))
        streams[name] = idx_seen
    assert len(streams["ours"]) == len(streams["fixed"]) == cfg.agent_steps
    for a, b in zip(streams["ours"], streams["fixed"]):
        np.testing.assert_array_equal(a, b)


def test_value_scale_is_the_std_of_real_one_step_targets_and_sets_err_threshold():
    held = SimpleNamespace(reward=np.array([1.0, 2.0, 0.0, 4.0], np.float32),
                           discount=np.array([1.0, 1.0, 0.0, 1.0], np.float32),
                           next_feat=np.array([[1.0], [3.0], [5.0], [-1.0]], np.float32))
    value_fn = _sum_value
    cfg = Config.tiny()
    y = held.reward + cfg.gamma * held.discount * held.next_feat[:, 0]
    assert recalib.value_scale(cfg, value_fn, None, held) == pytest.approx(float(np.std(y)), rel=1e-6)
    assert recalib.err_threshold(cfg, value_fn, None, held) == pytest.approx(
        cfg.err_threshold_rel * recalib.value_scale(cfg, value_fn, None, held), rel=1e-6)


def _sum_value(params, f):
    return f.sum(-1)


# --------------------------------------------------------------------------- re-matching between refits
def _count_matches(world, monkeypatch, name, cfg):
    """Run `name` for cfg.agent_steps with a counting wrapper on `matched_threshold`; return the call
    count and the checkpoint contexts keyed by steps done."""
    calls = []
    real_match = recalib.matched_threshold
    monkeypatch.setattr(recalib, "matched_threshold", lambda *a, **k: (calls.append(1), real_match(*a, **k))[1])
    seen = {}
    train_agent(cfg, ARMS[name], world.wm, world.train, world.held, world.support, world.ens, KEY(0),
                lambda s, p, c: seen.__setitem__(s, c), latents=(world.train_lat, world.held_lat))
    return len(calls), seen


def _rematch_cfg(world):
    # warmup 5, refits at i=5 and 15, re-matches at i=10 only (i=5, 15 are refit steps; 20 is past the end)
    return replace(world.cfg, agent_steps=20, warmup_steps=5, refit_every=10, rematch_every=5, ckpt_every=5)


def test_rematch_runs_every_rematch_every_steps_for_matched_arms_only(world, small_calib, monkeypatch):
    cfg = _rematch_cfg(world)
    assert (cfg.warmup_steps, cfg.refit_every, cfg.rematch_every, cfg.agent_steps) == (5, 10, 5, 20)
    n, seen = _count_matches(world, monkeypatch, "ensemble", cfg)
    assert n == 3  # refit i=5, re-match i=10, refit i=15
    # the counter counts re-matches since the last refit: 0 after the i=5 refit, 1 after i=10, 0 after i=15
    assert [seen[s].metrics["rematches"] for s in (10, 15, 20)] == [0, 1, 0]
    for name in ("ours", "base"):
        assert _count_matches(world, monkeypatch, name, cfg)[0] == 0


def test_rematch_does_not_touch_err_threshold(world, small_calib, monkeypatch):
    _, seen = _count_matches(world, monkeypatch, "pixel", _rematch_cfg(world))
    # ckpt 10 follows the i=5 refit, ckpt 15 follows the i=10 re-match, ckpt 20 follows the i=15 refit
    assert seen[10].metrics["err_threshold"] == seen[15].metrics["err_threshold"]
    # head / calibrator are the refit's, untouched by the re-match
    assert seen[10].head is seen[15].head and seen[10].calib is seen[15].calib
    assert seen[20].head is not seen[15].head


def test_rematch_recomputes_the_ours_target_under_the_given_params(world, small_calib, monkeypatch):
    """`_match` is shared by refit and re-match: with err_threshold pinned at a median score, the
    `ours` target length is interior, and the arm's threshold reproduces it under the params passed in."""
    monkeypatch.setattr(recalib, "MATCH_BATCH", 256)
    cfg, p = world.cfg, _state(world).params
    lat = (world.train, world.held, world.train_lat, world.held_lat)
    ours = td3bc._refit(cfg, ARMS["ours"], world.wm, p, *lat, world.support, world.ens,
                        np.random.default_rng(0), KEY(3))
    scores = recalib.rollout_scores(world.wm, act, p, ours.signal, _starts(world, 256), KEY(4), cfg.H_max)
    err_thr = float(np.median(np.asarray(scores)))
    for name in ("ensemble", "fixed"):
        signal = StopSignal(kind="ensemble", ens=world.ens) if name == "ensemble" else StopSignal(kind="horizon")
        thr, info = td3bc._match(cfg, ARMS[name], world.wm, p, ours.signal, err_thr, signal, world.train_lat,
                                 world.support, KEY(5))
        assert 0.0 < info["target_mean_len"] < cfg.H_max and info["warnings"] == []
        assert abs(info["matched_mean_len"] - info["target_mean_len"]) <= 0.05
        assert math.isfinite(thr)


# --------------------------------------------------------------------------- device-resident latents
def test_device_latents_respects_budget(world):
    nbytes = sum(x.nbytes for x in jax.tree_util.tree_leaves(world.train_lat))
    assert latents_mod.device_latents(world.train_lat, nbytes - 1) is None
    assert latents_mod.device_latents(world.train_lat, None) is None
    dev = latents_mod.device_latents(world.train_lat, nbytes)
    assert all(isinstance(x, jax.Array) for x in jax.tree_util.tree_leaves(dev))


def test_device_budget_is_none_without_backend_stats(monkeypatch):
    fake = SimpleNamespace(memory_stats=lambda: None)
    monkeypatch.setattr(jax, "devices", lambda *a, **k: [fake])
    assert latents_mod.device_budget() is None
    fake.memory_stats = lambda: {"bytes_in_use": 1}
    assert latents_mod.device_budget() is None
    fake.memory_stats = lambda: {"bytes_limit": 1000}
    assert latents_mod.device_budget() == pytest.approx(latents_mod.DEVICE_BUDGET_FRAC * 1000)


def test_device_path_gives_identical_batches(world):
    cfg = replace(world.cfg, agent_steps=12, warmup_steps=4, refit_every=1000, ckpt_every=6)
    out, seen = {}, {}
    for name, device_bytes in (("host", None), ("device", 10 ** 12)):
        seen[name] = []
        out[name] = train_agent(cfg, ARMS["ours"], world.wm, world.train, world.held, world.support, None, KEY(0),
                                lambda s, p, c, _s=seen[name]: _s.append(c.metrics["device_latents"]),
                                latents=(world.train_lat, world.held_lat), device_bytes=device_bytes)
    assert seen == {"host": [0.0, 0.0], "device": [1.0, 1.0]}
    for x, y in zip(jax.tree_util.tree_leaves(out["host"]), jax.tree_util.tree_leaves(out["device"])):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


# --------------------------------------------------------------------------- actor early stopping (R15)
_ES_KEYS = ("actor_held_bc_mse", "actor_frozen_at", "actor_es_best")


def _es_cfg(world, **kw):
    """Real-only (warmup covers the run), so no refit; checks every 2 steps, checkpoints at 10 and 20."""
    return replace(world.cfg, agent_steps=20, warmup_steps=20, ckpt_every=10, actor_es_every=2, **kw)


def _run_es(world, cfg, arm="base"):
    seen = []
    out = train_agent(cfg, ARMS[arm], world.wm, world.train, world.held, world.support, None, KEY(0),
                      lambda s, p, c: seen.append((s, p, c)), latents=(world.train_lat, world.held_lat),
                      device_bytes=None)
    return out, seen


def test_actor_live_true_is_bit_identical_to_the_pre_noise_step(world):
    """An explicit traced `actor_live=True` is the unchanged step (actor update on the 2nd, policy_delay = 2)."""
    cfg, state, real = world.cfg, _state(world), _real(world)
    rest = (world.wm, real, None, None, jnp.float32(0.0), None)
    s_new, s_ref = state, state
    for i in range(2):
        s_new, m_new = train_step(s_new, *rest, KEY(11 + i), jnp.bool_(True), cfg=cfg, imagine=False)
        s_ref, m_ref = _pre_noise_train_step(s_ref, *rest, KEY(11 + i), cfg=cfg, imagine=False)
        assert _leaves_equal(s_new, s_ref) and _leaves_equal(m_new, m_ref), i
    assert not _leaves_equal(s_new.params.actor, state.params.actor)


def test_zero_patience_train_agent_is_bit_identical_to_the_pre_change_step(world, monkeypatch):
    """Patience 0 (the default, off): train_agent passes actor_live=True on every step and its params equal a run
    of the frozen pre-change `train_step` bit for bit, so the early-stop bookkeeping draws no RNG and moves nothing."""
    cfg = _es_cfg(world)
    assert cfg.actor_es_patience == 0 == Config.default().actor_es_patience
    out, _ = _run_es(world, cfg)
    lives = []

    def pre(state, wm, real, start, signal, threshold, support, key, actor_live, *, cfg, imagine):
        lives.append(bool(actor_live))
        return _pre_noise_train_step(state, wm, real, start, signal, threshold, support, key, cfg=cfg, imagine=imagine)

    monkeypatch.setattr(td3bc, "train_step", pre)
    ref, _ = _run_es(world, cfg)
    assert lives == [True] * cfg.agent_steps
    assert _leaves_equal(out, ref)


def test_actor_live_false_freezes_the_actor_side_and_trains_the_critic_side(world):
    cfg, real = world.cfg, _real(world)
    rest = (world.wm, real, None, None, jnp.float32(0.0), None)
    s1, _ = train_step(_state(world), *rest, KEY(1), jnp.bool_(True), cfg=cfg, imagine=False)
    # step 2 is a policy_delay step: live, it moves the actor, its target and the actor Adam state
    on, _ = train_step(s1, *rest, KEY(2), jnp.bool_(True), cfg=cfg, imagine=False)
    off, _ = train_step(s1, *rest, KEY(2), jnp.bool_(False), cfg=cfg, imagine=False)
    actor_side = (lambda s: s.params.actor, lambda s: s.params.actor_targ, lambda s: s.actor_opt)
    critic_side = (lambda s: s.params.critic, lambda s: s.params.critic_targ, lambda s: s.critic_opt)
    for part in actor_side:
        assert not _leaves_equal(part(on), part(s1))
        assert _leaves_equal(part(off), part(s1))
    for part in critic_side:  # the critic and its Polyak target still update on the delay step
        assert not _leaves_equal(part(off), part(s1))
        assert _leaves_equal(part(off), part(on))
    assert int(off.step) == int(on.step) == 2


def test_actor_live_is_traced_so_flipping_it_does_not_recompile(world):
    cfg, real = world.cfg, _real(world)
    rest = (world.wm, real, None, None, jnp.float32(0.0), None)
    s = _state(world)
    train_step(s, *rest, KEY(3), jnp.bool_(True), cfg=cfg, imagine=False)
    n = train_step._cache_size()
    train_step(s, *rest, KEY(3), jnp.bool_(False), cfg=cfg, imagine=False)
    assert train_step._cache_size() == n


@pytest.mark.parametrize("warmup", [20, 6])  # 6: the freeze also holds while imagining (refits at 6 and 16)
def test_rising_held_mse_freezes_at_the_expected_step_and_restores_the_best_actor(world, small_calib,
                                                                                  monkeypatch, warmup):
    """Checks at 2, 4, 6, 8 with patience 2. 1.0 -> 0.5 is a >= 1% gain (resets the count); 0.498 is a new best
    but under 1% (count 1); 0.7 is worse (count 2) -> freeze at 8, restoring the step-6 actor (the lowest mse) into
    actor and actor_targ. No check runs after the freeze (the fake would raise StopIteration), and the critic side
    keeps training."""
    cfg = replace(_es_cfg(world, actor_es_patience=2), warmup_steps=warmup)
    values, actors = iter([1.0, 0.5, 0.498, 0.7]), []

    def fake(actor, action_dim, feat, action):
        actors.append(actor)
        return jnp.float32(next(values))

    monkeypatch.setattr(td3bc, "held_bc_mse", fake)
    out, seen = _run_es(world, cfg)
    assert len(actors) == 4 and [s for s, _, _ in seen] == [10, 20]
    best = actors[2]
    assert not _leaves_equal(best, actors[3])
    for _, p, c in seen:
        assert _leaves_equal(p.actor, best) and _leaves_equal(p.actor_targ, best)
        assert c.metrics["actor_frozen_at"] == 8.0
        assert c.metrics["actor_es_best"] == pytest.approx(0.498)
        assert c.metrics["actor_held_bc_mse"] == pytest.approx(0.498)  # the frozen actor is the best one
    assert not _leaves_equal(seen[0][1].critic, seen[1][1].critic)
    assert not _leaves_equal(seen[0][1].critic_targ, seen[1][1].critic_targ)
    assert _leaves_equal(out, seen[-1][1])


def test_sub_threshold_creep_counts_patience_from_the_last_real_gain_and_restores_the_lowest(world, monkeypatch):
    """min_delta semantics: the patience reference moves only on a >= 1% gain over it, while the best actor follows
    any lower mse. Checks at 2..10, patience 2: 1.0 (ref); 0.991 (-0.9% vs ref: count 1); 0.982 (-1.8% vs ref 1.0:
    reset, ref 0.982); 0.975 (-0.7%: count 1, new best); 0.976 (count 2) -> freeze at 10, restoring the 0.975 actor.
    Moving the 1% target with every sub-1% gain would instead freeze at 6, while the actor was still improving."""
    values, actors = iter([1.0, 0.991, 0.982, 0.975, 0.976]), []

    def fake(actor, action_dim, feat, action):
        actors.append(actor)
        return jnp.float32(next(values))

    monkeypatch.setattr(td3bc, "held_bc_mse", fake)
    _, seen = _run_es(world, _es_cfg(world, actor_es_patience=2))
    assert len(actors) == 5
    for _, p, c in seen:
        assert c.metrics["actor_frozen_at"] == 10.0
        assert c.metrics["actor_es_best"] == pytest.approx(0.975)
        assert _leaves_equal(p.actor, actors[3]) and _leaves_equal(p.actor_targ, actors[3])
    assert not _leaves_equal(actors[3], actors[4])


def test_zero_patience_checks_are_inert(world):
    """Patience 0 with a check every 2 steps vs the same run with no check at all (actor_es_every > agent_steps):
    the same params and the same checkpoint metrics, apart from the early-stop diagnostic keys."""
    runs = [_run_es(world, _es_cfg(world)), _run_es(world, replace(_es_cfg(world), actor_es_every=1_000))]
    (out_a, seen_a), (out_b, seen_b) = runs
    assert _leaves_equal(out_a, out_b)
    assert [s for s, _, _ in seen_a] == [s for s, _, _ in seen_b] == [10, 20]
    for (_, pa, ca), (_, pb, cb) in zip(seen_a, seen_b):
        assert _leaves_equal(pa, pb)
        strip = lambda m: {k: v for k, v in m.items() if k not in _ES_KEYS}
        assert strip(ca.metrics) == strip(cb.metrics)
        assert (ca.head, ca.calib, ca.threshold, ca.mean_len, ca.zero_len_frac) == \
               (cb.head, cb.calib, cb.threshold, cb.mean_len, cb.zero_len_frac)
        assert ca.metrics["actor_held_bc_mse"] == pytest.approx(cb.metrics["actor_held_bc_mse"], rel=1e-6)
    assert math.isnan(seen_b[0][2].metrics["actor_es_best"])  # no check ran yet: NaN
    assert not math.isnan(seen_a[0][2].metrics["actor_es_best"])


def test_zero_patience_never_freezes_on_a_rising_held_mse(world, monkeypatch):
    values = iter(np.arange(1.0, 100.0))
    monkeypatch.setattr(td3bc, "held_bc_mse", lambda actor, action_dim, feat, action: jnp.float32(next(values)))
    _, seen = _run_es(world, _es_cfg(world))
    assert [c.metrics["actor_frozen_at"] for _, _, c in seen] == [-1.0, -1.0]
    assert [c.metrics["actor_es_best"] for _, _, c in seen] == [1.0, 1.0]
    assert not _leaves_equal(seen[0][1].actor, seen[1][1].actor)


def test_early_stop_metrics_appear_at_every_checkpoint(world):
    out, seen = _run_es(world, _es_cfg(world))
    assert [s for s, _, _ in seen] == [10, 20]
    for _, _, c in seen:
        assert set(_ES_KEYS) <= set(c.metrics)
        assert all(isinstance(c.metrics[k], float) for k in _ES_KEYS)
        assert c.metrics["actor_frozen_at"] == -1.0
        assert 0.0 <= c.metrics["actor_es_best"] <= c.metrics["actor_held_bc_mse"]  # best over checks incl. this one
    held = world.held_lat
    want = float(np.mean((np.asarray(act(out, jnp.asarray(held.feat))) - held.action) ** 2))
    assert seen[-1][2].metrics["actor_held_bc_mse"] == pytest.approx(want, rel=1e-5)
    assert td3bc.ACTOR_ES_MIN_GAIN == 0.01


@pytest.mark.parametrize("bad", [{"actor_es_every": 0}, {"actor_es_patience": -1}])
def test_early_stop_settings_are_validated(world, bad):
    with pytest.raises(ValueError, match="actor_es"):
        _run_es(world, replace(_es_cfg(world), **bad))
