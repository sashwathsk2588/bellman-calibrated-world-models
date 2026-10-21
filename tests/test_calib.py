from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import bcwm.calib.errors as errors_mod
from bcwm.calib.errors import ErrInputs, kstep_targets, open_loop_errors
from bcwm.calib.estimator import ConformalCalibrator, fit_error_head, predict_error
from bcwm.config import Config
from bcwm.data.vd4rl import load_episodes, sample_sequences
from bcwm.types import RSSMState, SeqBatch
from bcwm.world_model.rssm import wm_init

ACTION_DIM = 2
STUB_WM = SimpleNamespace(cfg=Config.tiny())  # the stub model functions ignore it; only cfg.gamma is read


# --------------------------------------------------------------------------- targets
def test_kstep_targets_by_hand():
    r = jnp.array([[1., 2., 3.]]); v = jnp.array([[10., 20., 30.]])
    out = kstep_targets(r, v, 0.5)
    np.testing.assert_allclose(out[0], [1 + 0.5*10, 1 + 0.5*2 + 0.25*20, 1 + 1 + 0.75 + 0.125*30])


def test_kstep_targets_batched_and_gamma_one():
    r = jnp.array([[1., 1., 1.], [0., 2., 0.]]); v = jnp.array([[5., 5., 5.], [1., 1., 1.]])
    out = kstep_targets(r, v, 1.0)
    np.testing.assert_allclose(out, [[6., 7., 8.], [1., 3., 3.]])


# --------------------------------------------------------------------------- conformal
def test_conformal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    pred = rng.uniform(0.5, 2, (4000, 3)); err = pred * rng.exponential(1, (4000, 3))
    cal = ConformalCalibrator.fit(pred[:2000], err[:2000], alpha=0.1)
    assert ((err[2000:] <= pred[2000:] * cal.q).mean(0) >= 0.88).all()


def test_conformal_is_calibrated_per_k_with_different_scales():
    rng = np.random.default_rng(1)
    pred = rng.uniform(0.5, 2, (6000, 2))
    err = pred * rng.exponential(1, (6000, 2)) * np.array([1.0, 10.0])  # k=2 errors 10x larger
    cal = ConformalCalibrator.fit(pred[:3000], err[:3000], alpha=0.1)
    q = np.asarray(cal.q)
    assert q[1] > 5 * q[0]
    cov = (err[3000:] <= pred[3000:] * q).mean(0)
    assert (cov >= 0.88).all() and (cov <= 0.93).all()


def test_conformal_rejects_alpha_outside_unit_interval():
    one = np.ones((9, 1))
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            ConformalCalibrator.fit(one, one, bad)


@pytest.mark.parametrize("M, alpha, expected", [(9, 0.7, 3.0), (19, 0.95, 1.0)])
def test_conformal_rank_is_robust_to_float_rounding(M, alpha, expected):
    # In floats (M+1)*(1-alpha) is 3.0000000000000004 / 1.0000000000000009, so a bare ceil would
    # pick rank 4 / 2 instead of the exact 3 / 1. Scores are 1..M, so q equals the rank.
    err = np.arange(1., M + 1)[:, None]
    cal = ConformalCalibrator.fit(np.ones_like(err), err, alpha=alpha)
    np.testing.assert_allclose(cal.q, [expected])


def test_conformal_quantile_rank_by_hand():
    # scores 1..9 (pred = 1), alpha = 0.2: ceil(10 * 0.8) = 8th smallest = 8
    err = np.arange(1., 10.)[:, None]
    cal = ConformalCalibrator.fit(np.ones_like(err), err, alpha=0.2)
    np.testing.assert_allclose(cal.q, [8.0])
    # too few points for the requested level: rank > M -> infinite quantile
    small = ConformalCalibrator.fit(np.ones((3, 1)), np.ones((3, 1)), alpha=0.1)
    assert np.isinf(np.asarray(small.q)).all()


def test_conformal_zero_prediction_guard_and_jit_pytree():
    pred = np.array([[0.0, 1.0]] * 20); err = np.array([[0.0, 2.0]] * 20)
    cal = ConformalCalibrator.fit(pred, err, alpha=0.1)
    assert np.isfinite(np.asarray(cal.q)).all()           # 0 / 0 must not give nan
    up = jax.jit(lambda c, p, k: c.upper(p, k))           # calibrator is a pytree; k traced
    out = up(cal, jnp.array([0.0, 1.0, 2.0]), 2)
    np.testing.assert_allclose(out, np.array([0.0, 1.0, 2.0]) * 2.0, atol=1e-5)
    assert np.isfinite(np.asarray(up(cal, jnp.zeros(3), 1))).all()


# --------------------------------------------------------------------------- error head
def test_error_head_learns_k_and_input_dependence_and_jits():
    cfg = replace(Config.tiny(), H_max=3, head_steps=600)
    rng = np.random.default_rng(0)
    M, K, D = 256, 3, 6
    f = rng.normal(size=(M, K, D)).astype(np.float32)
    a = rng.normal(size=(M, K, ACTION_DIM)).astype(np.float32)
    scale = np.exp(f[..., 0])                              # depends on the latent...
    err = scale * np.array([1., 4., 16.]) * rng.lognormal(0, 0.1, (M, K))  # ...and on k
    head = fit_error_head(ErrInputs(f, a), err, cfg, jax.random.PRNGKey(0))
    pred = jax.jit(lambda h, ff, aa, k: predict_error(h, ff, aa, k))
    got = np.stack([np.asarray(pred(head, f[:, k], a[:, k], k + 1)) for k in range(K)], 1)
    assert got.shape == (M, K) and (got > 0).all()
    corr = np.corrcoef(np.log(got).ravel(), np.log(err).ravel())[0, 1]
    assert corr > 0.9
    assert got[:, 2].mean() > 2 * got[:, 0].mean()         # larger horizon -> larger predicted error
    # k as an array agrees with k as an int
    karr = predict_error(head, f[:, 1], a[:, 1], jnp.full((M,), 2))
    np.testing.assert_allclose(karr, got[:, 1], rtol=1e-5)


# --------------------------------------------------------------------------- open-loop errors
def _stub_model(monkeypatch, bias=0.0):
    """Deterministic world: latent = running sum of integer actions; reward and image are exact
    functions of the latent. With bias=0 the prior equals the posterior (a perfect model)."""
    def observe(wm, batch, key):
        a = jnp.asarray(batch.action, jnp.float32).at[:, 0].set(0.0)
        deter = jnp.cumsum(a, axis=1)
        z = RSSMState(deter, jnp.zeros(deter.shape[:2] + (1, 1)), jnp.zeros(deter.shape[:2] + (1, 1)))
        return z, z

    def img_step(wm, state, action, key):
        return state._replace(deter=state.deter + action + bias)

    reward_head = lambda wm, f: f[..., :ACTION_DIM].sum(-1)
    decode = lambda wm, f: jnp.broadcast_to(
        (f[..., :ACTION_DIM].sum(-1) % 256 / 255.0 - 0.5)[..., None, None, None], f.shape[:-1] + (4, 4, 3))
    for name, fn in dict(observe=observe, img_step=img_step, reward_head=reward_head, decode=decode).items():
        monkeypatch.setattr(errors_mod, name, fn)


def _stub_segs(B=5, K=4, seed=0, burn_in=0, action=None):
    """Windows of length burn_in + K + 1 consistent with the stub world (latent = cumsum of actions)."""
    L = burn_in + K + 1
    if action is None:
        action = np.random.default_rng(seed).integers(0, 2, (B, L, ACTION_DIM)).astype(np.float32)
    B = action.shape[0]
    deter = np.cumsum(np.concatenate([np.zeros_like(action[:, :1]), action[:, 1:]], 1), 1)
    z = deter.sum(-1)
    first = np.zeros((B, L), bool); first[:, 0] = True
    return SeqBatch(image=np.broadcast_to((z % 256).astype(np.uint8)[..., None, None, None], (B, L, 4, 4, 3)).copy(),
                    action=action, reward=z.astype(np.float32), discount=np.ones((B, L), np.float32),
                    is_first=first, is_last=np.zeros((B, L), bool))


@pytest.mark.parametrize("burn_in", [0, 3])
@pytest.mark.parametrize("kind", ["bellman", "pixel"])
def test_errors_zero_for_perfect_model(monkeypatch, kind, burn_in):
    _stub_model(monkeypatch)
    segs = _stub_segs(burn_in=burn_in)
    value_fn = lambda f: 0.3 * f[..., 0] - 0.1 * f[..., 1]
    _, err = open_loop_errors(STUB_WM, value_fn, segs, 4, kind, jax.random.PRNGKey(0), burn_in)
    assert err.shape == (5, 4)
    assert float(jnp.abs(err).max()) < 1e-5


@pytest.mark.parametrize("burn_in", [0, 3])
def test_errors_positive_and_grow_with_biased_model(monkeypatch, burn_in):
    _stub_model(monkeypatch, bias=0.5)
    segs = _stub_segs(burn_in=burn_in)
    key = jax.random.PRNGKey(0)
    _, bell = open_loop_errors(STUB_WM, lambda f: 0.0 * f[..., 0], segs, 4, "bellman", key, burn_in)
    _, pix = open_loop_errors(STUB_WM, lambda f: 0.0 * f[..., 0], segs, 4, "pixel", key, burn_in)
    assert (np.asarray(bell) > 0.1).all()
    assert (np.diff(np.asarray(pix).mean(0)) > 0).all()


@pytest.mark.parametrize("burn_in", [0, 3])
def test_err_inputs_pair_each_step_with_its_incoming_latent_and_action(monkeypatch, burn_in):
    _stub_model(monkeypatch)
    segs = _stub_segs(burn_in=burn_in)
    b = burn_in
    inp, _ = open_loop_errors(STUB_WM, lambda f: f[..., 0], segs, 4, "bellman", jax.random.PRNGKey(0), b)
    a = np.asarray(segs.action)
    np.testing.assert_allclose(inp.action, a[:, b + 1:b + 5])              # action[b+k] enters step k
    deter = np.cumsum(np.concatenate([np.zeros_like(a[:, :1]), a[:, 1:]], 1), 1)
    np.testing.assert_allclose(inp.feat_prev[..., :ACTION_DIM], deter[:, b:b + 4])  # feat(z_{b+k-1})


def test_burn_in_prefix_changes_only_the_start_state_not_the_indexing(monkeypatch):
    """Two windows share their last K + 1 actions and differ in the burn-in prefix: the action inputs
    and the errors (zero for a perfect model) are identical, and the start latents differ by exactly
    the cumulative effect of the changed prefix."""
    _stub_model(monkeypatch)
    b, K = 3, 4
    base = _stub_segs(B=6, K=K, burn_in=b, seed=1)
    prefix = np.asarray(base.action).copy()
    prefix[:, 1:b + 1] = 1.0 - prefix[:, 1:b + 1]                        # flip the burn-in actions only
    other = _stub_segs(action=prefix, K=K, burn_in=b)
    value_fn = lambda f: 0.3 * f[..., 0] - 0.1 * f[..., 1]
    key = jax.random.PRNGKey(0)
    inp_a, err_a = open_loop_errors(STUB_WM, value_fn, base, K, "bellman", key, b)
    inp_b, err_b = open_loop_errors(STUB_WM, value_fn, other, K, "bellman", key, b)
    np.testing.assert_array_equal(inp_a.action, inp_b.action)
    np.testing.assert_array_equal(inp_a.action, np.asarray(base.action)[:, b + 1:])
    assert float(jnp.abs(err_a).max()) < 1e-5 and float(jnp.abs(err_b).max()) < 1e-5
    shift = (prefix[:, 1:b + 1] - np.asarray(base.action)[:, 1:b + 1]).sum(1)          # [B, A]
    np.testing.assert_allclose(np.asarray(inp_b.feat_prev - inp_a.feat_prev)[..., :ACTION_DIM],
                               np.broadcast_to(shift[:, None], (6, K, ACTION_DIM)), atol=1e-5)
    assert np.abs(shift).sum() > 0                                       # the prefixes really differ


def test_open_loop_errors_validates_segment_length_against_burn_in(monkeypatch):
    _stub_model(monkeypatch)
    segs = _stub_segs(burn_in=3)                                         # length 8 = 3 + 4 + 1
    key = jax.random.PRNGKey(0)
    with pytest.raises(ValueError, match="burn_in"):
        open_loop_errors(STUB_WM, lambda f: f[..., 0], segs, 4, "bellman", key)             # burn_in = 0 expects 5
    with pytest.raises(ValueError, match="burn_in"):
        open_loop_errors(STUB_WM, lambda f: f[..., 0], segs, 4, "bellman", key, 2)
    with pytest.raises(ValueError, match="burn_in"):
        open_loop_errors(STUB_WM, lambda f: f[..., 0], segs, 4, "bellman", key, -1)


# ---- real RSSM (tiny) on the synthetic dataset
@pytest.fixture(scope="module")
def tiny_wm():
    return wm_init(Config.tiny(), jax.random.PRNGKey(0), ACTION_DIM)


@pytest.mark.parametrize("burn_in", [0, 2])
def test_error_shapes_and_segments_within_episodes(synthetic_dataset, tiny_wm, burn_in):
    cfg = tiny_wm.cfg
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    K = 3
    segs = sample_sequences(eps, 6, burn_in + K + 1, np.random.default_rng(0))
    # a window never crosses an episode boundary: no interior is_first / is_last
    assert not segs.is_first[:, 1:].any() and not segs.is_last[:, :-1].any()
    D = cfg.deter + cfg.stoch * cfg.classes
    value_fn = lambda f: f[..., 0]
    for kind in ("bellman", "pixel"):
        inp, err = open_loop_errors(tiny_wm, value_fn, segs, K, kind, jax.random.PRNGKey(1), burn_in)
        assert inp.feat_prev.shape == (6, K, D) and inp.action.shape == (6, K, ACTION_DIM)
        assert err.shape == (6, K)
        assert np.isfinite(np.asarray(err)).all() and (np.asarray(err) >= 0).all()
        np.testing.assert_allclose(inp.action, segs.action[:, burn_in + 1:])


@pytest.mark.parametrize("kind", ["bellman", "pixel"])
def test_open_loop_errors_are_pure_targets_no_gradient_to_wm(synthetic_dataset, tiny_wm, kind):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    segs = sample_sequences(eps, 4, 4, np.random.default_rng(0))
    D = Config.tiny().deter + Config.tiny().stoch * Config.tiny().classes
    w = jnp.arange(D, dtype=jnp.float32) * 1e-3
    def loss(wm):
        inp, err = open_loop_errors(wm, lambda f: f @ w, segs, 3, kind, jax.random.PRNGKey(0))
        return err.sum() + inp.feat_prev.sum() + inp.action.sum()
    assert float(loss(tiny_wm)) != 0.0
    leaves = jax.tree_util.tree_leaves(jax.grad(loss)(tiny_wm))
    assert leaves and all(float(jnp.abs(g).max()) == 0.0 for g in leaves)


def test_open_loop_errors_jit_with_closed_over_value_fn(synthetic_dataset, tiny_wm):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    segs = sample_sequences(eps, 4, 4, np.random.default_rng(0))
    w = jnp.arange(Config.tiny().deter + Config.tiny().stoch * Config.tiny().classes, dtype=jnp.float32) * 1e-3
    value_fn = lambda f: f @ w
    fn = jax.jit(lambda wm, s, key: open_loop_errors(wm, value_fn, s, 3, "bellman", key))
    inp, err = fn(tiny_wm, segs, jax.random.PRNGKey(0))
    _, err_eager = open_loop_errors(tiny_wm, value_fn, segs, 3, "bellman", jax.random.PRNGKey(0))
    np.testing.assert_allclose(err, err_eager, rtol=1e-4, atol=1e-5)
