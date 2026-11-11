import time
from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import bcwm.stopping.ensemble as ens_mod
import bcwm.agent.recalib as recalib
from bcwm.calib.estimator import ConformalCalibrator, fit_error_head, predict_error
from bcwm.calib.errors import ErrInputs
from bcwm.config import Config
from bcwm.data.vd4rl import load_episodes
from bcwm.stopping import StopSignal, ens_disagreement, match_threshold, train_dyn_ensemble
from bcwm.stopping.ensemble import ens_predict
from bcwm.types import RSSMState
from bcwm.world_model.rssm import WMParams, wm_init

ACTION_DIM = 2


# --------------------------------------------------------------------------- match_threshold
def _len_fn(scores, increasing=True):
    """Rollout length = steps survived before the first score above the threshold (so lengths
    grow with the threshold), or the mirrored rule when increasing=False. Plain NumPy: the
    matcher must not assume a jitted callable."""
    def fn(thr):
        ok = scores <= thr if increasing else scores >= thr
        return np.cumprod(ok, axis=1).sum(axis=1).astype(np.float32)
    return fn


@pytest.mark.parametrize("increasing", [True, False])
@pytest.mark.parametrize("target", [1.5, 2.5, 3.7])
def test_match_threshold_hits_target_on_uniform_scores(increasing, target):
    scores = np.random.default_rng(0).uniform(0, 1, (4000, 5))
    fn = _len_fn(scores, increasing)
    thr = match_threshold(fn, target, 0.0, 1.0, tol=0.05)
    assert 0.0 <= thr <= 1.0
    assert abs(float(np.mean(fn(thr))) - target) <= 0.05


def test_match_threshold_accepts_jax_arrays_and_returns_float():
    scores = jnp.asarray(np.random.default_rng(1).uniform(0, 1, (2000, 4)))
    fn = lambda t: jnp.cumprod(scores <= t, axis=1).sum(axis=1).astype(jnp.float32)
    thr = match_threshold(fn, 2.0, 0.0, 1.0)
    assert isinstance(thr, float)
    assert abs(float(fn(thr).mean()) - 2.0) <= 0.05


def test_match_threshold_constant_fn_raises_fast():
    calls = []
    def fn(thr):
        calls.append(thr)
        return np.full(8, 3.0)
    t0 = time.perf_counter()
    with pytest.raises(ValueError):
        match_threshold(fn, 2.0, 0.0, 1.0)
    assert time.perf_counter() - t0 < 1.0
    assert len(calls) == 2  # only the two bracket checks; no bisection on an unreachable target


def test_match_threshold_constant_fn_at_target_returns():
    assert match_threshold(lambda t: np.full(8, 3.0), 3.0, 0.0, 1.0) in (0.0, 1.0)


@pytest.mark.parametrize("target", [0.5, 5.5])
def test_match_threshold_target_outside_bracket_raises_before_bisecting(target):
    calls = []
    fn = lambda t: (calls.append(t), np.array([1.0, 5.0]) * (0.5 + t))[1]  # means 1.5 -> 4.5 on [0, 1]
    with pytest.raises(ValueError, match="outside"):
        match_threshold(fn, target, 0.0, 1.0)
    assert len(calls) == 2


def test_match_threshold_raises_after_max_iter_without_convergence():
    # one sample, lengths jump 1 -> 5 at 0.5: the mean never comes within tol of 3
    calls = []
    def fn(thr):
        calls.append(thr)
        return np.array([1.0 if thr < 0.5 else 5.0])
    with pytest.raises(ValueError, match="converge"):
        match_threshold(fn, 3.0, 0.0, 1.0, max_iter=12)
    assert len(calls) == 2 + 12


def test_match_threshold_rejects_bad_arguments():
    fn = lambda t: np.ones(3)
    with pytest.raises(ValueError):
        match_threshold(fn, 1.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        match_threshold(fn, 1.0, 0.0, 1.0, tol=0.0)
    with pytest.raises(ValueError):  # NaN lengths never satisfy the bracket
        match_threshold(lambda t: np.full(3, np.nan), 1.0, 0.0, 1.0)


# --------------------------------------------------------------------------- StopSignal
@pytest.fixture(scope="module")
def parts():
    """A real error head, calibrator and a random ensemble on a toy latent space."""
    cfg = replace(Config.tiny(), H_max=3, head_steps=50)
    rng = np.random.default_rng(0)
    M, K, D = 64, 3, 6
    f = rng.normal(size=(M, K, D)).astype(np.float32)
    a = rng.normal(size=(M, K, ACTION_DIM)).astype(np.float32)
    err = np.exp(f[..., 0]) * np.array([1.0, 2.0, 4.0])
    head = fit_error_head(ErrInputs(f, a), err, cfg, jax.random.PRNGKey(0))
    pred = np.stack([np.asarray(predict_error(head, f[:, k], a[:, k], k + 1)) for k in range(K)], 1)
    calib = ConformalCalibrator.fit(pred, err, 0.2)
    ens = _random_ens(cfg, D, ACTION_DIM, jax.random.PRNGKey(1))
    return SimpleNamespace(cfg=cfg, head=head, calib=calib, ens=ens, f=jnp.asarray(f[:, 0]),
                           a=jnp.asarray(a[:, 0]))


def _random_ens(cfg, D, A, key):
    return ens_mod.init_ensemble(cfg, D, A, key)


@pytest.mark.parametrize("kind", ["calibrated_bellman", "calibrated_pixel"])
def test_calibrated_score_is_upper_of_predicted_error(parts, kind):
    sig = StopSignal(kind, head=parts.head, calib=parts.calib)
    for k in (1, 2, 3):
        want = parts.calib.upper(predict_error(parts.head, parts.f, parts.a, k), k)
        np.testing.assert_allclose(sig.score(parts.f, parts.a, k), want, rtol=1e-6)


def test_raw_bellman_score_is_uncalibrated_prediction(parts):
    sig = StopSignal("raw_bellman", head=parts.head)
    np.testing.assert_allclose(sig.score(parts.f, parts.a, 2),
                               predict_error(parts.head, parts.f, parts.a, 2), rtol=1e-6)


def test_ensemble_score_is_disagreement(parts):
    sig = StopSignal("ensemble", ens=parts.ens)
    np.testing.assert_allclose(sig.score(parts.f, parts.a, 1),
                               ens_disagreement(parts.ens, parts.f, parts.a), rtol=1e-6)


def test_fixed_scores_are_all_zero(parts):
    out = StopSignal("fixed").score(parts.f, parts.a, 3)
    assert out.shape == parts.f.shape[:1] and out.dtype == jnp.float32
    assert float(jnp.abs(out).max()) == 0.0


def test_horizon_score_is_step_index(parts):
    for k in (1, 3):
        out = StopSignal("horizon").score(parts.f, parts.a, k)
        assert out.shape == parts.f.shape[:1] and out.dtype == jnp.float32
        np.testing.assert_array_equal(np.asarray(out), np.full(parts.f.shape[0], float(k), np.float32))
    jitted = jax.jit(lambda sig, f, a, k: sig.score(f, a, k))
    np.testing.assert_array_equal(np.asarray(jitted(StopSignal("horizon"), parts.f, parts.a, jnp.int32(2))),
                                  np.full(parts.f.shape[0], 2.0, np.float32))
    with pytest.raises(ValueError, match="head"):
        StopSignal("horizon", head=parts.head)


def test_horizon_thresholds_mean_tracks_t():
    u = np.random.default_rng(0).random(100_000)
    thr = recalib.horizon_thresholds(2.3, u)
    assert thr.shape == u.shape and thr.dtype == np.float32
    assert abs(float(thr.mean()) - 2.3) <= 0.01
    assert set(np.unique(thr)) == {2.0, 3.0}
    np.testing.assert_array_equal(recalib.horizon_thresholds(4.0, u), np.full_like(thr, 4.0))  # integer t: no jitter


def test_horizon_matching_hits_interior_target():
    H_max = 5
    u = np.random.default_rng(1).random(4096)
    len_fn = lambda t: np.minimum(recalib.horizon_thresholds(t, u), H_max)
    thr, warning = recalib.matched_threshold(len_fn, 2.3, np.full((4096, H_max), 5.0))
    assert warning is None and abs(len_fn(thr).mean() - 2.3) <= 0.05


@pytest.mark.parametrize("target", [0.0, 5.0])
def test_fixed_arm_target_at_endpoints_falls_back_with_warning(target):
    """Review Focus 3: at the ends of [0, 1.01 * H_max] matching never raises. Mean length 0 is reached
    exactly at lo = 0 and H_max at hi = 1.01 * H_max, so these two targets are returned at an endpoint
    (no warning needed); a target beyond the reachable range falls back to the nearest endpoint with a warning."""
    H_max = 5
    u = np.random.default_rng(1).random(4096)
    len_fn = lambda t: np.minimum(recalib.horizon_thresholds(t, u), H_max)
    scores = np.full((4096, H_max), float(H_max))
    thr, warning = recalib.matched_threshold(len_fn, target, scores)
    assert thr == (0.0 if target == 0.0 else pytest.approx(1.01 * H_max))
    assert warning is None and abs(len_fn(thr).mean() - target) <= 0.05
    beyond = -1.0 if target == 0.0 else H_max + 1.0
    thr, warning = recalib.matched_threshold(len_fn, beyond, scores)
    assert thr == (0.0 if target == 0.0 else pytest.approx(1.01 * H_max)) and "fell back" in warning


@pytest.mark.parametrize("kind, kwargs, missing", [
    ("calibrated_bellman", dict(calib="c"), "head"),
    ("calibrated_pixel", dict(head="h"), "calib"),
    ("raw_bellman", {}, "head"),
    ("ensemble", {}, "ens"),
])
def test_missing_field_raises_clear_error(kind, kwargs, missing):
    with pytest.raises(ValueError, match=missing):
        StopSignal(kind, **kwargs)


def test_unknown_kind_and_unused_fields_raise(parts):
    with pytest.raises(ValueError, match="kind"):
        StopSignal("nope")
    with pytest.raises(ValueError, match="ens"):
        StopSignal("fixed", ens=parts.ens)
    with pytest.raises(ValueError, match="calib"):
        StopSignal("raw_bellman", head=parts.head, calib=parts.calib)


def test_stop_signal_is_frozen_pytree_usable_under_jit(parts):
    sig = StopSignal("calibrated_bellman", head=parts.head, calib=parts.calib)
    with pytest.raises(Exception):
        sig.kind = "fixed"
    leaves, treedef = jax.tree_util.tree_flatten(sig)
    assert all(isinstance(x, jnp.ndarray) for x in leaves) and leaves
    assert jax.tree_util.tree_unflatten(treedef, leaves).kind == "calibrated_bellman"
    score = jax.jit(lambda s, f, a, k: s.score(f, a, k))  # signal and traced k both cross the jit
    np.testing.assert_allclose(score(sig, parts.f, parts.a, 2), sig.score(parts.f, parts.a, 2), rtol=1e-5)
    # kinds with no arrays are pytrees with no leaves, and the kind picks the traced branch
    assert jax.tree_util.tree_leaves(StopSignal("fixed")) == []
    assert float(jnp.abs(jax.jit(lambda s, f, a: s.score(f, a, 1))(StopSignal("fixed"), parts.f, parts.a)).max()) == 0.0
    ens_sig = StopSignal("ensemble", ens=parts.ens)
    np.testing.assert_allclose(jax.jit(lambda s, f, a: s.score(f, a, 1))(ens_sig, parts.f, parts.a),
                               ens_sig.score(parts.f, parts.a, 1), rtol=1e-5)


# --------------------------------------------------------------------------- ensemble
def _stub_observe(monkeypatch):
    """Deterministic latents: z_t = sum of action[1..t]. So z_{t+1} = z_t + action[t+1] exactly."""
    def observe(wm, batch, key):
        a = jnp.asarray(batch.action, jnp.float32).at[:, 0].set(0.0)
        deter = jnp.cumsum(a, axis=1)
        z = RSSMState(deter, jnp.zeros(deter.shape[:2] + (1, 1)), jnp.zeros(deter.shape[:2] + (1, 1)))
        return z, z
    monkeypatch.setattr(ens_mod, "observe", observe)


def test_ensemble_learns_next_latent_from_latent_and_following_action(synthetic_dataset, monkeypatch):
    """Pins the Dreamer alignment: the input action is action[t+1], not action[t]."""
    _stub_observe(monkeypatch)
    cfg = replace(Config.tiny(), ens_steps=1500, seq_len=8, wm_batch=8, n_heads=3)
    wm = WMParams(None, cfg)
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    ens = train_dyn_ensemble(cfg, wm, eps, jax.random.PRNGKey(0))
    # fresh latents / actions: z' = z + a is the truth, and a model using the wrong action would be off by O(1)
    rng = np.random.default_rng(5)
    z = rng.normal(size=(64, ACTION_DIM)).astype(np.float32)
    a = rng.uniform(-1, 1, (64, ACTION_DIM)).astype(np.float32)
    # agent_feat of the stub latent: deter, then softmax over its single class = 1 (R14)
    pred = np.asarray(ens_predict(ens, jnp.asarray(np.concatenate([z, np.ones((64, 1), np.float32)], -1)),
                                  jnp.asarray(a)))
    assert pred.shape == (3, 64, ACTION_DIM + 1)
    mse = ((pred[..., :ACTION_DIM] - (z + a)) ** 2).mean()
    assert mse < 0.05, mse
    assert np.var(a) > 0.2  # the action actually matters here


def test_ensemble_heads_have_distinct_inits(parts):
    out = np.asarray(ens_predict(parts.ens, parts.f, parts.a))
    assert out.shape[0] == parts.cfg.n_heads
    assert all(np.abs(out[0] - out[i]).max() > 1e-4 for i in range(1, out.shape[0]))


def test_train_requires_at_least_two_heads(synthetic_dataset):
    cfg = replace(Config.tiny(), n_heads=1)
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    with pytest.raises(ValueError, match="n_heads"):
        train_dyn_ensemble(cfg, WMParams(None, cfg), eps, jax.random.PRNGKey(0))


def test_real_rssm_ensemble_trains_and_leaves_wm_untouched(synthetic_dataset):
    cfg = replace(Config.tiny(), ens_steps=30)
    wm = wm_init(cfg, jax.random.PRNGKey(0), ACTION_DIM)
    before = jax.tree_util.tree_map(np.asarray, wm.net)
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    ens = train_dyn_ensemble(cfg, wm, eps, jax.random.PRNGKey(1))
    D = cfg.deter + cfg.stoch * cfg.classes
    f = jnp.ones((5, D)); a = jnp.zeros((5, ACTION_DIM))
    d = jax.jit(ens_disagreement)(ens, f, a)
    assert d.shape == (5,) and np.isfinite(np.asarray(d)).all() and (np.asarray(d) >= 0).all()
    after = jax.tree_util.tree_map(np.asarray, wm.net)
    assert all(np.array_equal(x, y) for x, y in zip(jax.tree_util.tree_leaves(before),
                                                    jax.tree_util.tree_leaves(after)))


def test_ensemble_disagreement_is_larger_out_of_distribution(synthetic_dataset, monkeypatch):
    _stub_observe(monkeypatch)
    cfg = replace(Config.tiny(), ens_steps=300, seq_len=8, wm_batch=8)
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    ens = train_dyn_ensemble(cfg, WMParams(None, cfg), eps, jax.random.PRNGKey(0))
    # in-distribution latents: running action sums along real windows (std sigma per dim)
    rng = np.random.default_rng(0)
    acts = np.concatenate([e["action"][1:] for e in eps]).astype(np.float32)
    n = len(acts) - 8
    z_in = np.stack([acts[i:i + 4].sum(0) for i in range(n)])
    z_in = np.concatenate([z_in, np.zeros((n, 1), np.float32)], -1)
    a_in = acts[4:4 + n]
    sigma = z_in.std(0).mean() + 1e-3
    direction = rng.normal(size=z_in.shape).astype(np.float32)
    z_out = z_in + 10 * sigma * direction / np.linalg.norm(direction, axis=-1, keepdims=True) * np.sqrt(z_in.shape[1])
    d_in = float(ens_disagreement(ens, jnp.asarray(z_in), jnp.asarray(a_in)).mean())
    d_out = float(ens_disagreement(ens, jnp.asarray(z_out), jnp.asarray(a_in)).mean())
    assert d_out > d_in, (d_in, d_out)
