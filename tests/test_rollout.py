from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import bcwm.agent.rollout as rollout_mod
from bcwm.agent.rollout import ImaginedBatch, imagine_truncated
from bcwm.config import Config
from bcwm.stopping.signals import StopSignal
from bcwm.support.knn import KnnSupport
from bcwm.types import RSSMState
from bcwm.world_model.rssm import agent_feat, wm_init

GAMMA = 0.99
ACTION_DIM = 2
WM = SimpleNamespace()  # the stub model functions ignore it


def _start(deter0):
    d = jnp.asarray(deter0, jnp.float32)[:, None]
    return RSSMState(d, jnp.zeros(d.shape + (1,)), jnp.zeros(d.shape + (1,)))


@pytest.fixture
def stub_wm(monkeypatch):
    """Latent = a counter in `deter` (+1 per imagined step); feat is the counter; reward is `reward_fn`."""
    def install(reward_fn=lambda f: jnp.ones(f.shape[:-1])):
        monkeypatch.setattr(rollout_mod, "img_step", lambda wm, s, a, key: s._replace(deter=s.deter + 1.0))
        monkeypatch.setattr(rollout_mod, "feat", lambda s: s.deter)
        monkeypatch.setattr(rollout_mod, "agent_feat", lambda s: s.deter)
        monkeypatch.setattr(rollout_mod, "reward_head", lambda wm, f: reward_fn(f))
    install()
    return install


class FailFromStep:
    """Stub signal: score 0 before step `k_fail`, 1 from it on."""
    def __init__(self, k_fail):
        self.k_fail = k_fail

    def score(self, f, a, k):
        return jnp.where(k >= self.k_fail, 1.0, 0.0) * jnp.ones(f.shape[:-1])


class CounterScore:
    """Stub signal: the score is the latent counter itself."""
    def score(self, f, a, k):
        return f[..., 0]


class RecordSteps:
    """Stub signal that never fails but reports the (f, a, k) it was called with via a debug callback."""
    def __init__(self, log):
        self.log = log

    def score(self, f, a, k):
        jax.debug.callback(lambda f, a, k: self.log.append((np.asarray(f), np.asarray(a), int(k))), f, a, k)
        return jnp.zeros(f.shape[:-1])


class StubSupport:
    def __init__(self, fn):
        self.fn = fn

    def in_support(self, x):
        return self.fn(x)


def run(signal, threshold=0.0, support=None, start=None, H_max=5, policy_fn=None, q_fn=None, gamma=GAMMA):
    start = _start([0.0, 0.0, 0.0]) if start is None else start
    policy_fn = policy_fn or (lambda f: jnp.concatenate([f, 2 * f], -1))
    q_fn = q_fn or (lambda f: jnp.full(f.shape[:-1], 10.0))
    return imagine_truncated(WM, policy_fn, q_fn, signal, threshold, support, start, H_max, gamma,
                             jax.random.PRNGKey(0))


# ------------------------------------------------------------------ spec tests
def test_all_truncated_gives_zero_weight_and_finite_target(stub_wm):
    b = run(StopSignal(kind="fixed"), threshold=-jnp.inf)
    assert isinstance(b, ImaginedBatch)
    assert (b.length == 0).all() and (b.weight == 0).all() and jnp.isfinite(b.target).all()
    np.testing.assert_allclose(b.target, 10.0)  # q_target(f_0)


def test_fixed_signal_full_horizon(stub_wm):
    b = run(StopSignal(kind="fixed"), threshold=0.0, H_max=7)
    assert (b.length == 7).all() and (b.weight == 1).all()
    assert b.length.dtype == jnp.int32 and b.weight.dtype == jnp.float32


def test_target_matches_manual_sum_for_L2(stub_wm):
    b = run(FailFromStep(3), threshold=0.5)
    assert (b.length == 2).all() and (b.weight == 1).all()
    assert jnp.allclose(b.target, 1 + 0.99 + 0.99 ** 2 * 10)


def test_support_none_equals_always_in_support(stub_wm):
    sig = FailFromStep(4)
    a = run(sig, 0.5, support=None)
    b = run(sig, 0.5, support=StubSupport(lambda x: jnp.ones(x.shape[0], bool)))
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


# ------------------------------------------------------------------ rulings
def test_support_failure_truncates_and_ands_with_score(stub_wm):
    sup = StubSupport(lambda x: x[:, 0] < 2.5)  # key = (f, a): f_0..f_2 in support, f_3 not
    b = run(StopSignal(kind="fixed"), 0.0, support=sup)
    assert (b.length == 3).all()
    # support passes everywhere, score fails at step 2 -> L = 1 (AND of the two conditions)
    b = run(FailFromStep(2), 0.5, support=StubSupport(lambda x: jnp.ones(x.shape[0], bool)))
    assert (b.length == 1).all()
    # score passes everywhere, support fails at once -> L = 0
    b = run(StopSignal(kind="fixed"), 0.0, support=StubSupport(lambda x: jnp.zeros(x.shape[0], bool)))
    assert (b.length == 0).all() and (b.weight == 0).all()


def test_indexing_uses_incoming_pair_and_reward_on_arrival(stub_wm):
    stub_wm(lambda f: f[..., 0])  # reward at f_k equals k + start
    start = _start([0.0, 5.0, 1.0])
    # score at step k is f_{k-1} = start + k - 1, so sample passes while start + k - 1 <= 1.5
    b = run(CounterScore(), 1.5, start=start, q_fn=lambda f: 10.0 * f[..., 0])
    np.testing.assert_array_equal(b.length, [2, 0, 1])
    # sample 0: r_hat_0 = reward(f_1) = 1, r_hat_1 = reward(f_2) = 2, q(f_2) = 20
    # sample 1: L = 0 -> q(f_0) = 50;  sample 2: r_hat_0 = reward(f_1) = 2, q(f_1) = 20
    expected = [1 + GAMMA * 2 + GAMMA ** 2 * 20, 50.0, 2 + GAMMA * 20]
    np.testing.assert_allclose(b.target, expected, rtol=1e-6)
    np.testing.assert_array_equal(b.weight, [1, 0, 1])
    # feat0 / action0 are f_0 and policy(f_0), whatever L is
    np.testing.assert_allclose(b.feat0[:, 0], [0.0, 5.0, 1.0])
    np.testing.assert_allclose(b.action0, np.concatenate([b.feat0, 2 * b.feat0], -1))


def test_agent_side_sees_agent_feat_and_the_reward_head_sees_wm_feat(stub_wm, monkeypatch):
    """Policy, value, signal and support take `agent_feat` (here the counter + 1000); only `reward_head`, a world
    model head, takes the world model's `feat` (the bare counter)."""
    stub_wm(lambda f: f[..., 0])
    monkeypatch.setattr(rollout_mod, "agent_feat", lambda s: s.deter + 1000.0)
    b = run(FailFromStep(99), 0.0, H_max=2, start=_start([0.0]), q_fn=lambda f: f[..., 0])
    np.testing.assert_allclose(b.feat0[:, 0], [1000.0])
    # rewards on arrival at the WM latents 1 and 2, bootstrap q(agent_feat(z_2)) = 1002
    np.testing.assert_allclose(b.target, [1 + GAMMA * 2 + GAMMA ** 2 * 1002.0], rtol=1e-6)


def test_signal_sees_incoming_latent_action_and_one_based_k(stub_wm):
    log = []
    run(RecordSteps(log), 0.0, H_max=3, start=_start([0.0, 10.0]),
        policy_fn=lambda f: f + 100.0)
    jax.effects_barrier()
    log.sort(key=lambda t: t[2])
    assert [k for _, _, k in log] == [1, 2, 3]
    for f, a, k in log:  # step k is scored on (f_{k-1}, policy(f_{k-1}))
        np.testing.assert_allclose(f[:, 0], [k - 1.0, 10.0 + k - 1.0])
        np.testing.assert_allclose(a, f + 100.0)


def test_mean_length_nondecreasing_in_threshold(stub_wm):
    start = _start(np.linspace(0.0, 6.0, 12))
    means = [float(run(CounterScore(), t, start=start, H_max=6).length.mean()) for t in np.linspace(-1, 12, 27)]
    assert np.all(np.diff(means) >= 0) and means[0] == 0 and means[-1] == 6


def test_fresh_rng_key_per_step(stub_wm, monkeypatch):
    keys = []
    def img_step(wm, s, a, key):
        jax.debug.callback(lambda k: keys.append(tuple(np.asarray(jax.random.key_data(k) if jnp.issubdtype(k.dtype, jax.dtypes.prng_key) else k))), key)
        return s._replace(deter=s.deter + 1.0)
    monkeypatch.setattr(rollout_mod, "img_step", img_step)
    run(StopSignal(kind="fixed"), 0.0, H_max=4)
    jax.effects_barrier()
    assert len(keys) == 4 and len(set(keys)) == 4


def test_batch_is_stop_gradient_and_world_model_gets_no_gradient(stub_wm, monkeypatch):
    # reward depends on a differentiable parameter; nothing in the batch may carry gradient to it
    monkeypatch.setattr(rollout_mod, "reward_head", lambda wm, f: wm.w * jnp.ones(f.shape[:-1]))
    def loss(w, shift):
        b = imagine_truncated(SimpleNamespace(w=w), lambda f: f * shift, lambda f: shift * f[..., 0],
                              StopSignal(kind="fixed"), 0.0, None, _start([1.0, 2.0]), 4, GAMMA,
                              jax.random.PRNGKey(0))
        return b.target.sum() + b.feat0.sum() + b.action0.sum() + b.weight.sum()
    gw, gs = jax.grad(loss, argnums=(0, 1))(jnp.float32(2.0), jnp.float32(3.0))
    assert float(gw) == 0.0 and float(gs) == 0.0


def test_jit_with_static_horizon_and_traced_threshold(stub_wm):
    sig = StopSignal(kind="fixed")
    f = jax.jit(lambda thr, start: imagine_truncated(WM, lambda x: x, lambda x: x[..., 0], sig, thr, None,
                                                     start, 4, GAMMA, jax.random.PRNGKey(0)))
    assert (f(jnp.float32(0.0), _start([0.0, 1.0])).length == 4).all()
    assert (f(jnp.float32(-1.0), _start([0.0, 1.0])).length == 0).all()


# ------------------------------------------------------------------ real RSSM + real KnnSupport
def test_real_rssm_and_knn_support_jit_end_to_end():
    cfg = Config.tiny()
    wm = wm_init(cfg, jax.random.PRNGKey(0), ACTION_DIM)
    B = 5
    start = RSSMState(jnp.zeros((B, cfg.deter)), jnp.zeros((B, cfg.stoch, cfg.classes)),
                      jnp.zeros((B, cfg.stoch, cfg.classes)))
    D = cfg.deter + cfg.stoch * cfg.classes
    rng = np.random.default_rng(0)
    keys = rng.standard_normal((300, D + ACTION_DIM)).astype(np.float32)
    support = KnnSupport.fit(keys[:200], keys[200:], cfg.pca_dim, cfg.knn_k, 0.95)
    policy_fn = lambda f: jnp.tanh(f[:, :ACTION_DIM])
    q_fn = lambda f: f[:, 0]

    @partial(jax.jit, static_argnames=("H_max",))
    def go(wm, support, start, key, H_max):
        return imagine_truncated(wm, policy_fn, q_fn, StopSignal(kind="fixed"), 0.0, support, start, H_max,
                                 cfg.gamma, key)

    b = go(wm, support, start, jax.random.PRNGKey(1), H_max=4)
    assert b.feat0.shape == (B, D) and b.action0.shape == (B, ACTION_DIM)
    assert b.target.shape == (B,) and b.length.shape == (B,) and b.weight.shape == (B,)
    assert jnp.isfinite(b.target).all() and ((b.length >= 0) & (b.length <= 4)).all()
    np.testing.assert_array_equal(b.weight, (b.length > 0).astype(np.float32))
    np.testing.assert_allclose(b.feat0, agent_feat(start))  # the agent's features, not the sampled code (R14)
    # an always-failing support (threshold -inf) truncates every rollout at once
    dead = support.replace(threshold=jnp.float32(-jnp.inf))
    assert (go(wm, dead, start, jax.random.PRNGKey(1), H_max=4).length == 0).all()
