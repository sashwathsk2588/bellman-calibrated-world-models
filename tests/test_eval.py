from types import SimpleNamespace

import flax.struct
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import write_synthetic_dataset

import bcwm.eval.diagnostic as diagnostic
import bcwm.eval.evaluate as evaluate_mod
from bcwm.agent.latents import encode_episodes
from bcwm.agent.td3bc import AgentContext, init_train_state
from bcwm.calib.errors import ErrInputs
from bcwm.calib.estimator import ConformalCalibrator, fit_error_head
from bcwm.config import Config
from bcwm.data.vd4rl import load_episodes, split_episodes
from bcwm.envs.dmc import normalized_score
from bcwm.eval.diagnostic import (checkpoint_metrics, rho_diff_ci, rho_diff_ci_clustered, spearman_ci,
                                  spearman_ci_clustered)
from bcwm.eval.evaluate import EvalResult, evaluate
from bcwm.stopping import train_dyn_ensemble
from bcwm.types import SeqBatch
from bcwm.types import RSSMState
from bcwm.world_model.rssm import agent_feat, feat, obs_step, wm_init

ACTION_DIM = 2
KEY = jax.random.PRNGKey
REWARDS = [0.5, 1.0, 0.25, 0.75, 0.0, 2.0]


# --------------------------------------------------------------------------- statistics
def test_spearman_ci_is_one_on_a_monotone_transform():
    x = np.random.default_rng(0).normal(size=100)
    rho, lo, hi = spearman_ci(x, np.exp(3 * x) + 5.0)
    assert rho == pytest.approx(1.0) and lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_spearman_ci_is_near_zero_on_independent_data_and_brackets_rho():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=2000), rng.normal(size=2000)
    rho, lo, hi = spearman_ci(x, y, n_boot=500)
    assert abs(rho) < 0.15
    assert lo < rho < hi and lo < 0 < hi


def test_spearman_ci_is_deterministic_in_seed_and_handles_ties():
    rng = np.random.default_rng(2)
    x = rng.integers(0, 3, 60).astype(float)  # heavy ties
    y = x + rng.normal(size=60)
    assert spearman_ci(x, y, 200, seed=4) == spearman_ci(x, y, 200, seed=4)
    assert spearman_ci(x, y, 200, seed=4) != spearman_ci(x, y, 200, seed=5)


@pytest.mark.parametrize("bad", [([1.0, 2.0], [1.0, 2.0, 3.0]), ([1.0, 2.0], [1.0, 2.0]),
                                 ([1.0, 2.0, np.nan], [1.0, 2.0, 3.0])])
def test_spearman_ci_rejects_bad_inputs(bad):
    with pytest.raises(ValueError):
        spearman_ci(*bad)


def test_rho_diff_ci_positive_when_x1_tracks_y_and_x2_is_noise():
    rng = np.random.default_rng(3)
    y = rng.normal(size=200)
    diff, lo, hi = rho_diff_ci(np.exp(y), rng.normal(size=200), y, n_boot=500)
    assert lo > 0 and lo < diff < hi + 1e-12
    assert diff > 0.9


def test_rho_diff_ci_is_zero_for_identical_predictors():
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=80), rng.normal(size=80)
    diff, lo, hi = rho_diff_ci(x, x, y, n_boot=200)
    assert diff == 0.0 and lo == 0.0 and hi == 0.0


def _runs(n_runs=6, per_run=5, seed=5):
    """Checkpoints pooled from `n_runs` runs: x, y and string run labels like the study's."""
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"ours/cheetah_run/medium/{i}" for i in range(n_runs)], per_run)
    return rng.normal(size=n_runs * per_run), rng.normal(size=n_runs * per_run), groups


def test_clustered_point_estimate_equals_row_estimate():
    x, y, groups = _runs()
    assert spearman_ci_clustered(x, y, groups, n_boot=100)[0] == spearman_ci(x, y, n_boot=100)[0]


def test_clustered_ci_is_wider_when_rows_are_duplicated_within_runs():
    rng = np.random.default_rng(6)
    x6, y6 = rng.normal(size=6), rng.normal(size=6)
    x, y, groups = np.repeat(x6, 10), np.repeat(y6, 10), np.repeat(np.arange(6), 10)
    _, lo_r, hi_r = spearman_ci(x, y, n_boot=500)
    _, lo_c, hi_c = spearman_ci_clustered(x, y, groups, n_boot=500)
    assert hi_c - lo_c > hi_r - lo_r


def test_clustered_needs_two_groups():
    x, y, _ = _runs()
    with pytest.raises(ValueError, match="2 groups"):
        spearman_ci_clustered(x, y, np.zeros(x.size, int))
    with pytest.raises(ValueError, match="2 groups"):
        rho_diff_ci_clustered(x, x, y, ["only"] * x.size)


def test_clustered_rejects_bad_inputs():
    x, y, groups = _runs()
    with pytest.raises(ValueError, match="length"):
        spearman_ci_clustered(x, y, groups[:-1])
    with pytest.raises(ValueError, match="NaN"):
        spearman_ci_clustered(np.where(np.arange(x.size) == 0, np.nan, x), y, groups)


def test_clustered_ci_is_deterministic_in_seed_and_brackets_rho():
    x, y, groups = _runs(seed=7)
    a = spearman_ci_clustered(x, y, groups, 200, seed=4)
    assert a == spearman_ci_clustered(x, y, groups, 200, seed=4)
    assert a != spearman_ci_clustered(x, y, groups, 200, seed=5)
    assert a[1] <= a[2]


def test_clustered_diff_uses_paired_draws():
    x, y, groups = _runs(seed=8)
    assert rho_diff_ci_clustered(x, x, y, groups, n_boot=200) == (0.0, 0.0, 0.0)


def test_clustered_diff_point_estimate_equals_row_estimate():
    rng = np.random.default_rng(9)
    x1, x2, y, groups = *(rng.normal(size=(3, 30))), np.repeat(np.arange(6), 5)
    assert rho_diff_ci_clustered(x1, x2, y, groups, n_boot=50)[0] == rho_diff_ci(x1, x2, y, n_boot=50)[0]


# --------------------------------------------------------------------------- fake environment
class FakeEnv:
    """Deterministic 64x64x3 uint8 frames, a fixed reward sequence, a fixed episode length."""
    action_dim = ACTION_DIM

    def __init__(self, task, seed, action_repeat=2):
        self.task, self.seed, self.action_repeat = task, seed, action_repeat
        self.t = 0

    def _frame(self):
        return np.random.default_rng(100 + self.t).integers(0, 256, (64, 64, 3), dtype=np.uint8)

    def reset(self):
        self.t = 0
        return self._frame()

    def step(self, a):
        assert np.asarray(a).shape == (ACTION_DIM,) and np.all(np.abs(a) <= 1.0)
        r = REWARDS[self.t]
        self.t += 1
        return self._frame(), r, self.t == len(REWARDS)


def fake_env_factory(task, seed, action_repeat=2):
    return FakeEnv(task, seed, action_repeat)


@flax.struct.dataclass
class StubAgent:
    """`value` is the q_min the stub reports; the policy is all zeros."""
    value: jnp.ndarray


@pytest.fixture(scope="module")
def cfg():
    return Config.tiny()


@pytest.fixture(scope="module")
def wm(cfg):
    return wm_init(cfg, KEY(0), ACTION_DIM)


@pytest.fixture(scope="module")
def agent(cfg, wm):
    D = cfg.deter + cfg.stoch * cfg.classes
    return init_train_state(cfg, KEY(1), D, ACTION_DIM).params


# --------------------------------------------------------------------------- evaluate
def test_gap_is_zero_when_q_min_is_the_exact_discounted_return(cfg, wm, monkeypatch):
    exact = sum(cfg.gamma ** t * r for t, r in enumerate(REWARDS))
    monkeypatch.setattr(evaluate_mod, "act", lambda agent, f: jnp.zeros(f.shape[:-1] + (ACTION_DIM,)))
    monkeypatch.setattr(evaluate_mod, "q_min", lambda agent, f, a: jnp.full(f.shape[:-1], agent.value))
    res = evaluate(cfg, "fake_task", wm, StubAgent(jnp.float32(exact)), seed=0, n_episodes=2,
                   env_factory=fake_env_factory)
    assert abs(res.gap) < 1e-3
    assert res.score == pytest.approx(normalized_score(sum(REWARDS)))
    # the gap really is q_min - discounted return: an off-by-0.5 critic shows up as a gap of 0.5
    off = evaluate(cfg, "fake_task", wm, StubAgent(jnp.float32(exact + 0.5)), seed=0, n_episodes=2,
                   env_factory=fake_env_factory)
    assert off.gap == pytest.approx(0.5, abs=1e-3)
    # I2: the mean start-state Q at the reset frames is reported alongside the gap
    assert res.start_q == pytest.approx(exact, rel=1e-6) and off.start_q == pytest.approx(exact + 0.5, rel=1e-6)


def test_the_policy_acts_on_agent_features_of_the_online_posterior(cfg, wm, agent):
    """Evaluation feeds the actor and critic the same features they trained on: agent_feat(post), not the
    sampled feat(post)."""
    img = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    zero = RSSMState(jnp.zeros((1, cfg.deter)), jnp.zeros((1, cfg.stoch, cfg.classes)),
                     jnp.zeros((1, cfg.stoch, cfg.classes)))
    a_prev, key = jnp.zeros((1, ACTION_DIM)), KEY(3)
    post, a, q = evaluate_mod._filter_and_act(wm, agent, zero, a_prev, img, key)
    ref, _ = obs_step(wm, zero, a_prev, img[None], key)
    f = agent_feat(ref)
    np.testing.assert_allclose(np.asarray(a), np.asarray(evaluate_mod.act(agent, f))[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(float(q), float(evaluate_mod.q_min(agent, f, a[None])[0]), rtol=1e-5, atol=1e-6)


def test_episodes_are_stored_in_seqbatch_layout(cfg, wm, agent):
    res = evaluate(cfg, "fake_task", wm, agent, seed=0, n_episodes=2, env_factory=fake_env_factory)
    assert isinstance(res, EvalResult) and len(res.episodes) == 2 and np.isfinite(res.gap)
    T = len(REWARDS)
    for ep in res.episodes:
        assert set(ep) == set(SeqBatch._fields)
        assert ep["image"].shape == (T + 1, 64, 64, 3) and ep["image"].dtype == np.uint8
        assert ep["action"].shape == (T + 1, ACTION_DIM)
        np.testing.assert_array_equal(ep["action"][0], 0.0)
        assert np.all(np.abs(ep["action"]) <= 1.0)
        np.testing.assert_allclose(ep["reward"], [0.0] + REWARDS)
        assert ep["is_first"].tolist() == [True] + [False] * T
        assert ep["is_last"].tolist() == [False] * T + [True]
        np.testing.assert_array_equal(ep["image"][0], FakeEnv("t", 0).reset())
    # batching two episodes yields a valid SeqBatch for the oracle metrics
    SeqBatch(*(np.stack([e[k] for e in res.episodes]) for k in SeqBatch._fields))


def test_evaluate_rejects_zero_episodes(cfg, wm, agent):
    with pytest.raises(ValueError):
        evaluate(cfg, "fake_task", wm, agent, 0, 0, env_factory=fake_env_factory)


@pytest.mark.sim
def test_evaluate_runs_on_the_real_simulator(cfg):
    a_dim = 6  # cheetah_run
    wm6 = wm_init(cfg, KEY(0), a_dim)
    agent6 = init_train_state(cfg, KEY(1), cfg.deter + cfg.stoch * cfg.classes, a_dim).params
    res = evaluate(cfg, "cheetah_run", wm6, agent6, seed=0, n_episodes=1)
    ep = res.episodes[0]
    assert ep["reward"].shape == (501,) and ep["image"].shape == (501, 64, 64, 3)  # 1000 / action_repeat steps
    assert res.score == pytest.approx(normalized_score(float(ep["reward"].sum())))
    assert 0.0 <= res.score <= 100.0 and np.isfinite(res.gap)


# --------------------------------------------------------------------------- checkpoint_metrics
@pytest.fixture(scope="module")
def world(cfg, wm, agent, tmp_path_factory):
    eps = load_episodes(write_synthetic_dataset(tmp_path_factory.mktemp("data")), cfg.action_repeat,
                        expected_len=None)
    train, held = split_episodes(eps, 1 / 3, seed=0)
    ens = train_dyn_ensemble(cfg, wm, train, KEY(3))
    lat = encode_episodes(wm, train, KEY(4))
    M = 64
    rng = np.random.default_rng(0)
    inputs = ErrInputs(lat.feat[rng.integers(0, len(lat.feat), (M, cfg.H_max))],
                       rng.uniform(-1, 1, (M, cfg.H_max, ACTION_DIM)).astype(np.float32))
    err = rng.uniform(0.1, 1.0, (M, cfg.H_max))
    head = fit_error_head(inputs, err, cfg, KEY(5))
    calib = ConformalCalibrator.fit(np.full((M, cfg.H_max), 0.5), err, cfg.alpha)
    result = evaluate(cfg, "fake_task", wm, agent, 0, 2, env_factory=fake_env_factory)
    return SimpleNamespace(held=held, ens=ens, head=head, calib=calib, result=result)


@pytest.fixture
def small_sets(monkeypatch):
    monkeypatch.setattr(diagnostic, "N_SEGMENTS", 40)
    monkeypatch.setattr(diagnostic, "N_STARTS", 24)


def _ctx(head=None, calib=None):
    return AgentContext(head, calib, None if head is None else 0.1, 0.0, 0.0)


EXPECTED_KEYS = {"oracle_pixel_err", "oracle_latent_err", "oracle_bellman_err", "oracle_pred_err",
                 "deploy_pixel_err", "deploy_latent_err", "deploy_bellman_err", "deploy_pred_err",
                 "ens_disagreement", "oracle_td_residual", "deploy_td_residual"}


def test_checkpoint_metrics_returns_exactly_the_key_set_and_finite_values(cfg, wm, agent, world, small_sets):
    out = checkpoint_metrics(cfg, wm, agent, _ctx(world.head, world.calib), world.ens, world.result,
                             world.held, KEY(7))
    assert set(out) == EXPECTED_KEYS
    assert all(isinstance(v, float) and np.isfinite(v) for v in out.values()), out
    for k in EXPECTED_KEYS:
        assert out[k] > 0, k
    again = checkpoint_metrics(cfg, wm, agent, _ctx(world.head, world.calib), world.ens, world.result,
                               world.held, KEY(7))
    assert again == out  # deterministic in the key


def test_unavailable_metrics_are_nan_but_keys_are_kept(cfg, wm, agent, world, small_sets):
    out = checkpoint_metrics(cfg, wm, agent, _ctx(), None, world.result, world.held, KEY(7))
    assert set(out) == EXPECTED_KEYS
    for k in ("oracle_pred_err", "deploy_pred_err", "ens_disagreement"):
        assert np.isnan(out[k]), k
    for k in EXPECTED_KEYS - {"oracle_pred_err", "deploy_pred_err", "ens_disagreement"}:
        assert np.isfinite(out[k]), k
    no_ens = checkpoint_metrics(cfg, wm, agent, _ctx(world.head, world.calib), None, world.result,
                                world.held, KEY(7))
    assert np.isnan(no_ens["ens_disagreement"]) and np.isfinite(no_ens["deploy_pred_err"])
    no_head = checkpoint_metrics(cfg, wm, agent, _ctx(), world.ens, world.result, world.held, KEY(7))
    assert np.isnan(no_head["deploy_pred_err"]) and np.isfinite(no_head["ens_disagreement"])


# --------------------------------------------------------------------------- coverage
def test_coverage_rate_counts_errors_at_or_below_the_bound_per_horizon():
    err = np.array([[1.0, 2.0], [3.0, 0.5], [2.0, 2.0], [0.0, 9.0]])
    upper = np.array([[1.0, 1.0], [2.0, 1.0], [2.0, 3.0], [1.0, 1.0]])
    np.testing.assert_allclose(diagnostic.coverage_rate(err, upper), [0.75, 0.5])


def test_coverage_rate_rejects_mismatched_or_empty_inputs():
    with pytest.raises(ValueError):
        diagnostic.coverage_rate(np.ones((3, 2)), np.ones((3, 3)))
    with pytest.raises(ValueError):
        diagnostic.coverage_rate(np.ones((0, 2)), np.ones((0, 2)))


def test_coverage_samples_err_is_the_calibrators_own_k_step_bellman_error(cfg, wm, agent, world):
    """`err` is exactly what the conformal calibrator was fit on (`recalib.segment_errors`, kind bellman,
    k = 1..H_max, burn-in warm-up) for the same windows and key, so coverage tests the bound it certifies."""
    from bcwm.agent import recalib
    from bcwm.agent.td3bc import target_value
    err, upper = diagnostic.coverage_samples(cfg, wm, agent, _ctx(world.head, world.calib), world.held,
                                             np.random.default_rng(0), KEY(8), n=24)
    assert err.shape == upper.shape == (24, cfg.H_max)
    assert np.all(np.isfinite(err)) and np.all(np.isfinite(upper)) and np.all(upper > 0)
    segs = recalib.sample_segments(world.held, 24, cfg.H_max, np.random.default_rng(0), cfg.burn_in)
    _, ref = recalib.segment_errors(wm, target_value, agent, segs, cfg.H_max, "bellman", KEY(8), cfg.burn_in)
    np.testing.assert_allclose(err, np.asarray(ref), rtol=1e-6)


def test_coverage_samples_upper_is_the_calibrated_bound(cfg, wm, agent, world):
    """Scaling every quantile scales the bound: a huge q covers everything, a tiny q nothing."""
    ctx = _ctx(world.head, world.calib)
    _, upper = diagnostic.coverage_samples(cfg, wm, agent, ctx, world.held, np.random.default_rng(0), KEY(8), n=24)
    big = ConformalCalibrator(world.calib.q * 0 + 1e9)
    err, up_big = diagnostic.coverage_samples(cfg, wm, agent, _ctx(world.head, big), world.held,
                                              np.random.default_rng(0), KEY(8), n=24)
    np.testing.assert_allclose(up_big / upper, np.broadcast_to(1e9 / np.asarray(world.calib.q), upper.shape),
                               rtol=1e-4)
    assert np.all(diagnostic.coverage_rate(err, up_big) == 1.0)
    tiny = ConformalCalibrator(world.calib.q * 0 + 1e-12)
    err, up_tiny = diagnostic.coverage_samples(cfg, wm, agent, _ctx(world.head, tiny), world.held,
                                               np.random.default_rng(0), KEY(8), n=24)
    assert np.all(diagnostic.coverage_rate(err, up_tiny) < 0.1)


# synthetic calibration checks: a split-conformal bound fit on exchangeable data reaches its nominal 1 - alpha,
# and a deliberately shrunk one under-covers (the failure the diagnostic is meant to detect)
def test_conformal_bound_fit_on_exchangeable_data_reaches_nominal_coverage():
    rng = np.random.default_rng(0)
    alpha, K, M, T = 0.1, 3, 2000, 50_000
    scale = np.array([0.5, 1.0, 2.0])                       # errors grow with horizon
    def draw(n):
        pred = rng.lognormal(0.0, 0.5, (n, K)) * scale        # an imperfect predictor ...
        return pred, pred * rng.lognormal(0.0, 0.7, (n, K))   # ... with multiplicative noise
    calib = ConformalCalibrator.fit(*draw(M), alpha)
    pred, err = draw(T)
    rate = diagnostic.coverage_rate(err, np.asarray(calib.upper(pred, np.arange(1, K + 1))))
    # conformal: 1 - alpha <= E[rate] <= 1 - alpha + 1 / (M + 1); +-0.015 covers the finite-M and test-set noise
    np.testing.assert_allclose(rate, 1 - alpha, atol=0.015)
    shrunk = ConformalCalibrator(calib.q * 0.6)
    under = diagnostic.coverage_rate(err, np.asarray(shrunk.upper(pred, np.arange(1, K + 1))))
    assert np.all(under < 1 - alpha - 0.1), under


def test_coverage_samples_reach_nominal_on_exchangeable_windows_and_a_shrunk_bound_undercovers(cfg, wm, agent, world):
    """End to end through the model: calibrate the (fixed) head on one draw of held-out windows, measure
    `coverage_samples` on a fresh draw of the same episodes. Windows of 2 short episodes overlap heavily, so the
    tolerance is loose; the shrunk bound must sit clearly below it."""
    unit = _ctx(world.head, ConformalCalibrator(jnp.ones(cfg.H_max)))
    err_fit, pred_fit = diagnostic.coverage_samples(cfg, wm, agent, unit, world.held, np.random.default_rng(1), KEY(11),
                                                    n=1500)
    calib = ConformalCalibrator.fit(pred_fit, err_fit, cfg.alpha)
    err, upper = diagnostic.coverage_samples(cfg, wm, agent, _ctx(world.head, calib), world.held,
                                             np.random.default_rng(2), KEY(12), n=1500)
    rate = diagnostic.coverage_rate(err, upper)
    np.testing.assert_allclose(rate, 1 - cfg.alpha, atol=0.06)
    _, up_shrunk = diagnostic.coverage_samples(cfg, wm, agent, _ctx(world.head, ConformalCalibrator(calib.q * 0.5)),
                                               world.held, np.random.default_rng(2), KEY(12), n=1500)
    under = diagnostic.coverage_rate(err, up_shrunk)
    assert np.all(under < rate - 0.1), (rate, under)


def test_coverage_metrics_are_the_coverage_keys_nan_without_head_and_deterministic(cfg, wm, agent, world):
    ctx = _ctx(world.head, world.calib)
    result = EvalResult(0.0, 0.0, [world.held[0]])  # long enough for an H_max window, unlike fake-env episodes
    out = diagnostic.coverage_metrics(cfg, wm, agent, ctx, result, world.held, KEY(9), n=32)
    assert tuple(out) == diagnostic.COVERAGE_KEYS
    assert all(0.0 <= v <= 1.0 for v in out.values()), out
    for pop in ("oracle", "deploy"):
        assert out[f"{pop}_coverage_min"] <= out[f"{pop}_coverage"]
    assert diagnostic.coverage_metrics(cfg, wm, agent, ctx, result, world.held, KEY(9), n=32) == out
    # it is coverage_rate of coverage_samples, under fold_in(key, 1) for the deploy population
    k_rng, k_err = jax.random.split(jax.random.fold_in(KEY(9), 1))
    rng = np.random.default_rng(int(jax.random.randint(k_rng, (), 0, 2 ** 31 - 1)))
    ref = diagnostic.coverage_rate(*diagnostic.coverage_samples(cfg, wm, agent, ctx, world.held, rng, k_err, 32))
    assert out["deploy_coverage"] == pytest.approx(float(ref.mean())) and out["deploy_coverage_min"] == float(ref.min())
    assert all(np.isnan(v) for v in diagnostic.coverage_metrics(cfg, wm, agent, _ctx(), result, world.held,
                                                                KEY(9), n=32).values())
    short = diagnostic.coverage_metrics(cfg, wm, agent, ctx, world.result, world.held, KEY(9), n=32)
    if not any(len(e["action"]) >= cfg.burn_in + cfg.H_max + 1 for e in world.result.episodes):
        assert np.isnan(short["oracle_coverage"]) and np.isfinite(short["deploy_coverage"])


def test_coverage_keys_are_disjoint_from_the_pre_registered_keys():
    assert not set(diagnostic.COVERAGE_KEYS) & set(diagnostic.KEYS)


def test_coverage_samples_needs_the_bellman_head(cfg, wm, agent, world):
    with pytest.raises(ValueError):
        diagnostic.coverage_samples(cfg, wm, agent, _ctx(), world.held, np.random.default_rng(0), KEY(8), n=8)


def _fake_lat(n=5, gamma_d=1.0):
    from bcwm.agent.latents import LatentData
    return LatentData(None, np.zeros((n, 3), np.float32), np.zeros((n, ACTION_DIM), np.float32),
                      np.full(n, 0.25, np.float32), np.full(n, gamma_d, np.float32), np.zeros((n, 3), np.float32))


def test_td_residual_is_zero_for_a_consistent_critic(monkeypatch):
    """Q = r + gamma * d * V exactly, so the critic's own TD residual vanishes."""
    gamma = 0.9
    rng = np.random.default_rng(0)
    lat = _fake_lat(7)._replace(reward=rng.normal(size=7).astype(np.float32),
                                discount=np.array([1, 1, 0, 1, 0, 1, 1], np.float32),
                                next_feat=rng.normal(size=(7, 3)).astype(np.float32))
    v = lambda p, f: jnp.sum(f, axis=-1)
    monkeypatch.setattr(diagnostic, "target_value", v)
    # Q(f, a) is looked up by row: the fake critic returns r + gamma * d * V(f')
    q = jnp.asarray(lat.reward + gamma * lat.discount * np.asarray(v(None, lat.next_feat)))
    monkeypatch.setattr(diagnostic, "q_min", lambda p, f, a: q)
    assert diagnostic.td_residual(None, lat, gamma) == 0.0


def test_td_residual_known_value(monkeypatch):
    """Q = 1, V = 0, r = 0.25 -> |1 - 0.25| = 0.75 on every transition."""
    monkeypatch.setattr(diagnostic, "q_min", lambda p, f, a: jnp.ones(f.shape[0]))
    monkeypatch.setattr(diagnostic, "target_value", lambda p, f: jnp.zeros(f.shape[0]))
    assert diagnostic.td_residual(None, _fake_lat(), 0.99) == pytest.approx(0.75)


def test_td_residual_chunks_do_not_change_the_mean(monkeypatch):
    """Chunking is a memory bound only: the mean is over all transitions, not a mean of chunk means."""
    monkeypatch.setattr(diagnostic, "q_min", lambda p, f, a: jnp.ones(f.shape[0]))
    monkeypatch.setattr(diagnostic, "target_value", lambda p, f: jnp.zeros(f.shape[0]))
    lat = _fake_lat(10)._replace(reward=np.arange(10, dtype=np.float32) / 10)
    expect = np.abs(1 - lat.reward).mean()
    monkeypatch.setattr(diagnostic, "TD_CHUNK", 4)
    assert diagnostic.td_residual(None, lat, 0.99) == pytest.approx(float(expect))


def test_td_residual_uses_the_real_critic(cfg, wm, agent, world):
    """End to end on a real agent: finite, positive, and equal to the formula on the whole latent set."""
    from bcwm.agent.td3bc import q_min, target_value
    lat = encode_episodes(wm, world.held[:2], KEY(9))
    got = diagnostic.td_residual(agent, lat, cfg.gamma)
    f, a = jnp.asarray(lat.feat), jnp.asarray(lat.action)
    y = jnp.asarray(lat.reward) + cfg.gamma * jnp.asarray(lat.discount) * target_value(agent, jnp.asarray(lat.next_feat))
    assert got == pytest.approx(float(jnp.abs(q_min(agent, f, a) - y).mean()), rel=1e-5) and got > 0


def test_checkpoint_metrics_reuses_passed_held_latents_and_leaves_other_metrics_unchanged(
        cfg, wm, agent, world, small_sets):
    base = checkpoint_metrics(cfg, wm, agent, _ctx(world.head, world.calib), world.ens, world.result,
                              world.held, KEY(7))
    held_lat = encode_episodes(wm, world.held, KEY(11))
    out = checkpoint_metrics(cfg, wm, agent, _ctx(world.head, world.calib), world.ens, world.result,
                             world.held, KEY(7), held_lat=held_lat)
    assert out["deploy_td_residual"] == pytest.approx(diagnostic.td_residual(agent, held_lat, cfg.gamma))
    others = set(EXPECTED_KEYS) - {"deploy_td_residual"}
    assert {k: out[k] for k in others} == {k: base[k] for k in others}  # new key splits are appended


def test_oracle_pixel_error_matches_a_direct_open_loop_computation(cfg, wm, agent, world, small_sets, monkeypatch):
    """With a single episode of exactly burn_in + 2 entries and one window, the oracle pixel error is
    exactly open_loop_errors(kind='pixel', burn_in=cfg.burn_in) on that window (same key derivation)."""
    from bcwm.calib.errors import open_loop_errors
    L = cfg.burn_in + 2
    ep = {k: v[:L] for k, v in world.result.episodes[0].items()}
    result = EvalResult(0.0, 0.0, [ep])
    monkeypatch.setattr(diagnostic, "N_SEGMENTS", 1)
    out = checkpoint_metrics(cfg, wm, agent, _ctx(), None, result, world.held, KEY(7))
    seg = SeqBatch(*(v[None] for k, v in ep.items()))
    k_oracle = jax.random.split(KEY(7), 5)[1]
    _, err = open_loop_errors(wm, lambda f: jnp.zeros(f.shape[:-1]), seg, 1, "pixel",
                              jax.random.fold_in(k_oracle, 0), cfg.burn_in)
    assert out["oracle_pixel_err"] == pytest.approx(float(err.mean()), rel=1e-5)


def test_pixel_latent_and_bellman_errors_share_one_observe_pass(cfg, wm, agent, world, small_sets, monkeypatch):
    """M2: the three 1-step errors come from the same posteriors and the same imagined step: each equals
    the single-kind computation under the one shared key (before, each kind drew its own key)."""
    from bcwm.agent.td3bc import target_value
    from bcwm.calib.errors import open_loop_errors
    from bcwm.world_model.rssm import feat, img_step, observe
    L = cfg.burn_in + 2
    ep = {k: v[:L] for k, v in world.result.episodes[0].items()}
    monkeypatch.setattr(diagnostic, "N_SEGMENTS", 1)
    out = checkpoint_metrics(cfg, wm, agent, _ctx(), None, EvalResult(0.0, 0.0, [ep]), world.held, KEY(7))
    seg = SeqBatch(*(v[None] for k, v in ep.items()))
    key = jax.random.fold_in(jax.random.split(KEY(7), 5)[1], 0)
    vf = lambda f: target_value(agent, f)
    _, pixel = open_loop_errors(wm, vf, seg, 1, "pixel", key, cfg.burn_in)
    _, bellman = open_loop_errors(wm, vf, seg, 1, "bellman", key, cfg.burn_in)
    k_obs, k_img = jax.random.split(key)
    post, _ = observe(wm, seg, k_obs)
    z0 = jax.tree_util.tree_map(lambda x: x[:, cfg.burn_in], post)
    z1 = img_step(wm, z0, jnp.asarray(seg.action[:, cfg.burn_in + 1], jnp.float32), jax.random.split(k_img, 1)[0])
    latent = jnp.linalg.norm(feat(z1) - feat(jax.tree_util.tree_map(lambda x: x[:, cfg.burn_in + 1], post)), axis=-1)
    assert out["oracle_pixel_err"] == pytest.approx(float(pixel.mean()), rel=1e-5)
    assert out["oracle_bellman_err"] == pytest.approx(float(bellman.mean()), rel=1e-5)
    assert out["oracle_latent_err"] == pytest.approx(float(latent.mean()), rel=1e-5)


def test_one_step_windows_include_the_burn_in_prefix(cfg, wm, agent, world, small_sets):
    """An episode shorter than burn_in + 2 entries cannot supply a window."""
    short = {k: v[:cfg.burn_in + 1] for k, v in world.result.episodes[0].items()}
    with pytest.raises(ValueError):
        checkpoint_metrics(cfg, wm, agent, _ctx(), None, EvalResult(0.0, 0.0, [short]), world.held, KEY(7))


def test_checkpoint_metrics_rejects_empty_inputs(cfg, wm, agent, world):
    with pytest.raises(ValueError):
        checkpoint_metrics(cfg, wm, agent, _ctx(), None, EvalResult(0.0, 0.0, []), world.held, KEY(0))
    with pytest.raises(ValueError):
        checkpoint_metrics(cfg, wm, agent, _ctx(), None, world.result, [], KEY(0))
