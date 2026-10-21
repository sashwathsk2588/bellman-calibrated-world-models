import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bcwm.config import Config
from bcwm.support.knn import KnnSupport, support_key

D = 16


def _gauss(seed, n, d=D):
    return np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)


@pytest.fixture(scope="module")
def fitted():
    cfg = Config.tiny()
    train, held = _gauss(0, 2000), _gauss(1, 2000)
    sup = KnnSupport.fit(train, held, cfg.pca_dim, cfg.knn_k, 0.95)
    return sup, train, held


def test_fit_stores_all_train_keys_and_positive_threshold(fitted):
    sup, train, _ = fitted
    assert sup.train_proj.shape[0] == len(train)
    assert float(sup.threshold) > 0


def test_fresh_heldout_distribution_passes_at_quantile_rate(fitted):
    sup, _, _ = fitted
    rate = float(np.mean(np.asarray(sup.in_support(_gauss(2, 4000)))))
    assert abs(rate - 0.95) <= 0.03, rate


def test_ten_sigma_shift_never_passes(fitted):
    sup, _, _ = fitted
    assert not np.asarray(sup.in_support(_gauss(3, 500) + 10.0)).any()


def test_k1_train_point_distance_to_itself_is_zero():
    # all dims kept (residual 0); with dropped dims a train point keeps its residual norm
    train, held = _gauss(0, 300), _gauss(1, 300)
    sup = KnnSupport.fit(train, held, pca_dim=D, k=1, quantile=0.95)
    np.testing.assert_allclose(np.asarray(sup.distance(train[:50])), 0.0, atol=1e-6)


def test_chunked_and_unchunked_distances_agree():
    train, held, q = _gauss(0, 500), _gauss(1, 300), _gauss(4, 70)  # 70 is not a multiple of 16
    chunked = KnnSupport.fit(train, held, 8, 5, 0.95, chunk=16)
    whole = KnnSupport.fit(train, held, 8, 5, 0.95, chunk=4096)
    np.testing.assert_allclose(chunked.distance(q), whole.distance(q), rtol=1e-5, atol=1e-6)
    assert chunked.distance(q).shape == (70,)
    np.testing.assert_allclose(chunked.threshold, whole.threshold, rtol=1e-5)


def test_distance_is_mean_of_k_nearest_in_standardized_space():
    """With full-rank PCA (a rotation) distances equal plain kNN in standardized space."""
    rng = np.random.default_rng(5)
    train = (rng.standard_normal((200, 6)) * np.array([1, 2, 3, .5, 4, 1])).astype(np.float32) + 3.0
    held, q = train[:50] + 0.1, rng.standard_normal((20, 6)).astype(np.float32)
    sup = KnnSupport.fit(train, held, pca_dim=6, k=4, quantile=0.9)
    mu, sd = train.mean(0), train.std(0)
    zt, zq = (train - mu) / sd, (q - mu) / sd
    d = np.linalg.norm(zq[:, None] - zt[None], axis=-1)
    ref = np.sort(d, axis=1)[:, :4].mean(1)
    np.testing.assert_allclose(sup.distance(q), ref, rtol=1e-4, atol=1e-5)


def test_shift_along_dropped_direction_leaves_support():
    """Low-rank data: 3 latent factors mixed into 10 dims plus small noise, fit with
    pca_dim=3. A query moved orthogonally to the kept subspace has unchanged PCA
    coordinates, so a kNN-only distance cannot see it; the residual term must."""
    rng = np.random.default_rng(8)
    mix = rng.standard_normal((3, 10)).astype(np.float32)

    def make(n):
        return (rng.standard_normal((n, 3)).astype(np.float32) @ mix
                + 0.05 * rng.standard_normal((n, 10)).astype(np.float32))

    train, held, fresh = make(2000), make(2000), make(1000)
    sup = KnnSupport.fit(train, held, pca_dim=3, k=5, quantile=0.95)
    assert sup.proj.shape == (10, 3)
    assert abs(float(np.mean(np.asarray(sup.in_support(fresh)))) - 0.95) <= 0.03
    q = fresh[np.asarray(sup.in_support(fresh))][:20]
    assert len(q) == 20
    # unit direction in standardized space with the kept subspace projected out
    proj = np.asarray(sup.proj)
    e = np.eye(10, dtype=np.float32)[9]
    v = e - proj @ (proj.T @ e)
    v = (v / np.linalg.norm(v)).astype(np.float32)
    shifted = q + 20.0 * v * np.asarray(sup.std)
    proj_q = lambda a: ((a - sup.mean) / sup.std) @ sup.proj
    np.testing.assert_allclose(proj_q(shifted), proj_q(q), atol=1e-4)  # PCA coords unchanged
    assert not np.asarray(sup.in_support(shifted)).any()


def test_in_support_is_distance_le_threshold(fitted):
    sup, _, _ = fitted
    q = _gauss(6, 300)
    np.testing.assert_array_equal(np.asarray(sup.in_support(q)),
                                  np.asarray(sup.distance(q) <= sup.threshold))


def test_in_support_runs_under_jit_and_scan(fitted):
    sup, _, _ = fitted
    q = _gauss(7, 64)
    eager = np.asarray(sup.in_support(q))
    np.testing.assert_array_equal(np.asarray(jax.jit(lambda s, x: s.in_support(x))(sup, q)), eager)
    np.testing.assert_array_equal(np.asarray(jax.jit(sup.in_support)(q)), eager)

    def step(carry, x):
        return carry, sup.in_support(x)
    _, scanned = jax.lax.scan(step, 0, jnp.asarray(q).reshape(4, 16, D))
    np.testing.assert_array_equal(np.asarray(scanned).reshape(-1), eager)


def test_pca_dim_at_least_feature_dim_keeps_all_dims():
    train, held = _gauss(0, 100, 5), _gauss(1, 100, 5)
    for pca_dim in (5, 64):
        sup = KnnSupport.fit(train, held, pca_dim, 3, 0.95)
        assert sup.train_proj.shape == (100, 5)
        assert np.isfinite(np.asarray(sup.distance(_gauss(2, 10, 5)))).all()


def test_constant_feature_gives_no_nan():
    train, held, q = _gauss(0, 200, 6), _gauss(1, 100, 6), _gauss(2, 20, 6)
    for a in (train, held, q):
        a[:, 2] = 7.0
    sup = KnnSupport.fit(train, held, 4, 3, 0.95)
    assert np.isfinite(np.asarray(sup.distance(q))).all()
    assert np.isfinite(float(sup.threshold))
    q2 = q.copy()
    assert np.asarray(sup.in_support(q)).mean() > 0.8  # in-distribution queries still pass
    q2[:, 2] = 100.0  # large shift along the constant (dropped) feature
    assert np.isfinite(np.asarray(sup.distance(q2))).all()
    assert not np.asarray(sup.in_support(q2)).any()


def test_fit_rejects_k_larger_than_train():
    with pytest.raises(ValueError, match="k"):
        KnnSupport.fit(_gauss(0, 5), _gauss(1, 5), 4, 10, 0.95)


def test_support_key_concatenates_features_and_action():
    f, a = jnp.ones((4, 7)), jnp.zeros((4, 2))
    key = support_key(f, a)
    assert key.shape == (4, 9)
    np.testing.assert_array_equal(np.asarray(key[:, :7]), 1.0)
    np.testing.assert_array_equal(np.asarray(key[:, 7:]), 0.0)


# --------------------------------------------------------------------------- action weighting (final review C2)
def test_action_weight_defaults_to_balanced_and_is_in_the_support_hash():
    from dataclasses import replace
    d = Config.default()
    assert d.support_action_weight == "balanced" and Config.tiny().support_action_weight == "balanced"
    assert d.hash("support") != replace(d, support_action_weight=1.0).hash("support")
    assert d.hash("agent") != replace(d, support_action_weight=1.0).hash("agent")
    assert d.hash("world_model") == replace(d, support_action_weight=1.0).hash("world_model")


def test_resolve_action_weight():
    from bcwm.support.knn import resolve_action_weight
    assert resolve_action_weight("balanced", 1536, 6) == pytest.approx(16.0)
    assert resolve_action_weight(2.5, 10, 2) == 2.5
    for bad in ("balance", -1.0, 0.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="support_action_weight"):
            resolve_action_weight(bad, 10, 2)


def test_weight_scales_the_standardized_action_columns_in_fit_and_query():
    """Full-rank PCA: distance == plain kNN in standardized space with the action columns times w."""
    rng = np.random.default_rng(5)
    train = (rng.standard_normal((200, 6)) * np.array([1, 2, 3, .5, 4, 1])).astype(np.float32) + 3.0
    held, q = train[:50] + 0.1, rng.standard_normal((20, 6)).astype(np.float32)
    sup = KnnSupport.fit(train, held, pca_dim=6, k=4, quantile=0.9, action_dim=2, action_weight="balanced")
    w = np.sqrt(4 / 2)
    np.testing.assert_allclose(np.asarray(sup.scale), [1, 1, 1, 1, w, w], rtol=1e-6)
    mu, sd = train.mean(0), train.std(0)
    scale = np.array([1, 1, 1, 1, w, w])
    zt, zq = (train - mu) / sd * scale, (q - mu) / sd * scale
    d = np.linalg.norm(zq[:, None] - zt[None], axis=-1)
    np.testing.assert_allclose(sup.distance(q), np.sort(d, axis=1)[:, :4].mean(1), rtol=1e-4, atol=1e-5)
    zh = (held - mu) / sd * scale
    dh = np.sort(np.linalg.norm(zh[:, None] - zt[None], axis=-1), axis=1)[:, :4].mean(1)
    np.testing.assert_allclose(float(sup.threshold), np.quantile(dh, 0.9), rtol=1e-4)  # threshold weighted too


def test_no_action_columns_means_no_scaling(fitted):
    sup, _, _ = fitted
    np.testing.assert_array_equal(np.asarray(sup.scale), 1.0)
    with pytest.raises(ValueError, match="action_dim"):
        KnnSupport.fit(_gauss(0, 50), _gauss(1, 50), 4, 3, 0.95, action_dim=D)


# RSSM-shaped synthetic latents, as in the reviewer's probe: feat = [deter 512 | 32 one-hot blocks of 32]
# (D_state = 1536), A = 6 actions. States and logged actions are driven by one 8-dim factor, so a logged
# action is a (noisy) function of the state and a uniform-random action is off the data manifold.
_DETER, _STOCH, _CLASSES, _A, _Z = 512, 32, 32, 6, 8


def _rssm_like(rng, n, mats):
    m_deter, m_stoch, m_act = mats
    s = rng.standard_normal((n, _Z))
    deter = np.tanh(s @ m_deter + 0.1 * rng.standard_normal((n, _DETER)))
    logits = (s @ m_stoch).reshape(n, _STOCH, _CLASSES)
    onehot = np.eye(_CLASSES)[(logits + rng.gumbel(size=logits.shape)).argmax(-1)].reshape(n, -1)
    action = np.tanh(s @ m_act + 0.1 * rng.standard_normal((n, _A)))
    return np.concatenate([deter, onehot], -1).astype(np.float32), action.astype(np.float32)


@pytest.fixture(scope="module")
def rssm_probe():
    rng = np.random.default_rng(0)
    mats = (rng.standard_normal((_Z, _DETER)), rng.standard_normal((_Z, _STOCH * _CLASSES)),
            0.7 * rng.standard_normal((_Z, _A)))
    sets = [_rssm_like(rng, n, mats) for n in (4000, 1000, 1000)]  # train, held-out, fresh queries
    cfg = Config.default()  # the real pca_dim / knn_k / quantile

    def rates(weight):
        (ft, at), (fh, ah), (fq, aq) = sets
        sup = KnnSupport.fit(support_key(ft, at), support_key(fh, ah), cfg.pca_dim, cfg.knn_k, cfg.quantile,
                             action_dim=_A, action_weight=weight)
        return action_probe_rates(sup, fq, aq, jax.random.PRNGKey(1))

    from bcwm.support.knn import action_probe_rates
    return {"unweighted": rates(1.0), "balanced": rates("balanced")}


def test_balanced_weight_rejects_random_actions_far_more_often_than_logged(rssm_probe):
    un, bal = rssm_probe["unweighted"], rssm_probe["balanced"]
    print(f"\nC2 synthetic in-support rates: unweighted {un}\n                               balanced   {bal}")
    # the bug, reproduced: unweighted, the action is drowned out by 1536 state dims + the PCA residual
    assert un["uniform"] > un["logged"] - 0.10, un
    # the fix: balanced weighting rejects uniform-random actions (bar: at most half the logged rate)
    assert bal["logged"] > 0.85, bal
    assert bal["uniform"] <= 0.5 * bal["logged"], bal
    assert bal["perturbed"] < bal["logged"], bal


def test_action_probe_rates_keys_and_ranges(fitted):
    from bcwm.support.knn import action_probe_rates
    sup, train, _ = fitted
    f, a = train[:100, :-2], train[:100, -2:]
    sup2 = KnnSupport.fit(train, train[:200], 8, 3, 0.95, action_dim=2)
    out = action_probe_rates(sup2, f, np.clip(a, -1, 1), jax.random.PRNGKey(0), sigma=0.3)
    assert set(out) == {"logged", "perturbed", "uniform"} and all(0.0 <= v <= 1.0 for v in out.values())
