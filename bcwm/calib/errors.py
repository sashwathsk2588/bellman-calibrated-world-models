"""k-step open-loop error targets (Bellman or pixel) for the error estimator.

Segments are `SeqBatch` windows of length `burn_in + K + 1` (Dreamer convention: `action[t]` leads
to `image[t]`, `reward[t]` is received on arriving at `image[t]`). The whole window is filtered, but the
first `burn_in` frames only warm the posterior up (a single frame carries no velocity, so a posterior
filtered from one frame mostly measures state-estimation error). With b = burn_in the start latent is
the posterior at index b; the model then imagines forward on the logged actions `action[b+1 .. b+K]`:

    z^_0 = post[:, b],   z^_k = img_step(z^_{k-1}, action[:, b + k]),   k = 1..K.

The real side uses the posteriors `post[:, b + k]`, `reward[:, b + k]` and `image[:, b + k]`. The
burn-in prefix therefore influences only the start state (and the filtered real posteriors), never the
indexing of actions, rewards or images.

Feature maps (plan2-rulings R14): the error head's inputs and `value_fn` take `rssm.agent_feat`, the features
the agent and the rollout gate use; the world model's own heads (decoder, reward) and the diagnostic latent
error take the model's sampled `feat`.
"""
from typing import Callable, Literal, NamedTuple

import jax
import jax.numpy as jnp

from bcwm.types import SeqBatch
from bcwm.world_model.rssm import agent_feat, decode, feat, img_step, observe, reward_head


class ErrInputs(NamedTuple):
    """Inputs of the error head for step k (column k - 1): the (latent, action) pair entering step k."""
    feat_prev: jnp.ndarray  # f32 [B, K, D]   agent_feat(z^_{k-1}), the imagined latent as the agent sees it
    action: jnp.ndarray     # f32 [B, K, A]   action[:, k], applied at z^_{k-1}


def kstep_targets(rewards, v, gamma):
    """k-step bootstrapped targets for k = 1..K.

    rewards: f32 [B, K], column j holds r_{j+1};  v: f32 [B, K], column j holds V(z_{j+1}).
    out[:, k-1] = sum_{i<k} gamma^i r_{1+i} + gamma^k V(z_k).

    Termination is deliberately ignored (no discount-mask): DMC has no terminal states and
    segments never cross episode ends, so every k-step window is fully inside one episode.
    """
    rewards = jnp.asarray(rewards, jnp.float32)
    v = jnp.asarray(v, jnp.float32)
    powers = gamma ** jnp.arange(rewards.shape[-1], dtype=jnp.float32)
    ret = jnp.cumsum(rewards * powers, axis=-1)
    return ret + powers * gamma * v


def _apply_value(value_fn: Callable, f):
    """value_fn maps f32 [N, D] -> [N]; apply it to any leading shape."""
    lead = f.shape[:-1]
    return value_fn(f.reshape(-1, f.shape[-1])).reshape(lead)


def _check(segs: SeqBatch, K: int, burn_in: int) -> None:
    if burn_in < 0:
        raise ValueError(f"burn_in must be >= 0, got {burn_in}")
    if segs.action.shape[1] != burn_in + K + 1:
        raise ValueError(f"segments must have length burn_in + K + 1 = {burn_in + K + 1}, got {segs.action.shape[1]}")


def _open_loop(wm, segs: SeqBatch, K: int, key, b: int):
    """One `observe` pass and the K-step imagined rollout from `post[:, b]`.
    Returns (post, inputs, zs): `zs` are the imagined states z^_1..z^_K, leaves [B, K, ...]; the error head's
    inputs carry `agent_feat`, and each error kind picks its own feature map from `zs`."""
    k_obs, k_img = jax.random.split(key)
    post, _ = observe(wm, segs, k_obs)
    action = jnp.asarray(segs.action, jnp.float32)
    z0 = jax.tree_util.tree_map(lambda x: x[:, b], post)

    def step(z, xs):
        a, k = xs
        z = img_step(wm, z, a, k)
        return z, z

    _, zs = jax.lax.scan(step, z0, (jnp.swapaxes(action[:, b + 1:], 0, 1), jax.random.split(k_img, K)))
    zs = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), zs)       # z^_1..z^_K, [B, K, ...]
    f_img = agent_feat(zs)                                                   # [B, K, D]
    f_prev = jnp.concatenate([agent_feat(z0)[:, None], f_img[:, :-1]], axis=1)  # agent_feat(z^_0..z^_{K-1})
    return post, ErrInputs(f_prev, action[:, b + 1:]), zs


def _pixel_err(wm, segs: SeqBatch, zs, b: int):
    target = jnp.asarray(segs.image[:, b + 1:]).astype(jnp.float32) / 255.0 - 0.5
    return jnp.mean((decode(wm, feat(zs)) - target) ** 2, axis=(-3, -2, -1))


def _real_states(post, b: int):
    return jax.tree_util.tree_map(lambda x: x[:, b + 1:], post)               # posterior z_1..z_K


def _bellman_err(wm, value_fn: Callable, segs: SeqBatch, post, zs, b: int):
    """The value function is the agent's, so it sees `agent_feat`; the reward head is the world model's, so it
    sees the model's own `feat`."""
    gamma = wm.cfg.gamma
    real = kstep_targets(jnp.asarray(segs.reward[:, b + 1:], jnp.float32),
                         _apply_value(value_fn, agent_feat(_real_states(post, b))), gamma)
    imag = kstep_targets(reward_head(wm, feat(zs)), _apply_value(value_fn, agent_feat(zs)), gamma)
    return jnp.abs(imag - real)


def open_loop_errors(wm, value_fn: Callable, segs: SeqBatch, K: int,
                     kind: Literal["bellman", "pixel"], key, burn_in: int = 0):
    """Open-loop errors of the imagined rollout against the real segment, for k = 1..K.

    `wm` is the WMParams pytree (first argument, jit-friendly), `value_fn(f) -> f32[N]` is a traced
    callable (typically closed over). The discount is `wm.cfg.gamma`. `burn_in` (default 0: the start
    state is the first frame's posterior) is the number of warm-up frames before the start state.

    kind="bellman": |imagined k-step target - real k-step target|; both use `kstep_targets`
        with value_fn at the step-k latent (imagined z^_k vs posterior z_k) and rewards
        reward_head(feat(z^_i)) vs the logged reward[:, i].
    kind="pixel":   per-pixel MSE (mean over H, W, C) between decode(feat(z^_k)) and
        image[:, k] / 255 - 0.5.

    Returns (ErrInputs, err f32 [B, K]). Both are pure targets: stop_gradient is applied, so no
    gradient reaches `wm` even if this is called inside a differentiated loss.
    """
    if kind not in ("bellman", "pixel"):
        raise ValueError(f"kind must be 'bellman' or 'pixel', got {kind!r}")
    _check(segs, K, burn_in)
    post, inputs, zs = _open_loop(wm, segs, K, key, burn_in)
    if kind == "pixel":
        err = _pixel_err(wm, segs, zs, burn_in)
    else:
        err = _bellman_err(wm, value_fn, segs, post, zs, burn_in)
    return jax.lax.stop_gradient((inputs, err))


def open_loop_errors_all(wm, value_fn: Callable, segs: SeqBatch, K: int, key, burn_in: int = 0):
    """Every error kind from ONE observe pass and one imagined rollout (shared posteriors), for the
    diagnostic: (ErrInputs, {"pixel", "bellman", "latent"}: f32 [B, K]). "pixel" and "bellman" equal
    `open_loop_errors` of that kind under the same `key`; "latent" is the L2 distance between the
    imagined feat(z^_k) and the posterior feat(z_k), on the world model's own (sampled) `feat`, unchanged by
    R14 because it is the pre-registered baseline of the pilot's decision statistic. stop_gradient is applied."""
    _check(segs, K, burn_in)
    post, inputs, zs = _open_loop(wm, segs, K, key, burn_in)
    errs = {"pixel": _pixel_err(wm, segs, zs, burn_in),
            "bellman": _bellman_err(wm, value_fn, segs, post, zs, burn_in),
            "latent": jnp.linalg.norm(feat(zs) - feat(_real_states(post, burn_in)), axis=-1)}
    return jax.lax.stop_gradient((inputs, errs))
