"""Truncated imagined rollouts with L-step bootstrapped targets (Phase 3).

A rollout branches from a dataset posterior and imagines up to `H_max` steps under the policy. Step k
(k = 1..H_max) is checked on the pair it starts from, `(f_{k-1}, a_{k-1})`, and **passes** when that
pair is in the dataset support (or `support is None`) AND `signal.score(f_{k-1}, a_{k-1}, k) <= threshold`.
`L` is the number of consecutive passing steps from k = 1; the rollout stops at the first failure, and
the Q-target bootstraps from the last passing latent `f_L`:

    f_0 = agent_feat(start), a_k = policy_fn(f_k), state_k = img_step(state_{k-1}, a_{k-1}), f_k = agent_feat(state_k)
    r_hat_{k-1} = reward_head(feat(state_k))  (received on arriving at state_k)

Policy, value, signal and support all see `agent_feat` (deter + prior class probabilities); only the world
model's reward head sees the model's own sampled `feat` (see bcwm.world_model.rssm, plan2-rulings R14).
    target = sum_{i<L} gamma^i r_hat_i + gamma^L q_target_fn(f_L)       (L = 0: target = q_target_fn(f_0))

All `H_max` steps are always computed under `lax.scan`; a running alive mask freezes the accumulators
after the first failure, so there is no data-dependent control flow. Mean L is non-decreasing in the
threshold. `feat0` / `action0` = `(f_0, a_0)` is the pair the critic regresses toward `target`. Every
field of the returned batch is `stop_gradient`: imagined targets are constants for the critic's TD loss.
"""
from typing import Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp

from bcwm.support.knn import KnnSupport, support_key
from bcwm.types import RSSMState
from bcwm.world_model.rssm import WMParams, agent_feat, feat, img_step, reward_head


class ImaginedBatch(NamedTuple):
    feat0: jnp.ndarray    # f32 [B, D]  f_0
    action0: jnp.ndarray  # f32 [B, A]  a_0 = policy_fn(f_0)
    target: jnp.ndarray   # f32 [B]     L-step bootstrapped Q-target for (f_0, a_0)
    length: jnp.ndarray   # i32 [B]     L in 0..H_max
    weight: jnp.ndarray   # f32 [B]     1.0 where L > 0, else 0.0


def imagine_truncated(wm: WMParams, policy_fn: Callable, q_target_fn: Callable, signal,
                      threshold, support: Optional[KnnSupport], start: RSSMState, H_max: int,
                      gamma: float, key) -> ImaginedBatch:
    """Run `H_max` imagined steps from `start` and return the truncated L-step batch.

    `policy_fn(f[B, D]) -> a[B, A]` and `q_target_fn(f[B, D]) -> f32[B]` are closed-over callables.
    `signal` is a `StopSignal` (or anything with `score(f, a, k) -> f32[B]`). `H_max` must be a static
    Python int; `threshold`, `start`, `wm`, `support` and `key` may be traced.
    """
    sg = jax.lax.stop_gradient
    f0 = agent_feat(start)
    a0 = policy_fn(f0)
    batch = f0.shape[0]

    def step(carry, xs):
        state, f, a, alive, length, ret, disc, f_last = carry
        k, step_key = xs
        ok = signal.score(f, a, k) <= threshold
        if support is not None:
            ok = ok & support.in_support(support_key(f, a))
        alive = alive & ok  # the first failing step kills the rollout for good
        state = img_step(wm, state, a, step_key)
        f_next = agent_feat(state)
        a_next = policy_fn(f_next)
        r = reward_head(wm, feat(state))  # a world-model head: the model's own sampled features
        ret = ret + jnp.where(alive, disc * r, 0.0)
        disc = jnp.where(alive, disc * gamma, disc)
        length = length + alive.astype(jnp.int32)
        f_last = jnp.where(alive[:, None], f_next, f_last)
        return (state, f_next, a_next, alive, length, ret, disc, f_last), None

    carry0 = (start, f0, a0, jnp.ones(batch, bool), jnp.zeros(batch, jnp.int32),
              jnp.zeros(batch, jnp.float32), jnp.ones(batch, jnp.float32), f0)
    xs = (jnp.arange(1, H_max + 1, dtype=jnp.int32), jax.random.split(key, H_max))
    (_, _, _, _, length, ret, disc, f_last), _ = jax.lax.scan(step, carry0, xs)

    target = ret + disc * q_target_fn(f_last)  # disc = gamma ** length
    out = ImaginedBatch(f0, a0, target, length, (length > 0).astype(jnp.float32))
    return jax.tree_util.tree_map(sg, out)
