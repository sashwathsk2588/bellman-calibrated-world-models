"""Dynamics-head ensemble on frozen world-model latents (the ensemble-disagreement stop signal).

`cfg.n_heads` MLPs each predict the next posterior latent from (latent, next action). They are trained
by plain MSE on posterior latents of real sequences. The world model is frozen: `observe` runs on it
under `stop_gradient` and nothing here returns or updates its parameters.

Pairing (Dreamer convention: `action[t+1]` is the action taken at `image[t]`): for t = 0..T-2 the
input is `(agent_feat(post[:, t]), action[:, t+1])` and the target is `agent_feat(post[:, t+1])`. The rollout
queries the heads with `agent_feat` (deter + class probabilities), so they are trained on it too (R14).

Heads are stacked along a leading axis and run with `jax.vmap`, so `ens_disagreement` is jit-safe and
`EnsParams` is a pytree.
"""
from typing import Any

import flax.struct
import jax
import jax.numpy as jnp
import numpy as np
import optax

from bcwm import train_log
from bcwm.config import Config
from bcwm.data.vd4rl import sample_sequences
from bcwm.nets import MLP
from bcwm.types import SeqBatch
from bcwm.world_model.rssm import agent_feat, observe

ENS_LAYERS = 2  # architecture constants (not in Config, like bcwm.calib.estimator)
ENS_LR = 1e-3


@flax.struct.dataclass
class EnsParams:
    """Stacked head weights (every leaf has a leading `n_heads` axis); `cfg` and `out_dim` are static."""
    net: Any
    cfg: Config = flax.struct.field(pytree_node=False)
    out_dim: int = flax.struct.field(pytree_node=False)


def _mlp(cfg: Config, out_dim: int) -> MLP:
    return MLP(cfg.head_hidden, ENS_LAYERS, out_dim)


def _inputs(f, a):
    return jnp.concatenate([jnp.asarray(f, jnp.float32), jnp.asarray(a, jnp.float32)], axis=-1)


def init_ensemble(cfg: Config, feat_dim: int, action_dim: int, key) -> EnsParams:
    """`cfg.n_heads` independently initialised heads (one init key each), stacked."""
    x0 = jnp.zeros((1, feat_dim + action_dim), jnp.float32)
    net = _mlp(cfg, feat_dim)
    net_params = jax.vmap(lambda k: net.init(k, x0)["params"])(jax.random.split(key, cfg.n_heads))
    return EnsParams(net_params, cfg, feat_dim)


def ens_predict(ens: EnsParams, f, a):
    """Per-head next-latent predictions, f32 [n_heads, ..., D]. jit-safe."""
    net = _mlp(ens.cfg, ens.out_dim)
    x = _inputs(f, a)
    return jax.vmap(lambda p: net.apply({"params": p}, x))(ens.net)


def ens_disagreement(ens: EnsParams, f, a):
    """Standard deviation across heads (ddof = 0), averaged over latent dimensions: f32 [B]. jit-safe."""
    return jnp.std(ens_predict(ens, f, a), axis=0).mean(axis=-1)


def _pairs(wm, batch: SeqBatch, key):
    """(input, target) latent transition pairs from the frozen world model's posteriors."""
    post, _ = observe(wm, batch, key)
    f = jax.lax.stop_gradient(agent_feat(post))                             # [B, T, D]
    a = jnp.asarray(batch.action, jnp.float32)                              # [B, T, A]
    return _inputs(f[:, :-1], a[:, 1:]), f[:, 1:]


def train_dyn_ensemble(cfg: Config, wm, train_eps: list[dict], key, log_path=None) -> EnsParams:
    """Train `cfg.n_heads` dynamics heads for `cfg.ens_steps` Adam steps on frozen latents.

    Each step samples `cfg.wm_batch` windows of `cfg.seq_len` from `train_eps`, filters them with the
    frozen `wm`, and takes one MSE step on every head (the loss is the sum of per-head means, so each
    head sees exactly its own gradient). All heads see the same batches; they differ by init only.
    The loss is logged (to `log_path`, if given) and checked for finiteness every `train_log.LOG_EVERY`
    steps and at the last step; a non-finite value raises FloatingPointError.
    """
    if cfg.n_heads < 2:
        raise ValueError(f"disagreement needs cfg.n_heads >= 2, got {cfg.n_heads}")
    k_data, k_init, k_run = jax.random.split(key, 3)
    rng = np.random.default_rng(int(jax.random.randint(k_data, (), 0, 2**31 - 1)))

    def sample():
        return sample_sequences(train_eps, cfg.wm_batch, cfg.seq_len, rng)

    first = sample()
    x0, y0 = jax.eval_shape(lambda b, k: _pairs(wm, b, k), first, k_run)
    feat_dim, action_dim = y0.shape[-1], x0.shape[-1] - y0.shape[-1]
    ens = init_ensemble(cfg, feat_dim, action_dim, k_init)
    net = _mlp(cfg, feat_dim)
    tx = optax.adam(ENS_LR)

    @jax.jit
    def step(params, opt, wm, batch, k):
        x, y = _pairs(wm, batch, k)

        def loss_fn(ps):
            pred = jax.vmap(lambda p: net.apply({"params": p}, x))(ps)       # [H, B, T-1, D]
            return jnp.sum(jnp.mean((pred - y) ** 2, axis=(1, 2, 3)))

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt = tx.update(grads, opt, params)
        return optax.apply_updates(params, updates), opt, loss

    params, opt = ens.net, tx.init(ens.net)
    batch = first
    for i, k in enumerate(jax.random.split(k_run, cfg.ens_steps)):
        params, opt, loss = step(params, opt, wm, batch, k)
        if train_log.should_log(i + 1, cfg.ens_steps):
            train_log.log_metrics(log_path, "ensemble", i + 1, {"loss": loss})
        batch = sample()
    return EnsParams(params, cfg, feat_dim)
