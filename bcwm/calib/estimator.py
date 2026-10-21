"""Error head (predicts the k-step open-loop error) and split-conformal calibration.

The head regresses log(err + 1e-6) from [feat_prev, action, onehot(k)] with an L1 loss (so it
learns the median). `predict_error` returns exp(head output). `ConformalCalibrator` turns those
point predictions into upper bounds: with scores s = err / pred on held-out segments,
q_k is the ceil((M + 1)(1 - alpha))-th smallest score at horizon k, so that
P(err_k <= pred_k * q_k) >= 1 - alpha for exchangeable data.
"""
from typing import Any

import flax.linen as nn
import flax.struct
import jax
import jax.numpy as jnp
import numpy as np
import optax

from bcwm.calib.errors import ErrInputs
from bcwm.config import Config
from bcwm.nets import MLP

LOG_EPS = 1e-6        # err floor inside the log target
PRED_FLOOR = 1e-12    # guards pred == 0 in scores and bounds
HEAD_LAYERS = 2       # architecture constants (not in Config, like bcwm.world_model.rssm)
HEAD_LR = 1e-3
HEAD_BATCH = 256


class ErrorHead(nn.Module):
    """MLP on concat([feat_prev, action, onehot(k)]) -> log-error scalar."""
    hidden: int
    layers: int = HEAD_LAYERS

    @nn.compact
    def __call__(self, x):
        return MLP(self.hidden, self.layers, 1)(x)[..., 0]


@flax.struct.dataclass
class HeadParams:
    """Error-head weights; `cfg` rides along as static aux data (as in WMParams)."""
    net: Any
    cfg: Config = flax.struct.field(pytree_node=False)


def _head_input(cfg: Config, f, a, k):
    f = jnp.asarray(f, jnp.float32)
    a = jnp.asarray(a, jnp.float32)
    k = jnp.broadcast_to(jnp.asarray(k, jnp.int32), f.shape[:-1])
    onehot = jax.nn.one_hot(k - 1, cfg.H_max, dtype=jnp.float32)
    return jnp.concatenate([f, a, onehot], axis=-1)


def _log_pred(head: HeadParams, f, a, k):
    return ErrorHead(head.cfg.head_hidden).apply({"params": head.net}, _head_input(head.cfg, f, a, k))


def predict_error(head: HeadParams, f, a, k):
    """Predicted k-step error, f32 [B] (> 0). `k` is an int or int array in 1..H_max. jit-safe."""
    return jnp.exp(_log_pred(head, f, a, k))


def fit_error_head(inputs: ErrInputs, err, cfg: Config, key) -> HeadParams:
    """Fit the head on `inputs` (feat_prev [M, K, D], action [M, K, A]) and err [M, K].

    cfg.head_steps Adam steps of minibatch L1 regression on log(err + 1e-6); every (segment, k)
    pair is one sample. K must not exceed cfg.H_max.
    """
    f = jnp.asarray(inputs.feat_prev, jnp.float32)
    M, K, _ = f.shape
    if K > cfg.H_max:
        raise ValueError(f"K={K} exceeds cfg.H_max={cfg.H_max}")
    x = _head_input(cfg, f, inputs.action, jnp.arange(1, K + 1)[None, :]).reshape(M * K, -1)
    y = jnp.log(jnp.asarray(err, jnp.float32).reshape(M * K) + LOG_EPS)
    net = ErrorHead(cfg.head_hidden)
    k_init, k_run = jax.random.split(key)
    params = net.init(k_init, x[:1])["params"]
    tx = optax.adam(HEAD_LR)
    batch = min(HEAD_BATCH, M * K)

    def step(carry, k):
        params, opt = carry
        idx = jax.random.randint(k, (batch,), 0, M * K)
        loss, grads = jax.value_and_grad(
            lambda p: jnp.mean(jnp.abs(net.apply({"params": p}, x[idx]) - y[idx])))(params)
        updates, opt = tx.update(grads, opt, params)
        return (optax.apply_updates(params, updates), opt), loss

    @jax.jit
    def run(params, keys):
        return jax.lax.scan(step, (params, tx.init(params)), keys)[0][0]

    return HeadParams(run(params, jax.random.split(k_run, cfg.head_steps)), cfg)


@flax.struct.dataclass
class ConformalCalibrator:
    """Per-horizon multiplicative conformal quantiles. A pytree, so `.upper` runs under jit."""
    q: jnp.ndarray  # f32 [K]

    @classmethod
    def fit(cls, pred, err, alpha: float) -> "ConformalCalibrator":
        """Split-conformal fit (eager NumPy). pred, err: [M, K] on held-out segments.

        If ceil((M + 1)(1 - alpha)) > M the quantile is +inf (too little data to certify the
        level), so the bound is vacuous rather than falsely tight.
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        pred = np.maximum(np.asarray(pred, np.float64), PRED_FLOOR)
        scores = np.sort(np.asarray(err, np.float64) / pred, axis=0)
        M = scores.shape[0]
        rank = max(1, int(np.ceil(round((M + 1) * (1.0 - alpha), 9))))  # round: avoid float off-by-one
        q = np.full(scores.shape[1], np.inf) if rank > M else scores[rank - 1]
        return cls(jnp.asarray(q, jnp.float32))

    def upper(self, pred, k):
        """Calibrated upper bound pred * q[k - 1]; `k` is an int or int array (1-based), jit-safe."""
        return jnp.maximum(pred, PRED_FLOOR) * self.q[jnp.asarray(k, jnp.int32) - 1]
