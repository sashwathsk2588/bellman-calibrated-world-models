"""Phase 1 training loop for the RSSM world model (base loss, plus an optional ranking hook)."""
import jax
import jax.numpy as jnp
import numpy as np
import optax

from bcwm import train_log
from bcwm.config import Config
from bcwm.data.vd4rl import sample_sequences
from bcwm.world_model.rssm import RankFn, WMParams, wm_init, wm_loss

GRAD_CLIP = 100.0  # global-norm clip, as in DreamerV2


def _make_update(tx, rank_fn: RankFn | None):
    @jax.jit
    def update(p: WMParams, opt_state, batch, key):
        (_, metrics), grads = jax.value_and_grad(wm_loss, has_aux=True)(p, batch, key, rank_fn)
        updates, opt_state = tx.update(grads, opt_state, p)
        return optax.apply_updates(p, updates), opt_state, metrics
    return update


def train_world_model(cfg: Config, train_eps: list[dict], key, rank_fn: RankFn | None = None,
                      log_path=None) -> WMParams:
    """Run `cfg.wm_steps` Adam updates of `wm_loss` on sequences sampled from `train_eps`. Metrics are
    logged (to `log_path`, if given) and checked for finiteness every `train_log.LOG_EVERY` steps and at
    the last step; a non-finite value raises FloatingPointError."""
    k_init, k_loop, k_seed = jax.random.split(key, 3)
    rng = np.random.default_rng(int(jax.random.randint(k_seed, (), 0, 2 ** 31 - 1)))
    action_dim = train_eps[0]["action"].shape[-1]
    p = wm_init(cfg, k_init, action_dim)
    tx = optax.chain(optax.clip_by_global_norm(GRAD_CLIP), optax.adam(cfg.wm_lr, eps=1e-5))
    opt_state = tx.init(p)
    update = _make_update(tx, rank_fn)
    for i in range(cfg.wm_steps):
        batch = jax.tree_util.tree_map(jnp.asarray, sample_sequences(train_eps, cfg.wm_batch, cfg.seq_len, rng))
        p, opt_state, metrics = update(p, opt_state, batch, jax.random.fold_in(k_loop, i))
        if train_log.should_log(i + 1, cfg.wm_steps):
            train_log.log_metrics(log_path, "world_model", i + 1, metrics)
    return p
