"""Phase 1 latent world model: a DreamerV2-style RSSM with discrete latents.

State is `RSSMState(deter, logits, stoch)`: a GRU hidden state plus `cfg.stoch` categorical
variables with `cfg.classes` classes each, sampled with straight-through gradients.

Time convention (see bcwm.types): the posterior at t is conditioned on `action[t]` (the action that
led to `image[t]`) and `image[t]`, and the reward head on `feat_t` predicts `reward[t]`. The state
resets to zeros wherever `is_first`, and every `observe` call starts from the zero state, so a window
that begins mid-episode is treated as a fresh start.

Static config: `WMParams` is a flax struct whose only pytree children are the network weights. The
(frozen, hashable) `Config` rides along as static aux data, so every function here takes `p` first,
works under `jax.jit`, and later code can pass `WMParams` around like any other pytree. A change in
`cfg` is a different pytree structure, hence a retrace rather than a stale closure.

Two feature maps. `feat` (deter + the sampled one-hot code) is the world model's own: its heads (decoder,
reward, Q) and its training use it, as in DreamerV2. `agent_feat` (deter + the class probabilities) is what
everything downstream of the frozen model consumes: the actor and critic, their latent dataset, the latent
support index, the dynamics ensemble and the error head. Phase 3 trains on latents encoded once, so a sampled
code is one fixed draw per frame, which the actor memorises and which is fresh noise at evaluation. On the
2026-11-11 pilot that alone held pure BC to a score of 10-16, while BC on `agent_feat` reached 47.5
(published BC 51.6). See plan2-rulings R14.
"""
from functools import lru_cache
from typing import Any, Callable

import flax.linen as nn
import flax.struct
import jax
import jax.numpy as jnp

from bcwm.config import Config
from bcwm.nets import MLP, ConvDecoder, ConvEncoder
from bcwm.types import RSSMState, SeqBatch

# Architecture constants (not in Config, like bcwm.teacher.iql).
ENC_DEPTH = 32
HEAD_LAYERS = 2


@flax.struct.dataclass
class WMParams:
    """World-model parameters. `net` is the flax param tree; `cfg` is static (not a pytree leaf)."""
    net: Any
    cfg: Config = flax.struct.field(pytree_node=False)


class _RSSMNet(nn.Module):
    deter: int
    stoch: int
    classes: int
    hidden: int

    def setup(self):
        self.encoder = ConvEncoder(ENC_DEPTH)
        self.decoder = ConvDecoder(ENC_DEPTH)
        self.img_in = nn.Dense(self.hidden)
        self.img_in_norm = nn.LayerNorm()
        self.gru_dense = nn.Dense(3 * self.deter)
        self.gru_norm = nn.LayerNorm()
        self.prior_hid = nn.Dense(self.hidden)
        self.prior_norm = nn.LayerNorm()
        self.prior_out = nn.Dense(self.stoch * self.classes)
        self.post_hid = nn.Dense(self.hidden)
        self.post_norm = nn.LayerNorm()
        self.post_out = nn.Dense(self.stoch * self.classes)
        self.reward_mlp = MLP(self.hidden, HEAD_LAYERS, 1)
        self.q_mlp = MLP(self.hidden, HEAD_LAYERS, 1)

    def __call__(self, image, action):  # only used to create all params at init
        e = self.embed(image)
        deter, prior_logits = self.img(jnp.zeros((e.shape[0], self.deter)),
                                       jnp.zeros((e.shape[0], self.stoch, self.classes)), action)
        post_logits = self.post(deter, e)
        f = jnp.concatenate([deter, jnp.zeros((e.shape[0], self.stoch * self.classes))], axis=-1)
        return post_logits, prior_logits, self.reward(f), self.decode(f), self.q(f, action)

    def embed(self, image):
        return self.encoder(image)

    def img(self, deter, stoch, action):
        """One prior step: (deter, stoch, action) -> (new deter, prior logits [..., stoch, classes])."""
        stoch_flat = stoch.reshape(stoch.shape[:-2] + (-1,))
        x = nn.silu(self.img_in_norm(self.img_in(jnp.concatenate([stoch_flat, action], axis=-1))))
        parts = self.gru_norm(self.gru_dense(jnp.concatenate([x, deter], axis=-1)))
        reset, cand, update = jnp.split(parts, 3, axis=-1)
        reset = jax.nn.sigmoid(reset)
        cand = jnp.tanh(reset * cand)
        update = jax.nn.sigmoid(update - 1.0)
        deter = update * cand + (1.0 - update) * deter
        h = nn.silu(self.prior_norm(self.prior_hid(deter)))
        logits = self.prior_out(h)
        return deter, logits.reshape(logits.shape[:-1] + (self.stoch, self.classes))

    def post(self, deter, embed):
        h = nn.silu(self.post_norm(self.post_hid(jnp.concatenate([deter, embed], axis=-1))))
        logits = self.post_out(h)
        return logits.reshape(logits.shape[:-1] + (self.stoch, self.classes))

    def reward(self, f):
        return self.reward_mlp(f)[..., 0]

    def decode(self, f):
        return self.decoder(f)

    def q(self, f, a):
        return self.q_mlp(jnp.concatenate([f, a.astype(jnp.float32)], axis=-1))[..., 0]


@lru_cache(maxsize=None)
def _net(deter: int, stoch: int, classes: int, hidden: int) -> _RSSMNet:
    return _RSSMNet(deter, stoch, classes, hidden)


def _net_for(cfg: Config) -> _RSSMNet:
    return _net(cfg.deter, cfg.stoch, cfg.classes, cfg.hidden)


def _apply(p: WMParams, method, *args):
    return _net_for(p.cfg).apply({"params": p.net}, *args, method=method)


def wm_init(cfg: Config, key, action_dim: int) -> WMParams:
    img = jnp.zeros((1, cfg.image, cfg.image, 3), jnp.uint8)
    net = _net_for(cfg).init(key, img, jnp.zeros((1, action_dim), jnp.float32))["params"]
    return WMParams(net, cfg)


def feat(state: RSSMState):
    """f32 [..., deter + stoch * classes]."""
    return jnp.concatenate([state.deter, state.stoch.reshape(state.stoch.shape[:-2] + (-1,))], axis=-1)


def agent_feat(state: RSSMState):
    """f32 [..., deter + stoch * classes]: `deter` and softmax(logits), the agent-side features (see the module
    docstring). Same width as `feat`; independent of the sampling key given `deter` and `logits`."""
    probs = jax.nn.softmax(state.logits, axis=-1)
    return jnp.concatenate([state.deter, probs.reshape(probs.shape[:-2] + (-1,))], axis=-1)


def reward_head(p: WMParams, f):
    """Predicted reward, f32 [...]."""
    return _apply(p, _RSSMNet.reward, f)


def decode(p: WMParams, f):
    """Reconstructed image mean in x / 255 - 0.5 space, f32 [..., 64, 64, 3] (linear output)."""
    return _apply(p, _RSSMNet.decode, f)


def q_head(p: WMParams, f, a):
    """Q_wm(feat, action): f32 [...]. Auxiliary; trained only by the ranking loss (Task 7)."""
    return _apply(p, _RSSMNet.q, f, a)


def _sample(key, logits):
    """Straight-through one-hot sample per categorical variable: [..., stoch, classes]."""
    idx = jax.random.categorical(key, logits, axis=-1)
    onehot = jax.nn.one_hot(idx, logits.shape[-1], dtype=logits.dtype)
    probs = jax.nn.softmax(logits, axis=-1)
    return onehot + probs - jax.lax.stop_gradient(probs)


def _zero_state(cfg: Config, batch: int) -> RSSMState:
    return RSSMState(jnp.zeros((batch, cfg.deter)),
                     jnp.zeros((batch, cfg.stoch, cfg.classes)),
                     jnp.zeros((batch, cfg.stoch, cfg.classes)))


def _where_first(first, x):
    return jnp.where(first.reshape(first.shape + (1,) * (x.ndim - first.ndim)), jnp.zeros_like(x), x)


def img_step(p: WMParams, state: RSSMState, action, key) -> RSSMState:
    """One prior step. `state` and `action` may carry any leading dims; `key` only affects the sample."""
    deter, logits = _apply(p, _RSSMNet.img, state.deter, state.stoch, action.astype(jnp.float32))
    return RSSMState(deter, logits, _sample(key, logits))


def _filter_step(p: WMParams, prev: RSSMState, action, embed, key) -> tuple[RSSMState, RSSMState]:
    """One filtering step from an already-embedded frame; shared by `observe` and `obs_step`."""
    k_post, k_prior = jax.random.split(key)
    deter, prior_logits = _apply(p, _RSSMNet.img, prev.deter, prev.stoch, action)
    post_logits = _apply(p, _RSSMNet.post, deter, embed)
    post = RSSMState(deter, post_logits, _sample(k_post, post_logits))
    prior = RSSMState(deter, prior_logits, _sample(k_prior, prior_logits))
    return post, prior


def obs_step(p: WMParams, prev_state: RSSMState, prev_action, image, key) -> tuple[RSSMState, RSSMState]:
    """One online filtering step: (posterior, prior) at the frame `image`, which `prev_action` led to.

    Use it for acting: the first step passes the zero state and a zero action (what `observe` uses at
    `is_first`), later steps pass the previous posterior and the action just taken. `image` is uint8
    [B, 64, 64, 3] and the state / action carry the same leading batch dim. With the per-step keys of
    `observe` (`jax.random.split(key, T)[t]`) iterating this reproduces `observe` on the same
    sequence; `key` is split into the same (posterior, prior) sampling keys.
    """
    embed = _apply(p, _RSSMNet.embed, jnp.asarray(image))
    return _filter_step(p, prev_state, jnp.asarray(prev_action, jnp.float32), embed, key)


def observe(p: WMParams, batch: SeqBatch, key) -> tuple[RSSMState, RSSMState]:
    """Filter a [B, T] batch: returns (posterior, prior) states, each leaf shaped [B, T, ...].

    The previous state and action are zeroed wherever `is_first`, so the state at a reset step
    does not depend on anything before it.
    """
    image = jnp.asarray(batch.image)
    action = jnp.asarray(batch.action, jnp.float32)
    is_first = jnp.asarray(batch.is_first)
    B, T = is_first.shape
    embed = _apply(p, _RSSMNet.embed, image)  # [B, T, E]

    def step(prev, xs):
        emb, act, first, k = xs
        prev = jax.tree_util.tree_map(lambda x: _where_first(first, x), prev)
        post, prior = _filter_step(p, prev, _where_first(first, act), emb, k)
        return post, (post, prior)

    xs = tuple(jnp.swapaxes(x, 0, 1) for x in (embed, action, is_first)) + (jax.random.split(key, T),)
    _, (post, prior) = jax.lax.scan(step, _zero_state(p.cfg, B), xs)
    swap = lambda s: jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), s)
    return swap(post), swap(prior)


def _kl_categorical(logits_p, logits_q):
    """KL(p || q) summed over the stochastic variables: [...]."""
    log_p = jax.nn.log_softmax(logits_p, axis=-1)
    log_q = jax.nn.log_softmax(logits_q, axis=-1)
    return jnp.sum(jnp.exp(log_p) * (log_p - log_q), axis=(-2, -1))


RankFn = Callable[[WMParams, Any, SeqBatch, Any], Any]


def wm_loss(p: WMParams, batch: SeqBatch, key, rank_fn: RankFn | None = None):
    """Base Phase 1 loss, plus `cfg.w_rank * rank_fn(p, post_feat, batch, key)` when given.

    loss = w_image * image + w_reward * reward_mse
           + kl_balance * max(KL(sg(post) || prior), kl_free)
           + (1 - kl_balance) * max(KL(post || sg(prior)), kl_free)

    where `image` is the squared reconstruction error summed over pixels and channels, averaged
    over [B, T] (with w_image = 0.5 this is the unit-variance Gaussian NLL, the Dreamer convention),
    and each KL is averaged over [B, T] before the clip (DreamerV2 "free_avg").
    `rank_fn` receives `post_feat` ([B, T, D], not stop-gradiented) and returns a scalar.
    """
    cfg = p.cfg
    k_obs, k_rank = jax.random.split(key)
    post, prior = observe(p, batch, k_obs)
    f = feat(post)

    target = jnp.asarray(batch.image).astype(jnp.float32) / 255.0 - 0.5
    sq_err = (decode(p, f) - target) ** 2
    image_sse = jnp.mean(jnp.sum(sq_err, axis=(-3, -2, -1)))
    reward_mse = jnp.mean((reward_head(p, f) - jnp.asarray(batch.reward, jnp.float32)) ** 2)

    sg = jax.lax.stop_gradient
    kl_prior = jnp.mean(_kl_categorical(sg(post.logits), prior.logits))  # trains the prior
    kl_post = jnp.mean(_kl_categorical(post.logits, sg(prior.logits)))   # regularizes the posterior
    kl_prior_loss = jnp.maximum(kl_prior, cfg.kl_free)
    kl_post_loss = jnp.maximum(kl_post, cfg.kl_free)

    loss = (cfg.w_image * image_sse + cfg.w_reward * reward_mse
            + cfg.kl_balance * kl_prior_loss + (1.0 - cfg.kl_balance) * kl_post_loss)
    metrics = {"image_sse": image_sse, "image_mse": sq_err.mean(), "reward_mse": reward_mse,
               "kl_prior": kl_prior, "kl_post": kl_post,
               "kl_prior_loss": kl_prior_loss, "kl_post_loss": kl_post_loss}
    if rank_fn is not None:
        rank = rank_fn(p, f, batch, k_rank)
        loss = loss + cfg.w_rank * rank
        metrics["rank"] = rank
    metrics["loss"] = loss
    return loss, metrics
