"""Phase 0: IQL critic on pixels (the teacher).

IQL never queries actions outside the dataset during training: V(s) is fit to an upper
expectile of the target twin-Q at dataset actions, and Q regresses onto r + gamma * discount * V(s').
No policy-extraction head is trained: nothing downstream uses a teacher policy. Consequently
`cfg.iql_temperature` is unused here (it is the advantage-weighting temperature of that head).

Design choices:
- Q and V use *separate* conv encoders. V's expectile loss therefore cannot reshape the Q
  encoder whose output (`teacher_feat`) feeds the Phase 1 kNN support check.
- Targets: Polyak-averaged copy of the Q encoder and both Q heads (`cfg.teacher_tau`).
- `random_shift` is applied independently to `image` and `next_image` each update. It draws one offset
  per stack, so the `cfg.frame_stack` frames of an input shift together.

Frame stacking: one frame carries no velocity, so every teacher input is the last `cfg.frame_stack`
frames of the episode on the channel axis, uint8 [B, 64, 64, 3 * frame_stack] oldest to newest (see
bcwm.data.frames). `train_teacher` draws stacked transitions, and `teacher_feat` / `teacher_q` expect
stacked images. The first frame of an episode repeats to fill the stack.

Host cost: interleaving the frames into channels on the host made batch sampling ~8x slower at
`frame_stack` 3 than at 1 (36 ms vs 4 ms for 256 transitions). `train_teacher` therefore samples with
`fold=False`, which returns uint8 [B, k, H, W, 3], and `teacher_update` folds that to [B, H, W, 3k] on the
device (`fold_frames`, bit-identical to the host fold). `teacher_update` also accepts an already-folded
[B, H, W, 3k] batch.
"""
from functools import partial
from typing import Any, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from bcwm import train_log
from bcwm.config import Config
from bcwm.data.frames import fold_frames
from bcwm.data.vd4rl import sample_transitions
from bcwm.nets import MLP, ConvEncoder, random_shift

# Architecture constants (not in Config: they are not tuned per run and do not enter the cache hash).
ENC_DEPTH = 32
HEAD_HIDDEN = 256
HEAD_LAYERS = 2
_Q_KEYS = ("q_enc", "q_head_0", "q_head_1")


class TeacherParams(NamedTuple):
    """Pytree. `online` holds every network ({q_enc, q_head_0, q_head_1, v_enc, v_head});
    `target` holds the Polyak-averaged copy of the Q networks only."""
    online: Any
    target: Any


class TeacherState(NamedTuple):
    params: TeacherParams
    opt_state: Any
    step: jax.Array


class _TeacherNet(nn.Module):
    def __call__(self, image, action):  # only used to create all params at init
        self.v(image)
        return self.q(image, action)

    def setup(self):
        self.q_enc = ConvEncoder(ENC_DEPTH)
        self.q_head_0 = MLP(HEAD_HIDDEN, HEAD_LAYERS, 1)
        self.q_head_1 = MLP(HEAD_HIDDEN, HEAD_LAYERS, 1)
        self.v_enc = ConvEncoder(ENC_DEPTH)
        self.v_head = MLP(HEAD_HIDDEN, HEAD_LAYERS, 1)

    def feat(self, image):
        return self.q_enc(image)

    def q(self, image, action):
        """Twin Q values, shape [2, B]."""
        return self.q_from_feat(self.q_enc(image), action)

    def q_from_feat(self, f, action):
        """Twin Q values from Q-encoder features `f` (= `feat(image)`), shape [2, B]."""
        x = jnp.concatenate([f, action.astype(jnp.float32)], axis=-1)
        return jnp.stack([self.q_head_0(x)[..., 0], self.q_head_1(x)[..., 0]])

    def v(self, image):
        return self.v_head(self.v_enc(image))[..., 0]


_NET = _TeacherNet()


def init_teacher(cfg: Config, key, action_dim: int) -> TeacherState:
    img = jnp.zeros((1, cfg.image, cfg.image, 3 * cfg.frame_stack), jnp.uint8)
    online = _NET.init(key, img, jnp.zeros((1, action_dim)))["params"]
    target = {k: online[k] for k in _Q_KEYS}
    tx = optax.adam(cfg.teacher_lr)
    return TeacherState(TeacherParams(online, target), tx.init(online), jnp.zeros((), jnp.int32))


def expectile_loss(diff, tau):
    """Asymmetric L2 on diff = target - prediction: weight tau where diff >= 0, 1 - tau where diff < 0."""
    weight = jnp.abs(tau - (diff < 0).astype(jnp.float32))
    return jnp.mean(weight * diff ** 2)


def td_target(reward, discount, v_next, gamma):
    """Q regression target r + gamma * discount * V(s'); discount 0 (terminal) does not bootstrap."""
    return reward + gamma * discount * v_next


def v_loss_fn(online, target, image, action, cfg: Config):
    """Expectile regression of V(s) toward min twin target-Q at dataset actions.
    Gradients flow only into the V networks (the target params are a separate argument)."""
    q_tgt = jax.lax.stop_gradient(
        _NET.apply({"params": target}, image, action, method=_TeacherNet.q).min(axis=0))
    v = _NET.apply({"params": online}, image, method=_TeacherNet.v)
    return expectile_loss(q_tgt - v, cfg.expectile), v


def q_loss_fn(online, td, image, action):
    """Sum over the two Q heads of the per-head MSE to `td`. Gradients flow only into the Q networks."""
    q = _NET.apply({"params": online}, image, action, method=_TeacherNet.q)
    return jnp.mean((q - td) ** 2) * 2.0, q


@partial(jax.jit, static_argnames="cfg")
def teacher_update(state: TeacherState, batch, key, *, cfg: Config):
    """One IQL step on a TransBatch of jnp arrays. Returns (new_state, metrics). `image` / `next_image` are
    uint8 [B, H, W, 3k] or, unfolded, [B, k, H, W, 3] (folded here on the device)."""
    k_img, k_next = jax.random.split(key)
    image, next_image = (fold_frames(x) if x.ndim == 5 else x for x in (batch.image, batch.next_image))
    image = random_shift(k_img, image, cfg.shift_pad)
    next_image = random_shift(k_next, next_image, cfg.shift_pad)
    action = batch.action.astype(jnp.float32)
    params = state.params

    v_next = _NET.apply({"params": params.online}, next_image, method=_TeacherNet.v)
    td = jax.lax.stop_gradient(td_target(batch.reward, batch.discount, v_next, cfg.gamma))

    def loss_fn(online):
        v_loss, v = v_loss_fn(online, params.target, image, action, cfg)
        q_loss, q = q_loss_fn(online, td, image, action)
        return v_loss + q_loss, {"v_loss": v_loss, "q_loss": q_loss,
                                 "q_mean": q.mean(), "v_mean": v.mean()}

    (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params.online)
    tx = optax.adam(cfg.teacher_lr)
    updates, opt_state = tx.update(grads, state.opt_state, params.online)
    online = optax.apply_updates(params.online, updates)
    target = optax.incremental_update({k: online[k] for k in _Q_KEYS}, params.target, cfg.teacher_tau)
    return TeacherState(TeacherParams(online, target), opt_state, state.step + 1), metrics


def train_teacher(cfg: Config, train_eps: list[dict], key, log_path=None) -> TeacherParams:
    """Run `cfg.teacher_steps` IQL updates on transitions sampled from `train_eps`. Metrics are logged
    (to `log_path`, if given) and checked for finiteness every `train_log.LOG_EVERY` steps and at the
    last step; a non-finite value raises FloatingPointError."""
    k_init, k_loop, k_seed = jax.random.split(key, 3)
    rng = np.random.default_rng(int(jax.random.randint(k_seed, (), 0, 2 ** 31 - 1)))
    action_dim = train_eps[0]["action"].shape[-1]
    state = init_teacher(cfg, k_init, action_dim)
    for i in range(cfg.teacher_steps):
        batch = jax.tree_util.tree_map(
            jnp.asarray, sample_transitions(train_eps, cfg.teacher_batch, rng, cfg.frame_stack, fold=False))
        state, metrics = teacher_update(state, batch, jax.random.fold_in(k_loop, i), cfg=cfg)
        if train_log.should_log(i + 1, cfg.teacher_steps):
            train_log.log_metrics(log_path, "teacher", i + 1, metrics)
    return state.params


@jax.jit
def teacher_q(p: TeacherParams, image, action):
    """min over the twin Q heads at (image, action): f32 [B]."""
    return teacher_q_from_feat(p, teacher_feat(p, image), action)


@jax.jit
def teacher_q_from_feat(p: TeacherParams, feat, action):
    """`teacher_q` from precomputed `teacher_feat(p, image)` features: f32 [B]. Lets a caller score
    several actions per state without re-encoding the image for each."""
    return _NET.apply({"params": p.online}, feat, action, method=_TeacherNet.q_from_feat).min(axis=0)


@jax.jit
def teacher_feat(p: TeacherParams, image):
    """Q-encoder output that the Q heads consume: f32 [B, F], F = 32 * ENC_DEPTH. `image` is a stack of
    `cfg.frame_stack` frames, uint8 [B, 64, 64, 3 * frame_stack]."""
    return _NET.apply({"params": p.online}, image, method=_TeacherNet.feat)
