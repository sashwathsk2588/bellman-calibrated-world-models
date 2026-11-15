"""Phase 3: TD3+BC actor-critic on frozen world-model latents, with gated imagined rollouts.

Each step trains on a real batch of 1-step transitions from the frozen `LatentData` and (after warmup)
an imagined batch from `imagine_truncated`:

    real target (TD3)   y = r + gamma * discount * min_i Q_targ_i(f', clip(pi_targ(f') + eps, -1, 1)),
                        eps = clip(N(0, policy_noise), +-noise_clip)
    critic loss         mean_B(TD_real^2) + sum_B(w * TD_img^2) / max(sum_B w, 1)
                        (TD^2 is summed over the twin critics; w is the imagined batch weight)
    actor (TD3+BC)      maximise  lambda * Q_1(f, pi(f)) - mean_{B,A}((pi(f) - a_data)^2)  on the real batch
                        (element mean, as F.mse_loss in the reference, which bc_alpha = 2.5 is tuned for),
                        lambda = bc_alpha / sg(mean |Q_1|); every `policy_delay` steps, with Polyak
                        target updates (`agent_tau`) on the same steps.
    actor feature noise with `actor_feat_noise` = sigma > 0, the actor loss feeds the actor
                        f + N(0, sigma^2) (fresh per step, isotropic over agent_feat's deter + class-probability
                        columns): pi = pi(f + eps) in both the BC and the Q term, while the critic still scores
                        Q_1(f, pi) at the clean f. The critic loss, TD target, rollout, evaluation and every
                        recalibration see clean features. It smooths the actor over the latent neighbourhood the
                        eval filter visits (fix 1 of docs/superpowers/findings/2026-11-12-cheetah-flips.md; R14's
                        train / eval-filter BC error was 0.004 / 0.06). The noise key is `fold_in(key, 2)`, drawn
                        only when sigma > 0 (cfg is static), so sigma = 0 compiles the unchanged step. Not
                        `fold_in(key, 1)`: on JAX 0.10.2 that equals `split(key)[1]` = k_img, which the imagined
                        rollout already consumes; index 2 is disjoint from both halves of that split.

Imagination uses the deterministic current actor as `policy_fn` and `target_value` (min target twin at
pi_targ, no smoothing noise) as `q_target_fn`; `target_value` is also the value function the Bellman
error estimator is calibrated against.

Recalibration (eager, between jitted steps; pieces in `bcwm.agent.recalib`): the first `warmup_steps`
are real-only. At step `warmup_steps` and every `refit_every` steps after, the Bellman error head is
refit on train segments and recalibrated on held-out ones (for every arm), `err_threshold` is reset to
`err_threshold_rel * std(real 1-step held-out targets)`, and each arm's gate is rebuilt:

    ours / no_support          calibrated_bellman at err_threshold (with / without support)
    no_rank                    the `ours` gate (calibrated_bellman, with support) on the unranked world model
                               that `base` trains (`ArmSpec.ranked = False`)
    base                       fixed signal at +inf (no support): always runs to H_max
    fixed / ensemble / pixel / no_calib
                               threshold matched to the mean length the `ours` rule gives on the same
                               MATCH_BATCH dataset start states (pixel fits its own head + calibrator).
                               `fixed` (with support) uses the `horizon` signal: each imagined rollout gets
                               an integer horizon floor(t) + (u < frac(t)) with u ~ U[0, 1) drawn per
                               rollout, so the mean horizon tracks the matched t continuously

Re-matching: the policy drifts between refits, so the matched arms (the four above) also re-match their
threshold every `rematch_every` steps counted from `warmup_steps`, on steps that are not refit steps. A
re-match recomputes the `ours` target length under the current params with the gate's current head,
calibrator and `err_threshold` (all unchanged until the next refit), then searches the arm's threshold
against it again (`_match`, shared with the refit); `info["rematches"]` counts them since the last
refit. Its keys come from `fold_in(k_refit, step)` and it never draws from the shared `rng`.

Actor early stopping (R15 in docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md; fix 2 of the cheetah-flips
findings): every `actor_es_every` agent steps `train_agent` computes the actor's noise-free BC mse on the held-out
latents (`held_bc_mse` on `held_lat`, offline data only). min_delta semantics: any lower mse becomes the best and its
actor is kept (the one restored), while a separate patience reference moves only on a relative gain of at least
`ACTOR_ES_MIN_GAIN` (1%) over it, which also resets the count of failing checks. After `actor_es_patience`
failing checks the best actor is restored into both `actor` and `actor_targ` (so the critic's TD target evaluates the
deployed policy) and the actor is frozen: `train_step`'s traced `actor_live` goes False, which stops the actor, its
target and the actor Adam state, while the critic and its target keep training. Patience 0 (the default) never
freezes; the checks still run as a diagnostic and draw no RNG, so patience 0 is bit-identical to the pre-R15 loop.
Each checkpoint's metrics carry `actor_held_bc_mse` (the current actor's; reused from a check at the same step, and
`actor_es_best` once frozen), `actor_frozen_at` (-1 while live) and `actor_es_best` (NaN before the first check);
`pipeline.run` logs them as `agent_actor_*` columns.
"""
import logging
import math
from dataclasses import dataclass, field
from functools import partial
from types import SimpleNamespace
from typing import Any, Callable, NamedTuple, Optional

import flax.linen as nn
import flax.struct
import jax
import jax.numpy as jnp
import numpy as np
import optax

from bcwm.agent import recalib
from bcwm.agent.latents import LatentData, device_budget, device_latents, encode_episodes, take
from bcwm.agent.rollout import ImaginedBatch, imagine_truncated
from bcwm.calib.estimator import ConformalCalibrator, HeadParams
from bcwm.config import Config
from bcwm.nets import MLP
from bcwm.stopping import EnsParams, StopSignal
from bcwm.support.knn import KnnSupport
from bcwm.world_model.rssm import WMParams

log = logging.getLogger(__name__)

AGENT_HIDDEN = 256  # architecture constants (not in Config, like bcwm.teacher.iql)
AGENT_LAYERS = 2
LAMBDA_FLOOR = 1e-6  # guards bc_alpha / mean|Q| against an exactly-zero critic
# Actor early stopping (R15): a check counts as progress only if it beats the best held-out BC mse by this relative
# margin. Not a Config field and in no hash: changing it needs its own ruling and a stamp bump.
ACTOR_ES_MIN_GAIN = 0.01

_MATCHED = ("ensemble", "calibrated_pixel", "raw_bellman", "horizon")
_KINDS = ("fixed", "calibrated_bellman") + _MATCHED


# --------------------------------------------------------------------------- networks
@flax.struct.dataclass
class AgentParams:
    """Actor, twin critics and their Polyak targets; `action_dim` is static."""
    actor: Any
    critic: Any
    actor_targ: Any
    critic_targ: Any
    action_dim: int = flax.struct.field(pytree_node=False)


def _actor_net(action_dim: int) -> MLP:
    return MLP(AGENT_HIDDEN, AGENT_LAYERS, action_dim)


class _TwinCritic(nn.Module):
    @nn.compact
    def __call__(self, f, a):
        x = jnp.concatenate([f, a.astype(jnp.float32)], axis=-1)
        return jnp.stack([MLP(AGENT_HIDDEN, AGENT_LAYERS, 1, name=f"q{i}")(x)[..., 0] for i in range(2)])


_CRITIC = _TwinCritic()


def _pi(actor, action_dim: int, f):
    return jnp.tanh(_actor_net(action_dim).apply({"params": actor}, f))


def _twin(critic, f, a):
    """Both critics, f32 [2, B]."""
    return _CRITIC.apply({"params": critic}, f, a)


def act(p: AgentParams, f):
    """Deterministic policy pi(f) in [-1, 1]: f32 [B, A]."""
    return _pi(p.actor, p.action_dim, f)


def q_min(p: AgentParams, f, a):
    """min over the online twin critics, f32 [B]."""
    return _twin(p.critic, f, a).min(axis=0)


def target_value(p: AgentParams, f):
    """V(f) = min_i Q_targ_i(f, pi_targ(f)), no smoothing noise: f32 [B]. The imagination
    `q_target_fn` and the calibration `value_fn`."""
    return _twin(p.critic_targ, f, _pi(p.actor_targ, p.action_dim, f)).min(axis=0)


class TrainState(NamedTuple):
    params: AgentParams
    critic_opt: Any
    actor_opt: Any
    step: jax.Array  # updates done so far


def init_train_state(cfg: Config, key, feat_dim: int, action_dim: int) -> TrainState:
    k_a, k_c = jax.random.split(key)
    f0, a0 = jnp.zeros((1, feat_dim)), jnp.zeros((1, action_dim))
    actor = _actor_net(action_dim).init(k_a, f0)["params"]
    critic = _CRITIC.init(k_c, f0, a0)["params"]
    tx = optax.adam(cfg.agent_lr)
    return TrainState(AgentParams(actor, critic, actor, critic, action_dim),
                      tx.init(critic), tx.init(actor), jnp.zeros((), jnp.int32))


# --------------------------------------------------------------------------- losses and step
class RealBatch(NamedTuple):
    feat: jax.Array       # f32 [B, D]
    action: jax.Array     # f32 [B, A]
    reward: jax.Array     # f32 [B]
    discount: jax.Array   # f32 [B]
    next_feat: jax.Array  # f32 [B, D]


def real_batch(lat: LatentData, idx) -> RealBatch:
    t = take(lat, idx)
    return RealBatch(*(jnp.asarray(x) for x in (t.feat, t.action, t.reward, t.discount, t.next_feat)))


def real_td_target(p: AgentParams, real: RealBatch, key, cfg: Config):
    noise = jnp.clip(cfg.policy_noise * jax.random.normal(key, real.action.shape), -cfg.noise_clip, cfg.noise_clip)
    a_next = jnp.clip(_pi(p.actor_targ, p.action_dim, real.next_feat) + noise, -1.0, 1.0)
    q_next = _twin(p.critic_targ, real.next_feat, a_next).min(axis=0)
    return jax.lax.stop_gradient(real.reward + cfg.gamma * real.discount * q_next)


def critic_loss(critic, real: RealBatch, y, img: Optional[ImaginedBatch]):
    """(loss, (real TD^2 mean, weighted imagined TD^2 term)); img=None is the real-only loss."""
    td_real = ((_twin(critic, real.feat, real.action) - y) ** 2).sum(axis=0).mean()
    if img is None:
        return td_real, (td_real, jnp.zeros(()))
    td_img = ((_twin(critic, img.feat0, img.action0) - img.target) ** 2).sum(axis=0)
    img_term = jnp.sum(img.weight * td_img) / jnp.maximum(jnp.sum(img.weight), 1.0)
    return td_real + img_term, (td_real, img_term)


def actor_input(feat, sigma: float, key):
    """The actor's training input: `feat + sigma * N(0, 1)`, or `feat` itself (no RNG draw) when sigma == 0."""
    if sigma < 0:
        raise ValueError(f"actor_feat_noise must be >= 0, got {sigma!r}")
    if sigma == 0:
        return feat
    if key is None:
        raise ValueError("actor_feat_noise > 0 needs a PRNG key")
    return feat + sigma * jax.random.normal(key, feat.shape, feat.dtype)


def actor_loss(actor, critic, real: RealBatch, cfg: Config, action_dim: int, key=None):
    """Negated TD3+BC objective on the real batch (lambda's denominator is stop-gradient). With
    `cfg.actor_feat_noise` > 0 the actor acts on `actor_input(real.feat, ...)`; the critic scores at `real.feat`."""
    pi = _pi(actor, action_dim, actor_input(real.feat, cfg.actor_feat_noise, key))
    q = _twin(critic, real.feat, pi)[0]
    lam = cfg.bc_alpha / jax.lax.stop_gradient(jnp.maximum(jnp.abs(q).mean(), LAMBDA_FLOOR))
    return -(lam * q.mean()) + jnp.mean((pi - real.action) ** 2)  # BC: mean over batch AND action dims


@partial(jax.jit, static_argnames=("action_dim",))
def held_bc_mse(actor, action_dim: int, feat, action):
    """Noise-free BC error of `actor` on (feat, action): the mean over transitions and action dims, as the actor
    loss's BC term. The early-stop statistic (R15), computed on the held-out latents."""
    return jnp.mean((_pi(actor, action_dim, feat) - action) ** 2)


@partial(jax.jit, static_argnames=("cfg", "imagine"))
def train_step(state: TrainState, wm: WMParams, real: RealBatch, start, signal, threshold, support, key,
               actor_live=True, *, cfg: Config, imagine: bool):
    """One update. With imagine=False (warmup) `start` / `signal` / `support` are ignored (pass None).

    `actor_live` is a traced bool (pass `jnp.bool_`, so both values share one compile): False (the actor is frozen
    by early stopping) keeps the actor, `actor_targ` and the actor Adam state as they are, while the critic and its
    Polyak target still update on their `policy_delay` steps. The `True` default exists only for backward-compatible
    callers; `train_agent` always passes a `jnp.bool_`. An omitted argument may compile as a separate jit entry."""
    p = state.params
    k_noise, k_img = jax.random.split(key)
    y = real_td_target(p, real, k_noise, cfg)
    img = None
    if imagine:
        img = imagine_truncated(wm, partial(act, p), partial(target_value, p), signal, threshold, support,
                                start, cfg.H_max, cfg.gamma, k_img)
    tx = optax.adam(cfg.agent_lr)
    (c_loss, (real_td, img_td)), g = jax.value_and_grad(critic_loss, has_aux=True)(p.critic, real, y, img)
    updates, critic_opt = tx.update(g, state.critic_opt, p.critic)
    critic = optax.apply_updates(p.critic, updates)

    # fold_in(key, 0 / 1) equal split(key)'s k_noise / k_img on this JAX, so 2 is the first index no other draw uses
    k_actor = jax.random.fold_in(key, 2) if cfg.actor_feat_noise > 0 else None  # sigma = 0: no extra draw
    a_loss, g = jax.value_and_grad(actor_loss)(p.actor, critic, real, cfg, p.action_dim, k_actor)
    updates, actor_opt = tx.update(g, state.actor_opt, p.actor)
    actor = optax.apply_updates(p.actor, updates)
    do_delay = (state.step + 1) % cfg.policy_delay == 0
    do_actor = do_delay & actor_live  # actor_live = True: exactly do_delay, so the live step is unchanged
    pick = lambda c, new, old: jax.tree_util.tree_map(lambda n, o: jnp.where(c, n, o), new, old)
    new_params = AgentParams(pick(do_actor, actor, p.actor), critic,
                             pick(do_actor, optax.incremental_update(actor, p.actor_targ, cfg.agent_tau), p.actor_targ),
                             pick(do_delay, optax.incremental_update(critic, p.critic_targ, cfg.agent_tau),
                                  p.critic_targ), p.action_dim)
    new_state = TrainState(new_params, critic_opt, pick(do_actor, actor_opt, state.actor_opt), state.step + 1)

    metrics = {"critic_loss": c_loss, "actor_loss": a_loss, "real_td": real_td, "img_td": img_td,
               "td_target_mean": y.mean(), "mean_len": jnp.zeros(()), "zero_len_frac": jnp.zeros(())}
    if imagine:  # real-only steps report 0 for both, so they add nothing to the imagined-step sums
        metrics["mean_len"] = img.length.astype(jnp.float32).mean()
        metrics["zero_len_frac"] = (img.length == 0).astype(jnp.float32).mean()
    return new_state, metrics


# --------------------------------------------------------------------------- arms and context
@dataclass(frozen=True)
class ArmSpec:
    name: str
    use_support: bool
    signal_kind: str
    ranked: bool = True  # False: the arm trains on the world model made with `w_rank = 0` (see `run.cache_keys`)


ARMS = {
    "base": ArmSpec("base", False, "fixed", ranked=False),
    "ours": ArmSpec("ours", True, "calibrated_bellman"),
    "ensemble": ArmSpec("ensemble", True, "ensemble"),
    "pixel": ArmSpec("pixel", True, "calibrated_pixel"),
    "fixed": ArmSpec("fixed", True, "horizon"),
    "no_support": ArmSpec("no_support", False, "calibrated_bellman"),
    "no_calib": ArmSpec("no_calib", True, "raw_bellman"),
    "no_rank": ArmSpec("no_rank", True, "calibrated_bellman", ranked=False),
}


@dataclass(frozen=True)
class AgentContext:
    """Estimator state handed to checkpoints. head / calib are always the Bellman pair (None before the
    first refit); threshold is the arm's gate threshold (None before the first refit). mean_len and
    zero_len_frac average the imagined batches since the previous checkpoint (0.0 if none). metrics
    holds the mean losses since the previous checkpoint, the current err_threshold, the matching target
    (matched arms) and `warnings` from the latest refit."""
    head: Optional[HeadParams]
    calib: Optional[ConformalCalibrator]
    threshold: Optional[float]
    mean_len: float
    zero_len_frac: float
    metrics: dict = field(default_factory=dict)


class _Gate(NamedTuple):
    signal: StopSignal
    threshold: float
    head: HeadParams
    calib: ConformalCalibrator
    info: dict


def _refit(cfg: Config, arm: ArmSpec, wm, p: AgentParams, train_eps, heldout_eps, train_lat: LatentData,
           held_lat: LatentData, support, ens, rng: np.random.Generator, key) -> _Gate:
    k_bell, k_pix, k_match = jax.random.split(key, 3)
    train_segs = recalib.sample_segments(train_eps, recalib.N_SEGMENTS_TRAIN, cfg.H_max, rng, cfg.burn_in)
    held_segs = recalib.sample_segments(heldout_eps, recalib.N_SEGMENTS_HELDOUT, cfg.H_max, rng, cfg.burn_in)
    head, calib = recalib.fit_estimator(cfg, wm, target_value, p, train_segs, held_segs, "bellman", k_bell)
    err_thr = recalib.err_threshold(cfg, target_value, p, held_lat)
    info = {"err_threshold": err_thr, "warnings": [], "rematches": 0}
    ours = StopSignal(kind="calibrated_bellman", head=head, calib=calib)
    kind = arm.signal_kind
    if kind == "fixed":
        return _Gate(StopSignal(kind="fixed"), math.inf, head, calib, info)
    if kind == "calibrated_bellman":
        return _Gate(ours, err_thr, head, calib, info)
    if kind == "ensemble":
        signal = StopSignal(kind="ensemble", ens=ens)
    elif kind == "raw_bellman":
        signal = StopSignal(kind="raw_bellman", head=head)
    elif kind == "horizon":
        signal = StopSignal(kind="horizon")
    else:
        p_head, p_calib = recalib.fit_estimator(cfg, wm, target_value, p, train_segs, held_segs, "pixel", k_pix)
        signal = StopSignal(kind="calibrated_pixel", head=p_head, calib=p_calib)
    thr, match_info = _match(cfg, arm, wm, p, ours, err_thr, signal, train_lat, support, k_match)
    info.update(match_info)
    return _Gate(signal, thr, head, calib, info)


def _match(cfg: Config, arm: ArmSpec, wm, p: AgentParams, ours_signal: StopSignal, err_thr: float,
           signal: StopSignal, train_lat: LatentData, support, key) -> tuple[float, dict]:
    """Threshold for the matched arm's `signal` whose mean imagined length on MATCH_BATCH dataset start
    states equals what the `ours` rule (`ours_signal` at `err_thr`, with support) gives under `p`.
    Returns `(threshold, info)`, info = target_mean_len, matched_mean_len, warnings (this match only).

    Shared by `_refit` and the between-refit re-match, which pass the gate's current head / calibrator
    inside the signals. For the `horizon` arm the per-rollout uniforms are drawn here from `key`, so the
    len_fn is a function of `key` alone. Start states (and those uniforms) come from a generator seeded
    from `key`, never the shared `rng`: only matched arms draw them, so drawing from `rng` would
    desynchronise the real-batch stream of arms that share a seed."""
    k_roll, k_match = jax.random.split(key)
    match_rng = np.random.default_rng(int(jax.random.randint(k_match, (), 0, 2 ** 31 - 1)))
    start = take(train_lat, match_rng.integers(0, len(train_lat.reward), recalib.MATCH_BATCH)).start
    arm_support = support if arm.use_support else None

    def lengths(sig, thr, sup):
        return np.asarray(recalib.rollout_lengths(wm, act, target_value, p, sig, jnp.asarray(thr, jnp.float32),
                                                  sup, start, k_roll, cfg))

    if arm.signal_kind == "horizon":  # fractional t -> per-rollout integer horizons; u fixed within this match
        u_match = match_rng.random(recalib.MATCH_BATCH)
        arm_lengths = lambda t: lengths(signal, recalib.horizon_thresholds(t, u_match), arm_support)
    else:
        arm_lengths = lambda t: lengths(signal, t, arm_support)
    target = float(lengths(ours_signal, err_thr, support).mean())
    scores = recalib.rollout_scores(wm, act, p, signal, start, k_roll, cfg.H_max)
    thr, warning = recalib.matched_threshold(arm_lengths, target, scores)
    info = {"target_mean_len": target, "matched_mean_len": float(arm_lengths(thr).mean()), "warnings": []}
    if warning:
        log.warning("arm %s: %s", arm.name, warning)
        info["warnings"].append(warning)
    return thr, info


def _rematch(cfg: Config, arm: ArmSpec, wm, p: AgentParams, gate: _Gate, train_lat: LatentData, support,
             key) -> _Gate:
    """Between-refit re-match: the policy has drifted since the refit, so recompute the `ours` target length
    under the current params `p` and re-match the arm's threshold to it. The gate's head, calibrator,
    arm signal (incl. the pixel head / calibrator) and `err_threshold` are the refit's and stay as is.
    `info["rematches"]` counts re-matches since the refit; the new match's warnings are appended."""
    ours = StopSignal(kind="calibrated_bellman", head=gate.head, calib=gate.calib)
    thr, match_info = _match(cfg, arm, wm, p, ours, gate.info["err_threshold"], gate.signal, train_lat, support, key)
    info = {**gate.info, **match_info, "warnings": gate.info["warnings"] + match_info["warnings"],
            "rematches": gate.info["rematches"] + 1}
    return gate._replace(threshold=thr, info=info)


def _validate(arm: ArmSpec, support, ens):
    if arm.signal_kind not in _KINDS:
        raise ValueError(f"arm {arm.name!r}: unknown signal_kind {arm.signal_kind!r}; known: {_KINDS}")
    if arm.signal_kind == "ensemble" and ens is None:
        raise ValueError(f"arm {arm.name!r} uses the ensemble signal: pass ens (EnsParams)")
    if (arm.use_support or arm.signal_kind in _MATCHED) and support is None:
        raise ValueError(f"arm {arm.name!r} needs support (KnnSupport): it gates on support "
                         f"or matches the `ours` rule, which does")


# --------------------------------------------------------------------------- training loop
def actor_es_init() -> SimpleNamespace:
    """Fresh early-stop state (R15): best mse / actor, patience reference, failing-check count, freeze step (-1 =
    live), the traced `actor_live` flag, and the last check's (step, mse)."""
    return SimpleNamespace(best=math.inf, best_actor=None, ref=math.inf, bad=0, frozen_at=-1, live=jnp.bool_(True),
                           last=None)


def actor_es_update(es, mse: float, actor, patience: int) -> bool:
    """The R15 decision rule for one check with held-out BC mse `mse`, updating `es` in place; True when this check
    freezes (patience > 0 and `patience` consecutive failing checks). The best actor and its mse follow any lower mse;
    the patience reference `es.ref` moves only on a relative gain of at least ACTOR_ES_MIN_GAIN over it, and that gain
    resets the count. Pure bookkeeping (no RNG, no device work): `train_agent` and
    `scripts/bc_frozen_latents.py`'s freeze-point summary share it."""
    if mse < es.best:
        es.best, es.best_actor = mse, actor
    if mse < es.ref * (1.0 - ACTOR_ES_MIN_GAIN):
        es.ref, es.bad = mse, 0
    else:
        es.bad += 1
    return patience > 0 and es.bad >= patience


def _early_stop_check(cfg: Config, es, state: TrainState, done: int, held_feat, held_action) -> TrainState:
    """One actor early-stop check at agent step `done` (R15), updating `es` in place. min_delta semantics, with two
    quantities: the best actor and its mse follow any lower mse (that actor is the one restored), while the patience
    reference `es.ref` moves only on a relative gain of at least ACTOR_ES_MIN_GAIN over it, which also resets the
    count of failing checks. So a steady sub-1% creep accumulates against a fixed reference instead of freezing an
    improving actor. At `actor_es_patience` failing checks (0 = never) the best actor is restored into `actor` and
    `actor_targ` and `es.live` turns False, so `train_step` stops the actor side from then on."""
    p = state.params
    mse = float(held_bc_mse(p.actor, p.action_dim, held_feat, held_action))
    es.last = (done, mse)
    if actor_es_update(es, mse, p.actor, cfg.actor_es_patience):
        es.frozen_at, es.live = done, jnp.bool_(False)
        log.info("actor early stop at step %d: restoring the best actor (held-out BC mse %.5f)", done, es.best)
        return state._replace(params=p.replace(actor=es.best_actor, actor_targ=es.best_actor))
    return state


_AUTO = object()  # sentinel: `device_bytes` defaults to `device_budget()`, which None would not express


def train_agent(cfg: Config, arm: ArmSpec, wm: WMParams, train_eps: list[dict], heldout_eps: list[dict],
                support: Optional[KnnSupport], ens: Optional[EnsParams], key,
                on_checkpoint: Callable[[int, AgentParams, AgentContext], None],
                latents: Optional[tuple[LatentData, LatentData]] = None,
                device_bytes: Any = _AUTO) -> AgentParams:
    """Run `cfg.agent_steps` updates for `arm`; `on_checkpoint(steps_done, params, ctx)` fires every
    `cfg.ckpt_every` steps and after the last step. Returns the final params.

    `latents=(train_lat, held_lat)` are the frozen-WM encodings of `train_eps` / `heldout_eps`; when
    given they are used as is (so a caller that already encoded them, e.g. to fit the support index,
    shares exactly the same latents), otherwise they are encoded here.

    `device_bytes` caps a device copy of `train_lat` (default `device_budget()`; None keeps it on the
    host). When the copy fits, the per-step real batch and start states are gathered from it with the
    same `rng` draws in the same order, so batches are identical to the host path. Refits, re-matches
    and diagnostics always use the host `LatentData`.

    The actor early-stop check (R15) always copies `held_lat.feat` and `held_lat.action` to the device once, about
    |held| x feat_dim x 4 B (~55 MB at full size). That copy is outside `device_bytes` and happens even when
    `device_bytes` is None."""
    _validate(arm, support, ens)
    if cfg.actor_es_every <= 0 or cfg.actor_es_patience < 0:
        raise ValueError(f"need actor_es_every > 0 and actor_es_patience >= 0, got {cfg.actor_es_every!r} / "
                         f"{cfg.actor_es_patience!r}")
    k_tr, k_ho, k_init, k_loop, k_refit, k_seed = jax.random.split(key, 6)
    if latents is None:
        train_lat, held_lat = encode_episodes(wm, train_eps, k_tr), encode_episodes(wm, heldout_eps, k_ho)
    else:
        train_lat, held_lat = latents
    rng = np.random.default_rng(int(jax.random.randint(k_seed, (), 0, 2 ** 31 - 1)))
    n = len(train_lat.reward)
    dev_lat = device_latents(train_lat, device_budget() if device_bytes is _AUTO else device_bytes)
    src = train_lat if dev_lat is None else dev_lat
    ix = (lambda a: a) if dev_lat is None else jnp.asarray  # host indices -> device indices
    state = init_train_state(cfg, k_init, train_lat.feat.shape[-1], train_lat.action.shape[-1])
    gate_support = support if arm.use_support else None
    gate: Optional[_Gate] = None
    # Horizon jitter has its own generator (derived from k_seed, never the shared `rng`), so it cannot
    # shift the real-batch stream that arms of one seed share.
    horizon_rng = np.random.default_rng(int(jax.random.randint(jax.random.fold_in(k_seed, 1), (), 0, 2 ** 31 - 1)))
    sums, n_steps, n_img = {}, 0, 0
    # actor early stopping (R15): no RNG, so the real-batch / imagination streams are the same at any patience
    held_feat, held_action = jnp.asarray(held_lat.feat), jnp.asarray(held_lat.action)
    es = actor_es_init()
    for i in range(cfg.agent_steps):
        imagine = i >= cfg.warmup_steps
        if imagine and (i - cfg.warmup_steps) % cfg.refit_every == 0:
            gate = _refit(cfg, arm, wm, state.params, train_eps, heldout_eps, train_lat, held_lat,
                          support, ens, rng, jax.random.fold_in(k_refit, i))
        elif imagine and arm.signal_kind in _MATCHED and (i - cfg.warmup_steps) % cfg.rematch_every == 0:
            gate = _rematch(cfg, arm, wm, state.params, gate, train_lat, support, jax.random.fold_in(k_refit, i))
        real = real_batch(src, ix(rng.integers(0, n, cfg.batch_real)))
        if imagine:
            start = jax.tree_util.tree_map(jnp.asarray, take(src, ix(rng.integers(0, n, cfg.batch_img))).start)
            if arm.signal_kind == "horizon":
                thr = jnp.asarray(recalib.horizon_thresholds(gate.threshold, horizon_rng.random(cfg.batch_img)))
            else:
                thr = jnp.float32(gate.threshold)
            state, m = train_step(state, wm, real, start, gate.signal, thr, gate_support,
                                  jax.random.fold_in(k_loop, i), es.live, cfg=cfg, imagine=True)
        else:
            state, m = train_step(state, wm, real, None, None, jnp.float32(0.0), None,
                                  jax.random.fold_in(k_loop, i), es.live, cfg=cfg, imagine=False)
        sums = {k: sums.get(k, 0.0) + v for k, v in m.items()}  # device-side adds: no per-step sync
        n_steps, n_img = n_steps + 1, n_img + int(imagine)
        done = i + 1
        if es.frozen_at < 0 and done % cfg.actor_es_every == 0:
            state = _early_stop_check(cfg, es, state, done, held_feat, held_action)
        if done % cfg.ckpt_every == 0 or done == cfg.agent_steps:
            metrics = {k: float(sums[k]) / n_steps for k in ("critic_loss", "actor_loss", "real_td", "img_td", "td_target_mean")}
            if not all(np.isfinite(v) for v in metrics.values()):
                raise FloatingPointError(f"agent training diverged at step {done}: {metrics}")
            metrics["device_latents"] = float(dev_lat is not None)
            if es.frozen_at >= 0:  # the frozen actor is the best one: its held-out mse is es.best
                held_mse = es.best
            elif es.last is not None and es.last[0] == done:  # a check ran at this step
                held_mse = es.last[1]
            else:
                held_mse = float(held_bc_mse(state.params.actor, state.params.action_dim, held_feat, held_action))
            metrics.update(actor_held_bc_mse=held_mse, actor_frozen_at=float(es.frozen_at),
                           actor_es_best=es.best if es.best_actor is not None else math.nan)
            img_mean = lambda k: float(sums[k]) / n_img if n_img else 0.0
            if gate is not None:
                metrics.update({**gate.info, "warnings": list(gate.info["warnings"])})
            ctx = AgentContext(gate.head if gate else None, gate.calib if gate else None,
                               gate.threshold if gate else None, img_mean("mean_len"), img_mean("zero_len_frac"),
                               metrics)
            on_checkpoint(done, state.params, ctx)
            sums, n_steps, n_img = {}, 0, 0
    return state.params
