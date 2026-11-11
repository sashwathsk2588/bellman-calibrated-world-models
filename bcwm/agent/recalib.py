"""Building blocks for Phase 3 recalibration and per-arm threshold matching (eager, between jitted steps).

`bcwm.agent.td3bc` orchestrates a refit from these pieces; nothing here knows about arms. The agent's
policy and value enter as module-level functions `policy_fn(params, f) -> a[B, A]` and
`value_fn(params, f) -> f32[B]` plus their `params`, so the jitted helpers are compiled once per
function rather than once per refit.

Sizes are module constants (not `Config` fields) so CPU tests can scale them down; segments are drawn
with replacement, so any dataset size works.
"""
from functools import partial
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from bcwm.agent.latents import LatentData
from bcwm.agent.rollout import imagine_truncated
from bcwm.calib.errors import ErrInputs, open_loop_errors
from bcwm.calib.estimator import ConformalCalibrator, HeadParams, fit_error_head, predict_error
from bcwm.config import Config
from bcwm.data.vd4rl import sample_sequences
from bcwm.stopping import match_threshold
from bcwm.types import RSSMState, SeqBatch
from bcwm.world_model.rssm import WMParams, agent_feat, img_step

N_SEGMENTS_TRAIN = 4096    # error-head fit segments (windows of burn_in + H_max + 1), from train episodes
N_SEGMENTS_HELDOUT = 2048  # conformal calibration segments, from held-out episodes
MATCH_BATCH = 1024         # dataset start states on which arm thresholds are matched
SEG_CHUNK = 512            # segments per jitted open_loop_errors call (bounds device memory)
HI_MARGIN = 1.01           # match_threshold searches [0, HI_MARGIN * max finite score]

AgentFn = Callable[[Any, jax.Array], jax.Array]


def sample_segments(eps: list[dict], n: int, K: int, rng: np.random.Generator, burn_in: int) -> SeqBatch:
    """`n` windows of length burn_in + K + 1 inside single episodes, drawn with replacement."""
    return sample_sequences(eps, n, burn_in + K + 1, rng)


@partial(jax.jit, static_argnames=("value_fn", "K", "kind", "burn_in"))
def _errors(wm, value_fn, vparams, segs, key, K, kind, burn_in):
    return open_loop_errors(wm, lambda f: value_fn(vparams, f), segs, K, kind, key, burn_in)


def segment_errors(wm: WMParams, value_fn: AgentFn, vparams, segs: SeqBatch, K: int, kind: str, key,
                   burn_in: int):
    """`open_loop_errors` (with `burn_in` warm-up frames) in chunks of SEG_CHUNK segments:
    (ErrInputs [M, K, ...], err [M, K]) as NumPy."""
    m = segs.action.shape[0]
    parts = []
    for c, s in enumerate(range(0, m, SEG_CHUNK)):
        chunk = SeqBatch(*(x[s:s + SEG_CHUNK] for x in segs))
        parts.append(jax.device_get(_errors(wm, value_fn, vparams, chunk, jax.random.fold_in(key, c), K, kind, burn_in)))
    (inputs, err) = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs), *parts)
    return ErrInputs(*inputs), err


def fit_estimator(cfg: Config, wm: WMParams, value_fn: AgentFn, vparams, train_segs: SeqBatch,
                  heldout_segs: SeqBatch, kind: str, key) -> tuple[HeadParams, ConformalCalibrator]:
    """Fit the error head on `train_segs` and its split-conformal calibrator on `heldout_segs`, with
    `kind` errors ('bellman' or 'pixel') measured under the current `value_fn`."""
    k_tr, k_ho, k_fit = jax.random.split(key, 3)
    inputs, err = segment_errors(wm, value_fn, vparams, train_segs, cfg.H_max, kind, k_tr, cfg.burn_in)
    head = fit_error_head(inputs, err, cfg, k_fit)
    h_inputs, h_err = segment_errors(wm, value_fn, vparams, heldout_segs, cfg.H_max, kind, k_ho, cfg.burn_in)
    pred = predict_error(head, h_inputs.feat_prev, h_inputs.action, jnp.arange(1, cfg.H_max + 1))
    return head, ConformalCalibrator.fit(np.asarray(pred), h_err, cfg.alpha)


@partial(jax.jit, static_argnames=("value_fn", "gamma"))
def _one_step_targets(value_fn, vparams, reward, discount, next_feat, gamma):
    return reward + gamma * discount * value_fn(vparams, next_feat)


def value_scale(cfg: Config, value_fn: AgentFn, vparams, held: LatentData) -> float:
    """std of the real 1-step targets r + gamma * discount * V(f') over every held-out transition: the
    scale of the value function, against which Bellman errors are judged."""
    y = _one_step_targets(value_fn, vparams, held.reward, held.discount, held.next_feat, cfg.gamma)
    return float(jnp.std(y))


def err_threshold(cfg: Config, value_fn: AgentFn, vparams, held: LatentData) -> float:
    """err_threshold_rel * `value_scale`."""
    return cfg.err_threshold_rel * value_scale(cfg, value_fn, vparams, held)


@partial(jax.jit, static_argnames=("policy_fn", "H_max"))
def rollout_scores(wm: WMParams, policy_fn: AgentFn, params, signal, start: RSSMState, key, H_max: int):
    """`signal.score(f_{k-1}, a_{k-1}, k)` for k = 1..H_max along the imagined trajectory, f32 [B, H_max].

    Mirrors `imagine_truncated` step for step (same per-step key split), and that trajectory does not
    depend on the threshold, so with the same `key` a rollout passes step k exactly when every score up
    to k is <= threshold (ignoring support).
    """
    f0 = agent_feat(start)

    def step(carry, xs):
        state, f, a = carry
        k, step_key = xs
        s = signal.score(f, a, k)
        state = img_step(wm, state, a, step_key)
        f = agent_feat(state)
        return (state, f, policy_fn(params, f)), s

    xs = (jnp.arange(1, H_max + 1, dtype=jnp.int32), jax.random.split(key, H_max))
    _, s = jax.lax.scan(step, (start, f0, policy_fn(params, f0)), xs)
    return s.T


@partial(jax.jit, static_argnames=("policy_fn", "value_fn", "cfg"))
def rollout_lengths(wm: WMParams, policy_fn: AgentFn, value_fn: AgentFn, params, signal, threshold,
                    support, start: RSSMState, key, cfg: Config):
    """Imagined rollout lengths L [B] under `signal` at `threshold` (support=None skips the support check)."""
    out = imagine_truncated(wm, partial(policy_fn, params), partial(value_fn, params), signal, threshold,
                            support, start, cfg.H_max, cfg.gamma, key)
    return out.length


def horizon_thresholds(t: float, u: np.ndarray) -> np.ndarray:
    """Per-rollout integer horizons whose mean is `t`: floor(t) + (u < frac(t)), f32 [B], for uniforms `u`
    in [0, 1). Paired with the `horizon` signal (score = k, pass iff k <= threshold) a rollout is cut after
    that many steps, so mean length tracks `t` continuously and bisection converges."""
    base = np.floor(t)
    return (base + (np.asarray(u) < t - base)).astype(np.float32)


def matched_threshold(len_fn: Callable[[float], Any], target_mean_len: float,
                      scores) -> tuple[float, Optional[str]]:
    """Threshold whose mean rollout length matches `target_mean_len`, searched on
    [0, HI_MARGIN * max finite score]. Never raises: if `match_threshold` fails (target out of reach or
    no convergence) it falls back to whichever endpoint's mean length is closest (ties go to lo) and
    returns a warning string; otherwise the warning is None."""
    s = np.asarray(scores, np.float64)
    finite = s[np.isfinite(s)]
    lo = 0.0
    hi = max(HI_MARGIN * float(finite.max()) if finite.size else 1.0, np.finfo(np.float32).tiny)
    try:
        return match_threshold(len_fn, target_mean_len, lo, hi), None
    except ValueError as e:
        m_lo = float(np.mean(len_fn(lo)))
        m_hi = float(np.mean(len_fn(hi)))
        thr = lo if abs(m_lo - target_mean_len) <= abs(m_hi - target_mean_len) else hi
        return thr, (f"threshold matching fell back to endpoint {thr:.6g} (mean length "
                     f"{m_lo if thr == lo else m_hi:.3f} vs target {target_mean_len:.3f}): {e}")
