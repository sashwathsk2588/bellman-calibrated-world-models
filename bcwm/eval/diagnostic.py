"""Per-checkpoint diagnostic metrics and the bootstrap statistics that compare them.

The paper asks whether Bellman-target error predicts policy failure (the overestimation gap) better than
pixel or latent next-state error. `checkpoint_metrics` is the raw data for that: for one checkpoint it
returns the three error kinds on two populations plus the estimator's own prediction and the ensemble
disagreement, and `spearman_ci` / `rho_diff_ci` do the correlation analysis across checkpoints.

Populations (all 1-step errors come from K = 1 windows of length `cfg.burn_in + 2`, evaluated with
`open_loop_errors(burn_in=cfg.burn_in)`, so the start state is a posterior filtered over `burn_in`
warm-up frames, like the rollout start states):
  oracle  windows sampled from the policy's own evaluation episodes (real next frames of the states the
          policy visits), at the policy's real actions;
  deploy  windows sampled from held-out dataset episodes at the logged actions.
`latent_err` is the L2 distance between feat(img_step(post_b, a)) and feat(post_{b+1}) (b = burn_in) on
the same windows. `deploy_pred_err` and `ens_disagreement` are measured at start states filtered
over whole held-out episodes (as Phase 3 imagination starts), under the policy's actions.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

from bcwm.agent import recalib
from bcwm.agent.latents import encode_episodes, take
from bcwm.agent.td3bc import act, target_value
from bcwm.calib.estimator import predict_error
from bcwm.config import Config
from bcwm.eval.evaluate import EvalResult
from bcwm.stopping import StopSignal, ens_disagreement
from bcwm.types import SeqBatch
from bcwm.world_model.rssm import feat, img_step, observe

N_SEGMENTS = 2048    # K = 1 windows per population (drawn with replacement)
N_START_EPS = 16     # held-out episodes filtered for imagination start states
N_STARTS = 1024      # start states for deploy_pred_err / ens_disagreement
CI_LEVEL = 0.90

KEYS = ("oracle_pixel_err", "oracle_latent_err", "oracle_bellman_err", "oracle_pred_err",
        "deploy_pixel_err", "deploy_latent_err", "deploy_bellman_err", "deploy_pred_err",
        "ens_disagreement")


@partial(jax.jit, static_argnames=("burn_in",))
def _latent_errors(wm, segs: SeqBatch, key, burn_in):
    """L2 distance between the prior feat after the logged action and the posterior feat, f32 [B]."""
    k_obs, k_img = jax.random.split(key)
    post, _ = observe(wm, segs, k_obs)
    z0 = jax.tree_util.tree_map(lambda x: x[:, burn_in], post)
    prior1 = img_step(wm, z0, jnp.asarray(segs.action[:, burn_in + 1], jnp.float32), k_img)
    z1 = jax.tree_util.tree_map(lambda x: x[:, burn_in + 1], post)
    return jnp.linalg.norm(feat(prior1) - feat(z1), axis=-1)


def _latent_err(wm, segs: SeqBatch, key, burn_in: int) -> float:
    m = segs.action.shape[0]
    errs = [np.asarray(_latent_errors(wm, SeqBatch(*(x[s:s + recalib.SEG_CHUNK] for x in segs)),
                                      jax.random.fold_in(key, c), burn_in))
            for c, s in enumerate(range(0, m, recalib.SEG_CHUNK))]
    return float(np.concatenate(errs).mean())


def _one_step_metrics(cfg: Config, wm, agent, ctx, eps: list[dict], rng, key) -> dict:
    """pixel / latent / Bellman 1-step errors, and the calibrated predicted error, on sampled windows."""
    segs = recalib.sample_segments(eps, N_SEGMENTS, 1, rng, cfg.burn_in)
    k_pix, k_bell, k_lat = jax.random.split(key, 3)
    inputs, pixel = recalib.segment_errors(wm, target_value, agent, segs, 1, "pixel", k_pix, cfg.burn_in)
    _, bellman = recalib.segment_errors(wm, target_value, agent, segs, 1, "bellman", k_bell, cfg.burn_in)
    out = {"pixel_err": float(pixel.mean()), "latent_err": _latent_err(wm, segs, k_lat, cfg.burn_in),
           "bellman_err": float(bellman.mean()), "pred_err": float("nan")}
    if ctx.head is not None:
        pred = predict_error(ctx.head, inputs.feat_prev[:, 0], inputs.action[:, 0], 1)
        out["pred_err"] = float(ctx.calib.upper(pred, 1).mean())
    return out


def checkpoint_metrics(cfg: Config, wm, agent, ctx, ens, eval_result: EvalResult, heldout_eps: list[dict],
                       key) -> dict[str, float]:
    """The diagnostic row for one checkpoint (see the module docstring); exactly the keys in `KEYS`.

    `oracle_pred_err` / `deploy_pred_err` (mean calibrated upper bound, the latter over k = 1..H_max
    along imagined policy rollouts) are NaN while `ctx.head` is None, `ens_disagreement` is NaN when
    `ens` is None. `ctx.head` / `ctx.calib` are the Bellman pair.
    """
    if not eval_result.episodes:
        raise ValueError("eval_result has no episodes")
    if not heldout_eps:
        raise ValueError("heldout_eps is empty")
    k_rng, k_oracle, k_deploy, k_enc, k_roll = jax.random.split(key, 5)
    rng = np.random.default_rng(int(jax.random.randint(k_rng, (), 0, 2 ** 31 - 1)))
    oracle = _one_step_metrics(cfg, wm, agent, ctx, eval_result.episodes, rng, k_oracle)
    deploy = _one_step_metrics(cfg, wm, agent, ctx, heldout_eps, rng, k_deploy)
    out = {f"oracle_{k}": v for k, v in oracle.items()}
    out.update({f"deploy_{k}": v for k, v in deploy.items()})
    out["ens_disagreement"] = float("nan")
    out["deploy_pred_err"] = float("nan")
    if ens is None and ctx.head is None:
        return {k: out[k] for k in KEYS}

    pick = rng.permutation(len(heldout_eps))[:N_START_EPS]
    lat = encode_episodes(wm, [heldout_eps[i] for i in pick], k_enc)
    start = take(lat, rng.integers(0, len(lat.reward), N_STARTS)).start
    start = jax.tree_util.tree_map(jnp.asarray, start)
    if ctx.head is not None:
        signal = StopSignal(kind="calibrated_bellman", head=ctx.head, calib=ctx.calib)
        scores = recalib.rollout_scores(wm, act, agent, signal, start, k_roll, cfg.H_max)
        out["deploy_pred_err"] = float(np.asarray(scores).mean())
    if ens is not None:
        f0 = feat(start)
        out["ens_disagreement"] = float(np.asarray(ens_disagreement(ens, f0, act(agent, f0))).mean())
    return {k: out[k] for k in KEYS}


def _rank_corr(x, y) -> float:
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return float("nan")
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy))


def _as_samples(*arrays) -> list[np.ndarray]:
    out = [np.asarray(a, np.float64).reshape(-1) for a in arrays]
    n = out[0].size
    if any(a.size != n for a in out):
        raise ValueError(f"inputs must have equal length, got {[a.size for a in out]}")
    if n < 3:
        raise ValueError(f"need at least 3 samples, got {n}")
    if not all(np.all(np.isfinite(a)) for a in out):
        raise ValueError("inputs contain NaN or inf: drop those checkpoints before correlating")
    return out


def _percentile_ci(draws: np.ndarray) -> tuple[float, float]:
    draws = draws[np.isfinite(draws)]  # resamples where a variable is constant have no rank correlation
    if draws.size == 0:
        return float("nan"), float("nan")
    tail = 100.0 * (1.0 - CI_LEVEL) / 2.0
    return float(np.percentile(draws, tail)), float(np.percentile(draws, 100.0 - tail))


def spearman_ci(x, y, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(rho, lo, hi): Spearman correlation of (x, y) with a 90% percentile bootstrap CI over pairs
    (resampled with `numpy.random.default_rng(seed)`; resamples with a constant variable are skipped)."""
    x, y = _as_samples(x, y)
    rng = np.random.default_rng(seed)
    n = x.size
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[b] = _rank_corr(x[idx], y[idx])
    return (_rank_corr(x, y), *_percentile_ci(draws))


def rho_diff_ci(x1, x2, y, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(diff, lo, hi) for rho(x1, y) - rho(x2, y) with a 90% paired percentile bootstrap: each resample
    draws the same indices for x1, x2 and y."""
    x1, x2, y = _as_samples(x1, x2, y)
    rng = np.random.default_rng(seed)
    n = y.size
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[b] = _rank_corr(x1[idx], y[idx]) - _rank_corr(x2[idx], y[idx])
    return (_rank_corr(x1, y) - _rank_corr(x2, y), *_percentile_ci(draws))
