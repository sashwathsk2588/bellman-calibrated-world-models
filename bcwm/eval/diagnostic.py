"""Per-checkpoint diagnostic metrics and the bootstrap statistics that compare them.

The paper asks whether Bellman-target error predicts policy failure (the overestimation gap) better than
pixel or latent next-state error. `checkpoint_metrics` is the raw data for that: for one checkpoint it
returns the three error kinds on two populations plus the estimator's own prediction and the ensemble
disagreement, and `spearman_ci` / `rho_diff_ci` do the correlation analysis across checkpoints.
`spearman_ci_clustered` / `rho_diff_ci_clustered` are the same statistics with a bootstrap over whole runs:
checkpoints pooled from one run are correlated, so resampling rows gives CIs that are too tight. The pilot
verdict keeps its pre-registered row bootstrap; the clustered CIs are reported alongside it.

Populations (all 1-step errors come from K = 1 windows of length `cfg.burn_in + 2`, evaluated with
`open_loop_errors_all(burn_in=cfg.burn_in)`, so the start state is a posterior filtered over `burn_in`
warm-up frames, like the rollout start states):
  oracle  windows sampled from the policy's own evaluation episodes (real next frames of the states the
          policy visits), at the policy's real actions;
  deploy  windows sampled from held-out dataset episodes at the logged actions.
`latent_err` is the L2 distance between feat(img_step(post_b, a)) and feat(post_{b+1}) (b = burn_in; the world
model's sampled `feat`, kept as the pre-registered baseline; the agent and its heads use `agent_feat`, R14) on
the same windows. The three errors share one `observe` pass and one imagined step. `deploy_pred_err`
and `ens_disagreement` are measured at start states filtered over whole held-out episodes (as Phase 3
imagination starts), under the policy's actions.

`{oracle,deploy}_td_residual` is the critic's own TD residual (Fujimoto et al. 2022's "Bellman error"):
the mean over real transitions of |min_i Q_i(f, a) - (r + gamma * d * V_targ(f'))|, with the same target
the critic trains on minus its smoothing noise. It differs from `bellman_err` in what is held fixed and
what moves: the TD residual evaluates the critic against the real next latent, so it measures how well
the critic fits the data. It uses the world model's posterior latents (the encoder) but no imagined step;
`bellman_err` holds V fixed and measures how far the imagined next latent moves the target
r + gamma * d * V(f'), so it is the model-induced target error. Logging both lets the paper test whether the critic's residual predicts the gap as well as
ours does. Oracle: the policy's own evaluation episodes (at the policy's real actions); deploy: the whole
held-out set (at the logged actions).

Coverage (`coverage_samples` / `coverage_rate` / `coverage_metrics`; post-hoc and exploratory, added after the R14
pilot, not pre-registered, and outside `KEYS`, `decide_pilot` and the rho(bellman, gap) - rho(latent, gap)
statistic). The conformal
bound `calib.upper(pred_k, k)` is fit on held-out dataset windows at the logged actions, so its 1 - alpha
guarantee holds only for data exchangeable with those. `coverage_samples` measures the realised k-step
Bellman error (exactly the calibrator's target) against that bound on any episode set: on the policy's own
evaluation episodes it is the empirical coverage under the learned policy's actions from the states it
really visits, i.e. where exchangeability can fail. It replays the policy's real action sequence open-loop
in the model; it is not the closed-loop imagined rollout (where actions come from imagined latents).
`scripts/check_coverage.py` runs it on a finished run's checkpoints (held-out control and policy episodes,
the latter also split flipped / unflipped by `bcwm.eval.flips`, episode-bootstrap CIs); see docs/cloud.md.
`coverage_metrics` is the cheap secondary version a run logs on every checkpoint row (`COVERAGE_KEYS`: the mean
and the worst over k = 1..H_max of the coverage rate, on the oracle and deploy populations (deploy resamples the
held-out episodes the calibrator was fit on, so it is an in-sample control; oracle is the test), `N_COVERAGE` windows
each). It is a separate call under its own key, so `checkpoint_metrics` and every `KEYS` value are unchanged by it,
and it is kept out of `KEYS` so the pilot's and the sweep report's correlation tables are unchanged too; the
reports show it in a coverage table of its own. Nominal is 1 - cfg.alpha.

Unflipped oracle errors (`unflipped_oracle_metrics`, `UNFLIPPED_KEYS`, not part of `KEYS`): the oracle Bellman
and latent errors re-measured on the checkpoint's unflipped evaluation episodes (`bcwm.eval.flips`), for the
post-hoc flip-separated re-test in `bcwm.pipeline.flip_report`.

Mechanism check (post-hoc; read against ruling R16, spec `2026-12-07-mechanism-check-then-mixed-pilot-design.md`
§4): at matched rollout length, does the calibrated Bellman stop signal keep imagined steps with lower realised
Bellman-target error than ensemble disagreement? The `MECH_*` constants and the functions at the end are the pure,
NumPy-only statistics; `scripts/mechanism_check.py` feeds them open-loop windows (M windows x K = H_max steps), each step scored
by every signal, plus one shared support mask. A window is cut exactly as a rollout is: `kept_lengths` counts the
leading steps with `score <= threshold` and in support, and a +inf score (the conformal upper can be inf) never
passes, even at a +inf threshold. `horizon_scores` (`k - u_i`) is the information-free control, so its mean length
moves continuously with the threshold. The target length is capped: L = min(logged `mean_len`, `MECH_CAP_FRAC` x
L_support), where L_support (`support_only_length`) is the mean kept length under the support gate alone. Without
the cap, a target at or above L_support would make every signal keep the support-allowed steps (overlap 1) and the
check would fail for a mechanical reason; `capped_target` returns the flag so capped checkpoints are reported. The
statistic is d = ensemble - ours kept-step mean realised error, the mean over usable checkpoints, with a
`MECH_CI_LEVEL` percentile bootstrap (`MECH_N_BOOT` draws) that resamples episodes within each checkpoint, one
index vector shared by both signals, thresholds held fixed (`paired_diff_ci`). NaN rule: a draw in which a signal
keeps no step is NaN and dropped; if more than `MECH_MAX_NAN_FRAC` of the draws are NaN the run is "insufficient
data", its interval is NaN and it does not pass. Usable checkpoints: one with no Bellman head or calibrator yet, or
whose threshold match falls back for ours or ensemble, is excluded (by the script), and a run with fewer than
`MECH_MIN_CKPTS` usable checkpoints does not pass. A run passes iff its CI lower end is > 0 and the ours-vs-ensemble
kept-set overlap (`jaccard`) is < `MECH_OVERLAP_MAX` (`run_passes`); overall `pass` / `mixed` / `fail` is
`overall_verdict`. Flags are returned as plain Python bools so they serialise to JSON.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

from bcwm.agent import recalib
from bcwm.agent.latents import LatentData, encode_episodes, take
from bcwm.agent.td3bc import act, q_min, target_value
from bcwm.calib.errors import ErrInputs, open_loop_errors_all
from bcwm.calib.estimator import predict_error
from bcwm.config import Config
from bcwm.eval.evaluate import EvalResult
from bcwm.stopping import StopSignal, ens_disagreement
from bcwm.types import SeqBatch
from bcwm.world_model.rssm import agent_feat

N_SEGMENTS = 2048    # K = 1 windows per population (drawn with replacement)
N_START_EPS = 16     # held-out episodes filtered for imagination start states
N_STARTS = 1024      # start states for deploy_pred_err / ens_disagreement
TD_CHUNK = 8192      # transitions per eager critic call in `td_residual` (bounds device memory)
CI_LEVEL = 0.90
N_COVERAGE = 512     # windows per population for the per-checkpoint coverage columns (`coverage_metrics`)

KEYS = ("oracle_pixel_err", "oracle_latent_err", "oracle_bellman_err", "oracle_pred_err",
        "deploy_pixel_err", "deploy_latent_err", "deploy_bellman_err", "deploy_pred_err",
        "ens_disagreement", "oracle_td_residual", "deploy_td_residual")
# Post-hoc, not in KEYS: the oracle 1-step errors on the checkpoint's unflipped evaluation episodes only.
UNFLIPPED_KEYS = ("oracle_bellman_err_unflipped", "oracle_latent_err_unflipped")
# secondary, exploratory columns (not part of KEYS, so not in any pre-registered or correlation table)
COVERAGE_KEYS = ("oracle_coverage", "oracle_coverage_min", "deploy_coverage", "deploy_coverage_min")


@partial(jax.jit, static_argnames=("burn_in",))
def _all_errors(wm, agent, segs: SeqBatch, key, burn_in):
    return open_loop_errors_all(wm, lambda f: target_value(agent, f), segs, 1, key, burn_in)


def _one_step_metrics(cfg: Config, wm, agent, ctx, eps: list[dict], rng, key) -> dict:
    """pixel / latent / Bellman 1-step errors, and the calibrated predicted error, on sampled windows.
    All three errors come from one `observe` pass (shared posteriors and imagined step) per chunk of
    `recalib.SEG_CHUNK` windows; chunk c uses `fold_in(key, c)`."""
    segs = recalib.sample_segments(eps, N_SEGMENTS, 1, rng, cfg.burn_in)
    m = segs.action.shape[0]
    parts = [jax.device_get(_all_errors(wm, agent, SeqBatch(*(x[s:s + recalib.SEG_CHUNK] for x in segs)),
                                        jax.random.fold_in(key, c), cfg.burn_in))
             for c, s in enumerate(range(0, m, recalib.SEG_CHUNK))]
    inputs, errs = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs), *parts)
    inputs = ErrInputs(*inputs)
    out = {"pixel_err": float(errs["pixel"].mean()), "latent_err": float(errs["latent"].mean()),
           "bellman_err": float(errs["bellman"].mean()), "pred_err": float("nan")}
    if ctx.head is not None:
        pred = predict_error(ctx.head, inputs.feat_prev[:, 0], inputs.action[:, 0], 1)
        out["pred_err"] = float(ctx.calib.upper(pred, 1).mean())
    return out


def coverage_samples(cfg: Config, wm, agent, ctx, eps: list[dict], rng, key,
                     n: int = N_SEGMENTS) -> tuple[np.ndarray, np.ndarray]:
    """(err, upper), each f64 [n, H_max]: on `n` windows of `eps` (length burn_in + H_max + 1, drawn with
    replacement), the realised k-step Bellman error and the calibrated bound `ctx.calib.upper(pred_k, k)`
    for k = 1..H_max. `err` is `recalib.segment_errors` of kind bellman, the quantity the conformal
    calibrator was fit on, so `coverage_rate(err, upper)` tests the bound the rollout gate relies on.
    Raises ValueError when `ctx` has no Bellman head / calibrator."""
    if ctx.head is None or ctx.calib is None:
        raise ValueError("coverage needs the Bellman error head and its calibrator (ctx.head / ctx.calib)")
    segs = recalib.sample_segments(eps, n, cfg.H_max, rng, cfg.burn_in)
    inputs, err = recalib.segment_errors(wm, target_value, agent, segs, cfg.H_max, "bellman", key, cfg.burn_in)
    upper = np.stack([np.asarray(ctx.calib.upper(predict_error(ctx.head, inputs.feat_prev[:, k - 1],
                                                               inputs.action[:, k - 1], k), k))
                      for k in range(1, cfg.H_max + 1)], axis=1)
    return np.asarray(err, np.float64), upper.astype(np.float64)


def coverage_rate(err, upper) -> np.ndarray:
    """Per-horizon empirical coverage, f64 [K]: the fraction of rows with err <= upper, column by column."""
    err, upper = np.asarray(err), np.asarray(upper)
    if err.shape != upper.shape or err.ndim != 2 or err.shape[0] == 0:
        raise ValueError(f"err and upper must be equal, non-empty [M, K] arrays; got {err.shape} and {upper.shape}")
    return (err <= upper).mean(axis=0)


def coverage_metrics(cfg: Config, wm, agent, ctx, eval_result: EvalResult, heldout_eps: list[dict], key,
                     n: int = N_COVERAGE) -> dict[str, float]:
    """The secondary coverage columns for one checkpoint, exactly `COVERAGE_KEYS`: `{pop}_coverage` is the mean over
    k = 1..H_max of `coverage_rate` on `n` windows of the population (oracle: `eval_result.episodes`, deploy:
    `heldout_eps`), `{pop}_coverage_min` its worst horizon. All NaN while `ctx` has no Bellman head / calibrator;
    a population with no episode long enough for one window (burn_in + H_max + 1 entries) is NaN. Population i
    uses `fold_in(key, i)` only."""
    out = dict.fromkeys(COVERAGE_KEYS, float("nan"))
    if ctx.head is None or ctx.calib is None:
        return out
    length = cfg.burn_in + cfg.H_max + 1
    for i, (pop, eps) in enumerate((("oracle", eval_result.episodes), ("deploy", heldout_eps))):
        if not any(len(e["action"]) >= length for e in eps):
            continue
        k_rng, k_err = jax.random.split(jax.random.fold_in(key, i))
        rng = np.random.default_rng(int(jax.random.randint(k_rng, (), 0, 2 ** 31 - 1)))
        rate = coverage_rate(*coverage_samples(cfg, wm, agent, ctx, eps, rng, k_err, n))
        out[f"{pop}_coverage"], out[f"{pop}_coverage_min"] = float(rate.mean()), float(rate.min())
    return out


def td_residual(agent, lat: LatentData, gamma: float) -> float:
    """Mean over the transitions of `lat` of |min_i Q_i(f, a) - (r + gamma * discount * V_targ(f'))|, the
    critic's TD residual on real transitions (no smoothing noise, no imagined step). `lat` is processed in
    chunks of `TD_CHUNK`; the mean is over all transitions."""
    n = len(lat.reward)
    if n == 0:
        raise ValueError("td_residual needs at least one transition")
    total = 0.0
    for s in range(0, n, TD_CHUNK):
        sl = slice(s, s + TD_CHUNK)
        f, a = jnp.asarray(lat.feat[sl]), jnp.asarray(lat.action[sl])
        y = jnp.asarray(lat.reward[sl]) + gamma * jnp.asarray(lat.discount[sl]) * target_value(
            agent, jnp.asarray(lat.next_feat[sl]))
        total += float(jnp.abs(q_min(agent, f, a) - y).sum())
    return total / n


def checkpoint_metrics(cfg: Config, wm, agent, ctx, ens, eval_result: EvalResult, heldout_eps: list[dict],
                       key, held_lat: LatentData | None = None) -> dict[str, float]:
    """The diagnostic row for one checkpoint (see the module docstring); exactly the keys in `KEYS`.

    `oracle_pred_err` / `deploy_pred_err` (mean calibrated upper bound, the latter over k = 1..H_max
    along imagined policy rollouts) are NaN while `ctx.head` is None, `ens_disagreement` is NaN when
    `ens` is None. `ctx.head` / `ctx.calib` are the Bellman pair. `deploy_td_residual` uses `held_lat`
    (the encoded held-out set) when given and otherwise encodes `heldout_eps` under its own key split;
    `oracle_td_residual` encodes `eval_result.episodes`. Those two key splits are appended (`fold_in`) so
    every other metric is unchanged by them.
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
    k_enc_oracle, k_enc_held = jax.random.fold_in(key, 5), jax.random.fold_in(key, 6)
    if held_lat is None:
        held_lat = encode_episodes(wm, heldout_eps, k_enc_held)
    out["oracle_td_residual"] = td_residual(agent, encode_episodes(wm, eval_result.episodes, k_enc_oracle),
                                            cfg.gamma)
    out["deploy_td_residual"] = td_residual(agent, held_lat, cfg.gamma)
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
        f0 = agent_feat(start)
        out["ens_disagreement"] = float(np.asarray(ens_disagreement(ens, f0, act(agent, f0))).mean())
    return {k: out[k] for k in KEYS}


def unflipped_oracle_metrics(cfg: Config, wm, agent, ctx, episodes: list[dict], flipped, key) -> dict[str, float]:
    """`UNFLIPPED_KEYS`: `oracle_bellman_err` / `oracle_latent_err` measured as in `checkpoint_metrics` (same
    `feat`-space latent error, same window sampler) but on the episodes with `flipped[i]` False only; NaN when
    every episode flipped. Post-hoc (`bcwm.pipeline.flip_report`): `oracle_*` in `KEYS` mix flipped-state
    windows into the x-side, so swapping `gap` for `gap_unflipped` alone would not separate flips.

    `key` must be the key passed to `checkpoint_metrics` for the same checkpoint: the window rng and the error
    key are derived from it exactly as there (`split(key, 5)[0]` / `[1]`), so with no flipped episode the result
    is bit-identical to the `oracle_*` columns, and with flips the only difference is the dropped episodes, not
    fresh resampling noise. The call is pure, so the `KEYS` metrics are unchanged by it. Whole episodes are
    dropped, including a flipped episode's upright prefix, which holds the entry-into-flip states: a selection
    on the outcome that may understate the Bellman side (see the report)."""
    flipped = np.asarray(flipped, bool).reshape(-1)
    if flipped.size != len(episodes):
        raise ValueError(f"need one flip label per episode, got {flipped.size} for {len(episodes)} episodes")
    keep = [e for e, f in zip(episodes, flipped) if not f]
    if not keep:
        return {k: float("nan") for k in UNFLIPPED_KEYS}
    k_rng, k_oracle = jax.random.split(key, 5)[:2]      # as in checkpoint_metrics
    rng = np.random.default_rng(int(jax.random.randint(k_rng, (), 0, 2 ** 31 - 1)))
    m = _one_step_metrics(cfg, wm, agent, ctx, keep, rng, k_oracle)
    return {"oracle_bellman_err_unflipped": m["bellman_err"], "oracle_latent_err_unflipped": m["latent_err"]}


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


def _cluster_rows(groups, n: int) -> list[np.ndarray]:
    """Row indices of each unique label in `groups` (any hashable labels, length `n`), in first-seen order."""
    labels = list(np.asarray(groups, dtype=object).reshape(-1))
    if len(labels) != n:
        raise ValueError(f"groups must have the same length as the data, got {len(labels)} labels for {n} rows")
    rows: dict = {}
    for i, g in enumerate(labels):
        rows.setdefault(g, []).append(i)
    if len(rows) < 2:
        raise ValueError(f"need at least 2 groups to resample runs, got {len(rows)}")
    return [np.asarray(v) for v in rows.values()]


def _cluster_draws(rng: np.random.Generator, clusters: list[np.ndarray]) -> np.ndarray:
    """Row indices of one cluster resample: len(clusters) clusters drawn with replacement, rows concatenated
    (a cluster drawn twice contributes its rows twice)."""
    picks = rng.integers(0, len(clusters), len(clusters))
    return np.concatenate([clusters[k] for k in picks])


def spearman_ci_clustered(x, y, groups, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(rho, lo, hi): like `spearman_ci`, but the bootstrap resamples whole runs. `groups` labels each row's
    run (any hashable labels, one per row); each draw picks as many runs as there are unique labels, with
    replacement, and keeps every picked run's rows together. Checkpoints from one run are correlated, so a
    row bootstrap's CI is too tight. The point estimate is the plain rank correlation on all rows."""
    x, y = _as_samples(x, y)
    clusters = _cluster_rows(groups, x.size)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = _cluster_draws(rng, clusters)
        draws[b] = _rank_corr(x[idx], y[idx])
    return (_rank_corr(x, y), *_percentile_ci(draws))


def rho_diff_ci_clustered(x1, x2, y, groups, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(diff, lo, hi) for rho(x1, y) - rho(x2, y): `rho_diff_ci` with the run-level resampling of
    `spearman_ci_clustered`; each draw's run selection is shared by x1, x2 and y."""
    x1, x2, y = _as_samples(x1, x2, y)
    clusters = _cluster_rows(groups, y.size)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = _cluster_draws(rng, clusters)
        draws[b] = _rank_corr(x1[idx], y[idx]) - _rank_corr(x2[idx], y[idx])
    return (_rank_corr(x1, y) - _rank_corr(x2, y), *_percentile_ci(draws))


# --------------------------------------------------------------------------- mechanism check (ruling R16)
MECH_OVERLAP_MAX = 0.9     # a run's ours-vs-ensemble kept-set Jaccard must be below this (else the rules coincide)
MECH_CI_LEVEL = 0.95
MECH_N_BOOT = 2000
MECH_MAX_NAN_FRAC = 0.05   # more NaN bootstrap draws than this -> "insufficient data"
MECH_CAP_FRAC = 0.8        # L = min(logged mean_len, MECH_CAP_FRAC x support-only length)
MECH_MIN_CKPTS = 2         # usable checkpoints a run needs to pass


def kept_lengths(scores, support, threshold: float) -> np.ndarray:
    """int [M]: per window, the number of leading steps with `score <= threshold` and in support; the cut at the
    first failing step is the rollout's. A non-finite score never passes (+inf fails even at a +inf threshold)."""
    scores = np.asarray(scores, np.float64)
    ok = np.isfinite(scores) & (scores <= threshold) & np.asarray(support, bool)
    return np.cumprod(ok, axis=1).sum(axis=1).astype(int)


def kept_mask(lengths, K: int) -> np.ndarray:
    """bool [M, K]: step k (1-based) is kept iff k <= the window's kept length."""
    return np.arange(1, K + 1)[None, :] <= np.asarray(lengths)[:, None]


def horizon_scores(M: int, K: int, seed: int) -> np.ndarray:
    """[M, K]: the `horizon` control's scores, `k - u_i` with `u_i ~ U[0, 1)` fixed per window, so a threshold cuts
    at a fractional horizon and the mean kept length moves continuously with it."""
    u = np.random.default_rng(seed).random((M, 1))
    return np.arange(1, K + 1)[None, :] - u


def support_only_length(support) -> float:
    """L_support: the mean kept length with the support gate alone (no signal cuts)."""
    support = np.asarray(support, bool)
    return float(kept_lengths(np.zeros(support.shape), support, 0.0).mean())


def capped_target(logged_len: float, support_len: float, cap_frac: float = MECH_CAP_FRAC) -> tuple[float, bool]:
    """(L, capped): L = min(logged_len, cap_frac * support_len); `capped` is True when the cap bound."""
    cap = cap_frac * support_len
    return float(min(logged_len, cap)), bool(logged_len > cap)


def episode_kept_sums(err, mask, episode_of_window, n_episodes: int) -> tuple[np.ndarray, np.ndarray]:
    """([E], [E]): per episode, the sum of realised error over kept steps and the number of kept steps."""
    mask = np.asarray(mask, bool)
    per_window = np.where(mask, np.asarray(err, np.float64), 0.0).sum(axis=1)
    ep = np.asarray(episode_of_window, int)
    sums = np.bincount(ep, weights=per_window, minlength=n_episodes).astype(np.float64)
    counts = np.bincount(ep, weights=mask.sum(axis=1), minlength=n_episodes).astype(np.float64)
    return sums, counts


def _kept_mean_diff(sa, ca, sb, cb) -> float:
    """sum(sa)/sum(ca) - sum(sb)/sum(cb); NaN when either signal keeps no step."""
    na, nb = float(np.sum(ca)), float(np.sum(cb))
    if na == 0 or nb == 0:
        return float("nan")
    return float(np.sum(sa)) / na - float(np.sum(sb)) / nb


def paired_diff_ci(ckpts, n_boot: int, seed: int, level: float = MECH_CI_LEVEL) -> tuple[float, float, float, bool]:
    """(d, lo, hi, insufficient). Each element of `ckpts` is (sums_a, counts_a, sums_b, counts_b) for one checkpoint
    (a = ensemble, b = ours, from `episode_kept_sums`). d is the mean over checkpoints of the kept-step mean error
    difference a - b. Each draw resamples episodes within each checkpoint with one index vector shared by a and b
    (thresholds stay fixed); a draw where a signal keeps no step is NaN and dropped. `insufficient` when more than
    `MECH_MAX_NAN_FRAC` of the draws are NaN, and then lo and hi are NaN."""
    ckpts = [tuple(np.asarray(x, np.float64) for x in c) for c in ckpts]
    d = float(np.mean([_kept_mean_diff(*c) for c in ckpts]))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        per = []
        for sa, ca, sb, cb in ckpts:
            idx = rng.integers(0, sa.size, sa.size)
            per.append(_kept_mean_diff(sa[idx], ca[idx], sb[idx], cb[idx]))
        draws[i] = np.mean(per)          # NaN if any checkpoint's draw is NaN
    nan_frac = float(np.mean(np.isnan(draws)))
    if nan_frac > MECH_MAX_NAN_FRAC:
        return d, float("nan"), float("nan"), True
    tail = 100.0 * (1.0 - level) / 2.0
    lo, hi = np.nanpercentile(draws, [tail, 100.0 - tail])
    return d, float(lo), float(hi), False


def jaccard(a, b) -> float:
    """|a and b| / |a or b| of two boolean masks; NaN if the union is empty."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    union = int(np.sum(a | b))
    return float("nan") if union == 0 else float(np.sum(a & b)) / union


def run_passes(lo: float, overlap: float, n_usable: int, insufficient: bool) -> bool:
    """One run's verdict: enough usable checkpoints, CI lower end > 0, overlap < `MECH_OVERLAP_MAX`."""
    return bool(not insufficient and n_usable >= MECH_MIN_CKPTS and lo > 0 and overlap < MECH_OVERLAP_MAX)


def overall_verdict(passes: list[bool], overlaps: list[float]) -> str:
    """"fail" if any run's overlap >= `MECH_OVERLAP_MAX` or no run passes; "pass" if every run passes; else "mixed"."""
    if any(o >= MECH_OVERLAP_MAX for o in overlaps) or not any(passes):
        return "fail"
    return "pass" if all(passes) else "mixed"
