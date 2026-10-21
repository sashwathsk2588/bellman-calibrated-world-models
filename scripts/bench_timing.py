"""Timing benchmark for one (task, dataset) setting: projects the GPU-hours of Phases 0-3 (Task 14, Step 4).

    python scripts/bench_timing.py --task cheetah_run --dataset medium --data-root /data/vd4rl \
        [--frac 0.01] [--ledger runs/ledger.csv] [--usd-per-hour 0.55] [--tiny]

Runs `frac` of every phase's configured steps under `Config.default()` (step counts overridden with
`dataclasses.replace`), using the real pipeline functions, and extrapolates to the full step counts. Two arms
are costed because the pilot runs both on the same seed: `ours` (Phases 0-3) and `ensemble` (the same Phases
0-2, plus the dynamics ensemble in Phase 2 and the ensemble stop signal with threshold matching in Phase 3).
Each is costed standalone (cold cache). Prints one table per arm (measured seconds, projected hours), each
arm's total, and a last line judged on the larger total against `cfg.max_gpu_hours_per_run`:
PASS (exit 0), FAIL (exit 1), or INVALID (exit 2) when any slope was clamped because timing noise exceeded
the per-step cost (rerun with a larger --frac).

How JIT compile time is excluded. Several training functions jit with `cfg` as a static argument, so every
distinct step count recompiles. Each step-driven phase is therefore run three times: a throwaway run, then a
short run (WARM_STEPS) and the timed run (`frac` of the steps). The per-step cost is the slope between the
two timed runs, so compile and setup (identical in both) cancel; the intercept is reported as "fixed".
Phases whose cost does not depend on step counts (the Phase-0 teacher support, the Phase-2 encode + kNN fit,
one checkpoint evaluation) are run twice and the second run is timed.

Phase 3 is a sum of four measured unit costs (see `agent_hours`): a real-only step, an imagined step, one
gate refit (for `ensemble`: including the threshold matching), and one checkpoint (`eval_episodes` evaluation
episodes + diagnostic). The unit costs are multiplied by the event counts the full config implies, so the
periodic costs (refits, checkpoint evaluation) are projected, not scaled by `frac`.

Not included: per-run JIT compile (about a minute per run), data loading, and the Phase-3 `evaluate` cost
beyond one timed episode per checkpoint (multiplied by `cfg.eval_episodes`).
"""
import argparse
import logging
import math
import sys
import time
from collections import namedtuple
from dataclasses import replace
from pathlib import Path

import jax

from bcwm.agent.latents import encode_episodes
from bcwm.agent.td3bc import ARMS, train_agent
from bcwm.config import Config
from bcwm.data.vd4rl import _AUTO, load_episodes, resolve_dir, split_episodes
from bcwm.envs.dmc import make_env
from bcwm.eval.diagnostic import checkpoint_metrics
from bcwm.eval.evaluate import evaluate
from bcwm.pipeline.costlog import CostLedger
from bcwm.stopping import train_dyn_ensemble
from bcwm.support.knn import KnnSupport, support_key
from bcwm.teacher.iql import train_teacher
from bcwm.world_model.ranking import fit_teacher_support, make_rank_fn
from bcwm.world_model.train import train_world_model

log = logging.getLogger("bench_timing")

WARM_STEPS = 2        # length of the short run that the timed run is differenced against
SEED = 0
NEVER = 10 ** 9       # "never" for refit_every / ckpt_every

PhaseRow = namedtuple("PhaseRow", "name measured_s projected_h")
AgentEvents = namedtuple("AgentEvents", "n_real n_img n_refits n_ckpts")
Slope = namedtuple("Slope", "per_step fixed clamped")
# arms: {arm name: [PhaseRow, ...]}; invalid: labels of the slopes that were clamped (timing noise)
BenchResult = namedtuple("BenchResult", "arms wall_s notes invalid", defaults=((), ()))


# --------------------------------------------------------------------------- pure: extrapolation
def scaled_steps(full: int, frac: float, n_warm: int = WARM_STEPS) -> int:
    """Steps of the timed slice: ceil(frac * full), never fewer than `n_warm + 4` (so the slope is measurable)."""
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"frac must be in (0, 1], got {frac}")
    return max(math.ceil(full * frac), n_warm + 4)


def slope_and_fixed(t_warm: float, n_warm: int, t_run: float, n_run: int) -> Slope:
    """Slope(seconds per step, fixed seconds, clamped) from two runs of `n_warm` < `n_run` steps; compile
    and setup cost is common to both and ends up in `fixed`. A non-positive slope is pure noise: it is
    clamped to 0 and `clamped` is True, which makes the whole benchmark INVALID (see `judge`)."""
    if n_run <= n_warm:
        raise ValueError(f"the timed run needs more steps than the warm-up run, got {n_run} <= {n_warm}")
    raw = (t_run - t_warm) / (n_run - n_warm)
    if raw <= 0:
        log.warning("non-positive slope (%.3g s/step): timing noise exceeds the step cost; clamped to 0", raw)
    per_step = max(raw, 0.0)
    return Slope(per_step, max(t_warm - per_step * n_warm, 0.0), raw <= 0)


def project_hours(per_step_s: float, steps: int, fixed_s: float = 0.0) -> float:
    """Hours for `steps` steps at `per_step_s` plus a one-off `fixed_s` (not scaled)."""
    return (per_step_s * steps + fixed_s) / 3600.0


def agent_events(cfg: Config) -> AgentEvents:
    """How many real-only steps, imagined steps, gate refits and checkpoints `train_agent(cfg)` performs
    (a refit at every `refit_every`-th step from `warmup_steps` on; a checkpoint every `ckpt_every` steps
    and after the last one)."""
    a, w = cfg.agent_steps, cfg.warmup_steps
    n_real = min(w, a)
    n_img = a - n_real
    n_refits = math.ceil(n_img / cfg.refit_every) if n_img else 0
    n_ckpts = a // cfg.ckpt_every + (1 if a % cfg.ckpt_every else 0)
    return AgentEvents(n_real, n_img, n_refits, n_ckpts)


def agent_hours(cfg: Config, t_real: float, t_img: float, t_refit: float, t_ckpt: float) -> float:
    """Phase-3 hours: each event class at its own measured cost (seconds)."""
    ev = agent_events(cfg)
    return (ev.n_real * t_real + ev.n_img * t_img + ev.n_refits * t_refit + ev.n_ckpts * t_ckpt) / 3600.0


def total_hours(rows) -> float:
    return float(sum(r.projected_h for r in rows))


def verdict(total_h: float, cap_h: float) -> tuple[bool, str]:
    ok = total_h <= cap_h
    rel = "<=" if ok else ">"
    return ok, f"{'PASS' if ok else 'FAIL'}: projected {total_h:.2f} GPU-hours {rel} {cap_h:.2f} (max_gpu_hours_per_run)"


def judge(totals: dict[str, float], cap_h: float, invalid=()) -> tuple[int, str]:
    """(exit code, last report line). INVALID (2) if any slope was clamped; otherwise PASS (0) / FAIL (1) on
    the arm with the largest projected total."""
    if invalid:
        return 2, ("INVALID: timing noise exceeded the per-step cost in " + ", ".join(invalid)
                   + "; the projection cannot be trusted. Rerun with a larger --frac (e.g. 0.03).")
    worst = max(totals, key=totals.get)
    ok, line = verdict(totals[worst], cap_h)
    return (0 if ok else 1), f"{line} [worst arm: {worst}]"


def format_report(arms: dict[str, list], cap_h: float, notes=(), invalid=()) -> str:
    """One table per arm with its total, then notes; the judged PASS / FAIL / INVALID line is the last line."""
    totals = {name: total_hours(rows) for name, rows in arms.items()}
    width = max(len(r.name) for rows in arms.values() for r in rows)
    width = max(width, len("total (Phases 0-3)"))
    head = f"{'phase':<{width}}  {'measured s':>12}  {'projected h':>12}"
    lines = []
    for name, rows in arms.items():
        lines += [f"arm: {name}", head, "-" * len(head)]
        lines += [f"{r.name:<{width}}  {r.measured_s:>12.1f}  {r.projected_h:>12.2f}" for r in rows]
        lines += ["-" * len(head),
                  f"{'total (Phases 0-3)':<{width}}  {sum(r.measured_s for r in rows):>12.1f}  {totals[name]:>12.2f}", ""]
    lines += [*notes, ""] if notes else []
    lines.append(judge(totals, cap_h, invalid)[1])
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- measurement
def _timed(fn):
    t0 = time.perf_counter()
    out = fn()
    jax.block_until_ready(out)
    return out, time.perf_counter() - t0


def _timed_warm(fn):
    """Run `fn` once to warm up (compile), then time a second run: (result, seconds)."""
    fn()
    return _timed(fn)


def _step_slope(run, n_run: int, label: str, invalid: list):
    """(result of the n_run run, Slope) for `run(n_steps)`; see the module docstring. A clamped slope adds
    `label` to `invalid`."""
    log.info("%s: %d steps (+ throwaway and %d-step runs)", label, n_run, WARM_STEPS)
    run(1)
    _, t_warm = _timed(lambda: run(WARM_STEPS))
    out, t_run = _timed(lambda: run(n_run))
    slope = slope_and_fixed(t_warm, WARM_STEPS, t_run, n_run)
    if slope.clamped:
        invalid.append(label)
    log.info("%s: %.2f ms/step, fixed %.1f s", label, slope.per_step * 1e3, slope.fixed)
    return out, slope


AgentCosts = namedtuple("AgentCosts", "t_real t_img t_refit got")


def _measure_agent(cfg, n, arm_name, wm, train_eps, held_eps, support, ens, lat, invalid) -> AgentCosts:
    """Unit costs of Phase 3 for `arm_name`: real-only step, imagined step, one gate refit (for the matched
    arms this includes the threshold matching), and the last captured (agent, ctx)."""
    arm = ARMS[arm_name]
    key = jax.random.PRNGKey(SEED)

    def run(n_steps, warmup, refit_every=NEVER):
        c = replace(cfg, agent_steps=n_steps, warmup_steps=warmup, refit_every=refit_every, ckpt_every=NEVER)
        got = {}
        train_agent(c, arm, wm, train_eps, held_eps, support, ens, key,
                    lambda step, agent, ctx: got.update(agent=agent, ctx=ctx), latents=lat)
        return got

    log.info("phase3 %s: unit costs from runs of %d steps", arm_name, n)
    run(3, 1)  # throwaway: touches the real-only and imagined paths and the refit
    _, tw = _timed(lambda: run(WARM_STEPS, WARM_STEPS))
    _, tr = _timed(lambda: run(n, n))
    real = slope_and_fixed(tw, WARM_STEPS, tr, n)
    _, tw = _timed(lambda: run(WARM_STEPS, 0))
    got, t_one = _timed(lambda: run(n, 0))  # one refit, at step 0
    img = slope_and_fixed(tw, WARM_STEPS, t_one, n)
    every = max(1, n // 2)
    _, t_many = _timed(lambda: run(n, 0, every))
    extra_refits = agent_events(replace(cfg, agent_steps=n, warmup_steps=0, refit_every=every)).n_refits - 1
    raw_refit = (t_many - t_one) / extra_refits if extra_refits > 0 else 0.0
    for slope, what in ((real, "real step"), (img, "imagined step")):
        if slope.clamped:
            invalid.append(f"phase3 {arm_name} {what}")
    if extra_refits > 0 and raw_refit <= 0:
        invalid.append(f"phase3 {arm_name} refit")
    t_refit = max(raw_refit, 0.0)
    log.info("phase3 %s: real %.2f ms/step, imagined %.2f ms/step, refit %.1f s", arm_name,
             real.per_step * 1e3, img.per_step * 1e3, t_refit)
    return AgentCosts(real.per_step, img.per_step, t_refit, got)


def run_benchmark(cfg: Config, task: str, dataset: str, data_root, frac: float, env_factory=make_env,
                  expected_len=_AUTO) -> BenchResult:
    """Measure and project every phase of arms `ours` and `ensemble`; see the module docstring."""
    t_start = time.perf_counter()
    eps = load_episodes(resolve_dir(Path(data_root), task, dataset), cfg.action_repeat, expected_len=expected_len)
    train_eps, held_eps = split_episodes(eps, cfg.heldout_frac, SEED)
    key = jax.random.PRNGKey(SEED)
    k_teacher, k_wm, k_lat, k_ens, k_diag = jax.random.split(key, 5)
    k_lat_tr, k_lat_ho = jax.random.split(k_lat)
    notes, invalid = [], []

    # Phase 0: IQL teacher (steps) + its kNN support (fixed)
    n0 = scaled_steps(cfg.teacher_steps, frac)
    teacher, s0 = _step_slope(lambda n: train_teacher(replace(cfg, teacher_steps=n), train_eps, k_teacher),
                              n0, "phase0 teacher", invalid)
    teacher_support, t_tsup = _timed_warm(lambda: fit_teacher_support(teacher, train_eps, held_eps, cfg))
    phase0 = PhaseRow("phase0_teacher", s0.per_step * n0 + t_tsup, project_hours(s0.per_step, cfg.teacher_steps, t_tsup))
    notes.append(f"phase0: {s0.per_step * 1e3:.2f} ms/step, teacher support {t_tsup:.1f} s")

    # Phase 1: ranked world model
    n1 = scaled_steps(cfg.wm_steps, frac)
    rank_fn = make_rank_fn(teacher, teacher_support, cfg) if cfg.w_rank > 0 else None
    wm, s1 = _step_slope(lambda n: train_world_model(replace(cfg, wm_steps=n), train_eps, k_wm, rank_fn),
                         n1, "phase1 world model", invalid)
    phase1 = PhaseRow("phase1_world_model", s1.per_step * n1, project_hours(s1.per_step, cfg.wm_steps))
    notes.append(f"phase1: {s1.per_step * 1e3:.2f} ms/step")

    # Phase 2: encode + kNN support (fixed), and the ensemble arm's dynamics ensemble (steps)
    def encode_and_fit():
        tr, ho = encode_episodes(wm, train_eps, k_lat_tr), encode_episodes(wm, held_eps, k_lat_ho)
        sup = KnnSupport.fit(support_key(tr.feat, tr.action), support_key(ho.feat, ho.action),
                             cfg.pca_dim, cfg.knn_k, cfg.quantile)
        return tr, ho, sup

    (train_lat, held_lat, support), t_p2 = _timed_warm(encode_and_fit)
    phase2 = PhaseRow("phase2_support", t_p2, project_hours(0.0, 0, t_p2))
    notes.append(f"phase2: encode + support fit {t_p2:.1f} s")

    ne = scaled_steps(cfg.ens_steps, frac)
    ens, se = _step_slope(lambda n: train_dyn_ensemble(replace(cfg, ens_steps=n), wm, train_eps, k_ens),
                          ne, "phase2 ensemble", invalid)
    phase2_ens = PhaseRow("phase2_ensemble", se.per_step * ne, project_hours(se.per_step, cfg.ens_steps))
    notes.append(f"phase2 ensemble: {se.per_step * 1e3:.2f} ms/step")

    # Phase 3 for both arms: TD3+BC with the calibrated gate (`ours`) and with the ensemble signal
    n3 = scaled_steps(cfg.agent_steps, frac)
    ev = agent_events(cfg)
    phase3, t_ep, result = {}, None, None
    for arm_name, arm_ens in (("ours", None), ("ensemble", ens)):
        c = _measure_agent(cfg, n3, arm_name, wm, train_eps, held_eps, support, arm_ens, (train_lat, held_lat), invalid)
        agent, ctx = c.got["agent"], c.got["ctx"]
        if result is None:  # one evaluation episode; the cost does not depend on the arm's gate
            result, t_ep = _timed_warm(lambda: evaluate(cfg, task, wm, agent, SEED, 1, env_factory))
        # The diagnostic scales with the number of episodes: feed it `eval_episodes` of them (copies of the one
        # real episode; the cost depends on their number and shape, not their content).
        full = replace(result, episodes=result.episodes * cfg.eval_episodes)
        _, t_diag = _timed_warm(lambda: checkpoint_metrics(cfg, wm, agent, ctx, arm_ens, full, held_eps, k_diag))
        t_ckpt = cfg.eval_episodes * t_ep + t_diag
        phase3[arm_name] = PhaseRow("phase3_agent", (c.t_real + c.t_img) * n3 + c.t_refit + t_ckpt,
                                    agent_hours(cfg, c.t_real, c.t_img, c.t_refit, t_ckpt))
        notes.append(f"phase3 {arm_name}: real {c.t_real * 1e3:.2f} ms/step x {ev.n_real}, imagined "
                     f"{c.t_img * 1e3:.2f} ms/step x {ev.n_img}, refit {c.t_refit:.1f} s x {ev.n_refits}, "
                     f"checkpoint {t_ckpt:.1f} s x {ev.n_ckpts} ({cfg.eval_episodes} x {t_ep:.1f} s eval episode "
                     f"+ {t_diag:.1f} s diagnostic)")

    arms = {"ours": [phase0, phase1, phase2, phase3["ours"]],
            "ensemble": [phase0, phase1, phase2, phase2_ens, phase3["ensemble"]]}
    return BenchResult(arms, time.perf_counter() - t_start, tuple(notes), tuple(invalid))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-root", type=Path, default=Path("/data/vd4rl"))
    ap.add_argument("--frac", type=float, default=0.01, help="fraction of each phase's steps to run (default 0.01)")
    ap.add_argument("--ledger", type=Path, default=None, help="CSV cost ledger to add this benchmark's wall time to")
    ap.add_argument("--usd-per-hour", type=float, default=None,
                    help="GPU price recorded in the ledger (default: Config.gpu_usd_per_hour)")
    ap.add_argument("--tiny", action="store_true", help="Config.tiny() and no episode-length check (smoke tests)")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(message)s")
    cfg = Config.tiny() if args.tiny else Config.default()
    res = run_benchmark(cfg, args.task, args.dataset, args.data_root, args.frac, make_env,
                        expected_len=None if args.tiny else _AUTO)
    print(format_report(res.arms, cfg.max_gpu_hours_per_run, res.notes, res.invalid), end="")
    if args.ledger is not None:  # the benchmark's own spend is real even when the verdict is INVALID
        rate = cfg.gpu_usd_per_hour if args.usd_per_hour is None else args.usd_per_hour
        CostLedger(args.ledger).record(f"bench-{args.task}-{args.dataset}", "bench_timing", res.wall_s / 3600.0, rate)
    totals = {name: total_hours(rows) for name, rows in res.arms.items()}
    return judge(totals, cfg.max_gpu_hours_per_run, res.invalid)[0]


if __name__ == "__main__":
    raise SystemExit(main())
