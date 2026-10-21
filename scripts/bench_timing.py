"""Timing benchmark for one (task, dataset) setting: projects the GPU-hours of Phases 0-3 (Task 14, Step 4).

    python scripts/bench_timing.py --task cheetah_run --dataset medium --data-root /data/vd4rl \
        [--frac 0.01] [--ledger runs/ledger.csv] [--usd-per-hour 0.55] [--tiny]

Runs `frac` of every phase's configured steps under `Config.default()` (step counts overridden with
`dataclasses.replace`), using the real pipeline functions for arm `ours` (the most expensive one), and
extrapolates to the full step counts. Prints one row per phase (measured seconds, projected hours), the
total of Phases 0-3, and a PASS / FAIL line against `cfg.max_gpu_hours_per_run`; the exit code is 1 on FAIL.

How JIT compile time is excluded. Several training functions jit with `cfg` as a static argument, so every
distinct step count recompiles. Each step-driven phase is therefore run three times: a throwaway run, then a
short run (WARM_STEPS) and the timed run (`frac` of the steps). The per-step cost is the slope between the
two timed runs, so compile and setup (identical in both) cancel; the intercept is reported as "fixed".
Phases whose cost does not depend on step counts (the Phase-0 teacher support, the Phase-2 encode + kNN fit,
one checkpoint evaluation) are run twice and the second run is timed.

Phase 3 is a sum of four measured unit costs (see `agent_hours`): a real-only step, an imagined step, one
gate refit, and one checkpoint (evaluation episodes + diagnostic). The unit costs are multiplied by the event
counts the full config implies, so the periodic costs (refits, checkpoint evaluation) are projected, not
scaled by `frac`. The ensemble arm's extra Phase-2 cost is listed separately and is not in the total.

Not included: per-run JIT compile (about a minute per run), data loading, and the Phase-3 `evaluate` cost
beyond the single timed episode per checkpoint (multiplied by `cfg.eval_episodes`).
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
BenchResult = namedtuple("BenchResult", "rows extras wall_s notes", defaults=((),))


# --------------------------------------------------------------------------- pure: extrapolation
def scaled_steps(full: int, frac: float, n_warm: int = WARM_STEPS) -> int:
    """Steps of the timed slice: ceil(frac * full), never fewer than `n_warm + 4` (so the slope is measurable)."""
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"frac must be in (0, 1], got {frac}")
    return max(math.ceil(full * frac), n_warm + 4)


def slope_and_fixed(t_warm: float, n_warm: int, t_run: float, n_run: int) -> tuple[float, float]:
    """(seconds per step, fixed seconds) from two runs of `n_warm` < `n_run` steps; compile and setup cost
    is common to both and ends up in `fixed`. A negative slope (pure noise) is clamped to 0."""
    if n_run <= n_warm:
        raise ValueError(f"the timed run needs more steps than the warm-up run, got {n_run} <= {n_warm}")
    raw = (t_run - t_warm) / (n_run - n_warm)
    if raw <= 0:
        log.warning("non-positive slope (%.3g s/step): timing noise exceeds the step cost; clamped to 0", raw)
    per_step = max(raw, 0.0)
    return per_step, max(t_warm - per_step * n_warm, 0.0)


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


def format_report(rows, total_h: float, cap_h: float, extras=(), notes=()) -> str:
    """The table, the total, optional extra rows / notes, and the PASS / FAIL line as the last line."""
    width = max(len(r.name) for r in [*rows, *extras, PhaseRow("total (Phases 0-3)", 0, 0)])
    head = f"{'phase':<{width}}  {'measured s':>12}  {'projected h':>12}"
    lines = [head, "-" * len(head)]
    lines += [f"{r.name:<{width}}  {r.measured_s:>12.1f}  {r.projected_h:>12.2f}" for r in rows]
    lines.append("-" * len(head))
    lines.append(f"{'total (Phases 0-3)':<{width}}  {sum(r.measured_s for r in rows):>12.1f}  {total_h:>12.2f}")
    if extras:
        lines.append("")
        lines += [f"{r.name:<{width}}  {r.measured_s:>12.1f}  {r.projected_h:>12.2f}  (not in total)" for r in extras]
    if notes:
        lines.append("")
        lines += list(notes)
    lines.append("")
    lines.append(verdict(total_h, cap_h)[1])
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


def _step_slope(run, n_run: int, label: str):
    """(result of the n_run run, seconds / step, fixed seconds) for `run(n_steps)`; see the module docstring."""
    log.info("%s: %d steps (+ throwaway and %d-step runs)", label, n_run, WARM_STEPS)
    run(1)
    _, t_warm = _timed(lambda: run(WARM_STEPS))
    out, t_run = _timed(lambda: run(n_run))
    per_step, fixed = slope_and_fixed(t_warm, WARM_STEPS, t_run, n_run)
    log.info("%s: %.2f ms/step, fixed %.1f s", label, per_step * 1e3, fixed)
    return out, per_step, fixed


def _measure_agent(cfg, n, wm, train_eps, held_eps, support, lat):
    """Unit costs of Phase 3: (t_real, t_img, t_refit, last captured (agent, ctx))."""
    arm = ARMS["ours"]
    key = jax.random.PRNGKey(SEED)

    def run(n_steps, warmup, refit_every=NEVER):
        c = replace(cfg, agent_steps=n_steps, warmup_steps=warmup, refit_every=refit_every, ckpt_every=NEVER)
        got = {}
        train_agent(c, arm, wm, train_eps, held_eps, support, None, key,
                    lambda step, agent, ctx: got.update(agent=agent, ctx=ctx), latents=lat)
        return got

    def timed_run(n_steps, warmup, refit_every=NEVER):
        got, t = _timed(lambda: run(n_steps, warmup, refit_every))
        return got, t

    log.info("phase3: unit costs from runs of %d steps", n)
    run(3, 1)  # throwaway: touches the real-only and imagined paths and the refit
    _, tw = timed_run(WARM_STEPS, WARM_STEPS)
    _, tr = timed_run(n, n)
    t_real, _ = slope_and_fixed(tw, WARM_STEPS, tr, n)
    _, tw = timed_run(WARM_STEPS, 0)
    got, t_one = timed_run(n, 0)  # one refit, at step 0
    t_img, _ = slope_and_fixed(tw, WARM_STEPS, t_one, n)
    every = max(1, n // 2)
    _, t_many = timed_run(n, 0, every)
    probe = replace(cfg, agent_steps=n, warmup_steps=0, refit_every=every)
    extra_refits = agent_events(probe).n_refits - 1
    t_refit = max((t_many - t_one) / extra_refits, 0.0) if extra_refits > 0 else 0.0
    log.info("phase3: real %.2f ms/step, imagined %.2f ms/step, refit %.1f s", t_real * 1e3, t_img * 1e3, t_refit)
    return t_real, t_img, t_refit, got


def run_benchmark(cfg: Config, task: str, dataset: str, data_root, frac: float, env_factory=make_env,
                  expected_len=_AUTO) -> BenchResult:
    """Measure and project every phase; see the module docstring."""
    t_start = time.perf_counter()
    eps = load_episodes(resolve_dir(Path(data_root), task, dataset), cfg.action_repeat, expected_len=expected_len)
    train_eps, held_eps = split_episodes(eps, cfg.heldout_frac, SEED)
    key = jax.random.PRNGKey(SEED)
    k_teacher, k_wm, k_lat, k_ens, k_diag = jax.random.split(key, 5)
    k_lat_tr, k_lat_ho = jax.random.split(k_lat)
    notes = []

    # Phase 0: IQL teacher (steps) + its kNN support (fixed)
    n0 = scaled_steps(cfg.teacher_steps, frac)
    teacher, p0, f0 = _step_slope(lambda n: train_teacher(replace(cfg, teacher_steps=n), train_eps, k_teacher),
                                  n0, "phase0 teacher")
    teacher_support, t_tsup = _timed_warm(lambda: fit_teacher_support(teacher, train_eps, held_eps, cfg))
    phase0 = PhaseRow("phase0_teacher", p0 * n0 + t_tsup, project_hours(p0, cfg.teacher_steps, t_tsup))
    notes.append(f"phase0: {p0 * 1e3:.2f} ms/step, teacher support {t_tsup:.1f} s")

    # Phase 1: ranked world model
    n1 = scaled_steps(cfg.wm_steps, frac)
    rank_fn = make_rank_fn(teacher, teacher_support, cfg) if cfg.w_rank > 0 else None
    wm, p1, f1 = _step_slope(lambda n: train_world_model(replace(cfg, wm_steps=n), train_eps, k_wm, rank_fn),
                             n1, "phase1 world model")
    phase1 = PhaseRow("phase1_world_model", p1 * n1, project_hours(p1, cfg.wm_steps))
    notes.append(f"phase1: {p1 * 1e3:.2f} ms/step")

    # Phase 2: encode + kNN support (fixed); the ensemble arm's extra heads are reported separately
    def encode_and_fit():
        tr, ho = encode_episodes(wm, train_eps, k_lat_tr), encode_episodes(wm, held_eps, k_lat_ho)
        sup = KnnSupport.fit(support_key(tr.feat, tr.action), support_key(ho.feat, ho.action),
                             cfg.pca_dim, cfg.knn_k, cfg.quantile)
        return tr, ho, sup

    (train_lat, held_lat, support), t_p2 = _timed_warm(encode_and_fit)
    phase2 = PhaseRow("phase2_support", t_p2, project_hours(0.0, 0, t_p2))
    notes.append(f"phase2: encode + support fit {t_p2:.1f} s")

    ne = scaled_steps(cfg.ens_steps, frac)
    _, pe, _ = _step_slope(lambda n: train_dyn_ensemble(replace(cfg, ens_steps=n), wm, train_eps, k_ens),
                           ne, "phase2 ensemble")
    ensemble = PhaseRow("phase2_ensemble", pe * ne, project_hours(pe, cfg.ens_steps))

    # Phase 3: TD3+BC with the calibrated gate (arm `ours`)
    n3 = scaled_steps(cfg.agent_steps, frac)
    t_real, t_img, t_refit, got = _measure_agent(cfg, n3, wm, train_eps, held_eps, support, (train_lat, held_lat))
    agent, ctx = got["agent"], got["ctx"]
    result, t_ep = _timed_warm(lambda: evaluate(cfg, task, wm, agent, SEED, 1, env_factory))
    _, t_diag = _timed_warm(lambda: checkpoint_metrics(cfg, wm, agent, ctx, None, result, held_eps, k_diag))
    t_ckpt = cfg.eval_episodes * t_ep + t_diag
    phase3 = PhaseRow("phase3_agent", (t_real + t_img) * n3 + t_refit + t_ckpt,
                      agent_hours(cfg, t_real, t_img, t_refit, t_ckpt))
    ev = agent_events(cfg)
    notes.append(f"phase3: real {t_real * 1e3:.2f} ms/step x {ev.n_real}, imagined {t_img * 1e3:.2f} ms/step x {ev.n_img}, "
                 f"refit {t_refit:.1f} s x {ev.n_refits}, checkpoint {t_ckpt:.1f} s x {ev.n_ckpts} "
                 f"({cfg.eval_episodes} x {t_ep:.1f} s eval episode + {t_diag:.1f} s diagnostic)")

    rows = [phase0, phase1, phase2, phase3]
    return BenchResult(rows, [ensemble], time.perf_counter() - t_start, tuple(notes))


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
    total = total_hours(res.rows)
    print(format_report(res.rows, total, cfg.max_gpu_hours_per_run, res.extras, res.notes), end="")
    if args.ledger is not None:
        rate = cfg.gpu_usd_per_hour if args.usd_per_hour is None else args.usd_per_hour
        CostLedger(args.ledger).record(f"bench-{args.task}-{args.dataset}", "bench_timing", res.wall_s / 3600.0, rate)
    return 0 if verdict(total, cfg.max_gpu_hours_per_run)[0] else 1


if __name__ == "__main__":
    raise SystemExit(main())
