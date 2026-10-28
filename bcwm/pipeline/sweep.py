"""Named sweeps over (task, dataset) settings x arms x seeds: cost plan, launcher, and reuse of pilot runs.

A sweep is a name in `SWEEPS` mapping to (settings, arms); its runs are `settings x SEEDS x arms`, ordered by
setting, then seed, then `ARM_ORDER`. Within one (setting, seed) the ranked arms come first, `ours` leading, then
the unranked ones (`base`, `no_rank`), so the cached Phases 0-1 (teacher, ranked / unranked world model, support)
are each built once and reused by the arms that follow. `ARM_ORDER` is derived from `td3bc.ARMS`, so a new arm
cannot be forgotten.

    main      all 6 settings x (ours, base)                                              36 runs
    ablation  cheetah_run/medium x (ours, ensemble, pixel, fixed, no_support, no_calib, no_rank)   21 runs
    pivot     walker_walk/medium_expert x (ours, ensemble, base)                           9 runs

Run `r` writes `out_root/<task>-<dataset>/<arm>/s<seed>/metrics.jsonl` (`run_dir`). The pilot already ran
cheetah_run/medium x (ours, ensemble, base) x seeds 0-2 under `pilot_root/<arm>/s<seed>`; `locate` points a sweep
run at that directory (no copying) when the setting and arm match and the pilot run is complete for the current
`agent_steps`, so those runs are neither repeated nor charged twice.

Cost. `estimate_hours` is the per-run cap `max_gpu_hours_per_run` until three runs are in the ledger, then
1.25 x the largest measured run (never above the cap). It is deliberately a max, not a mean: `ours` builds the
teacher and world model, `ensemble` and `no_rank` reuse them, and the guard should price the expensive case.
`plan` reads only and uses that one estimate for every run still to do; `launch` re-evaluates it before each run
as the ledger grows. Both compare against `budget_usd - reserve_usd`.
"""
from pathlib import Path
from typing import NamedTuple

from bcwm.agent.td3bc import ARMS
from bcwm.config import Config
from bcwm.data.vd4rl import _AUTO
from bcwm.pipeline import pilot
from bcwm.pipeline.costlog import BudgetExceeded, CostLedger
from bcwm.pipeline.pilot import LaunchResult, is_complete
from bcwm.pipeline.run import run_arm
from bcwm.published import PUBLISHED

SETTINGS = tuple(PUBLISHED)                    # the 6 (task, dataset) keys, in table order
SEEDS = (0, 1, 2)
ABLATION_SETTING = ("cheetah_run", "medium")   # the pilot setting, where the base fails (Plan 1's rationale)
PIVOT_SETTING = ("walker_walk", "medium_expert")  # a different task from the pilot; the largest model-based vs model-free gap (43.9 vs 86.4)
SWEEPS: dict[str, tuple[tuple[tuple[str, str], ...], tuple[str, ...]]] = {
    "main": (SETTINGS, ("ours", "base")),
    "ablation": ((ABLATION_SETTING,), ("ours", "ensemble", "pixel", "fixed", "no_support", "no_calib", "no_rank")),
    "pivot": ((PIVOT_SETTING,), ("ours", "ensemble", "base")),
}
# ranked arms (`ours` first) before unranked ones: cached Phases 0-1 are built once and reused
ARM_ORDER = (("ours",) + tuple(a for a in ARMS if ARMS[a].ranked and a != "ours")
             + tuple(a for a in ARMS if not ARMS[a].ranked))
MIN_RUNS_FOR_MEASURED = 3    # fewer finished runs than this: no basis for a measured estimate
ESTIMATE_MARGIN = 1.25       # estimate = margin x the largest measured run


class Run(NamedTuple):
    task: str
    dataset: str
    arm: str
    seed: int

    def __str__(self) -> str:
        return f"{self.task}/{self.dataset}/{self.arm}/s{self.seed}"


def runs_for(sweep: str) -> list[Run]:
    """The runs of the named sweep, ordered by setting, then seed, then `ARM_ORDER`."""
    if sweep not in SWEEPS:
        raise ValueError(f"unknown sweep {sweep!r}; known: {', '.join(SWEEPS)}")
    settings, arms = SWEEPS[sweep]
    return [Run(task, dataset, arm, seed) for task, dataset in settings for seed in SEEDS
            for arm in ARM_ORDER if arm in arms]


def run_dir(out_root, run: Run) -> Path:
    return Path(out_root) / f"{run.task}-{run.dataset}" / run.arm / f"s{run.seed}"


def locate(run: Run, out_root, pilot_root, agent_steps: int) -> Path:
    """Where `run` lives: the pilot's directory when the run is one the pilot did (same setting, an arm in
    `pilot.ARMS`) and that directory is complete for `agent_steps`, else `run_dir(out_root, run)`."""
    if pilot_root is not None and (run.task, run.dataset) == (pilot.TASK, pilot.DATASET) and run.arm in pilot.ARMS:
        candidate = pilot.run_dir(pilot_root, run.arm, run.seed)
        if is_complete(candidate, agent_steps):
            return candidate
    return run_dir(out_root, run)


def estimate_hours(cfg: Config, ledger: CostLedger) -> float:
    """GPU-hours to assume for the next run: `min(cap, 1.25 x the largest run in the ledger)` once at least 3
    runs are recorded, else the per-run cap `cfg.max_gpu_hours_per_run`."""
    hours = ledger.run_hours()
    if len(hours) < MIN_RUNS_FOR_MEASURED:
        return cfg.max_gpu_hours_per_run
    return min(cfg.max_gpu_hours_per_run, ESTIMATE_MARGIN * max(hours.values()))


def plan(cfg: Config, sweep: str, out_root, ledger: CostLedger, pilot_root) -> str:
    """Markdown cost plan for `sweep`: one row per run with its status (`done` if its located directory is
    complete, else `todo`), the estimated cost of a todo run, and the cumulative total (dollars already in the
    ledger plus the estimates so far) against `budget_usd - reserve_usd`, flagged `OVER` once it passes. Reads only."""
    runs = runs_for(sweep)
    limit, spent = cfg.budget_usd - cfg.reserve_usd, ledger.total_usd()
    hours = estimate_hours(cfg, ledger)
    per_run = hours * cfg.gpu_usd_per_hour
    total, n_todo, rows = spent, 0, []
    for run in runs:
        if is_complete(locate(run, out_root, pilot_root, cfg.agent_steps), cfg.agent_steps):
            status, est = "done", "-"
        else:
            status, est, total, n_todo = "todo", f"${per_run:.2f}", total + per_run, n_todo + 1
        rows.append(f"| {run} | {status} | {est} | ${total:.2f}{' OVER' if total > limit else ''} |")
    head = [f"# Sweep plan: {sweep}", "",
            f"{len(runs)} runs: {len(runs) - n_todo} done, {n_todo} to do. Estimate {hours:.2f} GPU-h per run "
            f"(${per_run:.2f} at ${cfg.gpu_usd_per_hour}/h). Spent so far ${spent:.2f}; limit ${limit:.2f} "
            f"(budget ${cfg.budget_usd:.0f} minus ${cfg.reserve_usd:.0f} reserve).", "",
            "| run | status | est. cost | cumulative |", "|---|---|---|---|"]
    tail = ["", f"Projected total ${total:.2f} against the limit ${limit:.2f}"
                + (": OVER, the budget guard will stop this sweep." if total > limit else ": within budget.")]
    return "\n".join(head + rows + tail) + "\n"


def launch(cfg: Config, sweep: str, data_root, cache_root, out_root, ledger: CostLedger, pilot_root=None,
           tiny: bool = False, allow_reserve: bool = False) -> LaunchResult:
    """Run the sweep's runs in `runs_for` order (resumable, like `pilot.launch`). A run whose located directory
    (`locate`) already ends with the final checkpoint is skipped. Before each run that will start,
    `ledger.check_can_launch` is called with `estimate_hours`; on `BudgetExceeded` nothing more is launched, the
    incomplete remaining runs are listed in `skipped`, and `exit_code` is 1. `LaunchResult` lists `Run`s here.
    Any other exception from a run propagates (its cost is already in the ledger)."""
    runs = runs_for(sweep)
    result = LaunchResult()
    for i, run in enumerate(runs):
        out_dir = locate(run, out_root, pilot_root, cfg.agent_steps)
        if is_complete(out_dir, cfg.agent_steps):
            print(f"[sweep] {run}: already complete, skipping")
            result.already_done.append(run)
            continue
        try:
            ledger.check_can_launch(est_hours=estimate_hours(cfg, ledger), cfg=cfg, allow_reserve=allow_reserve)
        except BudgetExceeded as e:
            result.skipped = [r for r in runs[i:]
                              if not is_complete(locate(r, out_root, pilot_root, cfg.agent_steps), cfg.agent_steps)]
            result.exit_code = 1
            print(f"[sweep] STOPPED by the budget guard: {e}")
            print(f"[sweep] skipped runs ({len(result.skipped)}): " + ", ".join(map(str, result.skipped)))
            return result
        print(f"[sweep] launching {run} ({i + 1}/{len(runs)})")
        run_arm(cfg, run.arm, run.task, run.dataset, run.seed, data_root, cache_root, out_dir,
                expected_len=None if tiny else _AUTO, ledger=ledger)
        result.ran.append(run)
    return result
