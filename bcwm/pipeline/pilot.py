"""The pilot (spec 5.5, the project's kill point): launcher, report, and the CONTINUE / MIXED / PIVOT rule.

The pilot is `cheetah_run / medium`, arms `ours`, `ensemble`, `base`, seeds 0-2: nine runs, six world-model
trainings (the `ensemble` arm reuses the cached Phases 0-1 of `ours`, which is why `ours` runs first).
Run `r` writes `out_root/<arm>/s<seed>/metrics.jsonl` (see `bcwm.pipeline.run`).

Decision rule (`decide_pilot`):
    returns_win = mean(ours) - mean(ens) > pooled_std(ours, ens)
    diag_win    = rho_diff_ci(oracle_bellman_err, oracle_latent_err, gap) = (diff, lo, hi) has diff > 0.2 and lo > 0
    both -> CONTINUE, exactly one -> MIXED, neither -> PIVOT
`pooled_std` is the sample standard deviation (ddof=1) over the union of the two arms' final scores. The
"final score" of a run is the `score` on the last line of its metrics file.

The report pools the checkpoint rows of all nine runs. Before every statistic, rows where any involved value
is null are dropped, and the count is reported; fewer than 3 rows left means "insufficient data". The
diagnostic table also lists the Bellman errors divided by `v_scale` (informational; the verdict uses the
raw statistic). A `## Coverage (exploratory)` section (`coverage_table`) gives each arm's mean
`diagnostic.COVERAGE_KEYS` columns against nominal 1 - alpha; it is post-hoc, not pre-registered, and enters
neither `decide_pilot` nor the diagnostic table.

The report ends with a post-hoc section (`bcwm.pipeline.flip_report`, not pre-registered and not used by the
verdict): the same statistic against `gap_unflipped` and each metric's ρ against `flip_rate`, with run-clustered
CIs. It reads the flip columns of the rows and says so when they are absent.
"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from bcwm.config import Config
from bcwm.data.vd4rl import _AUTO
from bcwm.eval.diagnostic import CI_LEVEL, COVERAGE_KEYS, KEYS, rho_diff_ci, spearman_ci
from bcwm.pipeline.costlog import BudgetExceeded, CostLedger
from bcwm.pipeline.flip_report import build_flip_report
from bcwm.pipeline.run import METRICS_FILE, run_arm, run_stamp
from bcwm.published import PUBLISHED

TASK, DATASET = "cheetah_run", "medium"
ARMS = ("ours", "ensemble", "base")   # order matters: `ensemble` reuses the artifacts `ours` cached
SEEDS = (0, 1, 2)
MIN_ROWS = 3                          # spearman_ci / rho_diff_ci need at least this many samples
GATE_SHUT = 0.9                       # an arm whose mean zero_len_frac exceeds this is flagged
NORMALIZED = ("oracle_bellman_err", "deploy_bellman_err",          # also reported divided by v_scale
              "oracle_td_residual", "deploy_td_residual")
DIAG_DIFF_MIN = 0.2                   # diag_win: point estimate must exceed this ...
                                      # ... and the CI's lower end must exceed 0


# --------------------------------------------------------------------------- decision rule
def _finite_scores(name: str, values) -> np.ndarray:
    a = np.asarray(values, np.float64).reshape(-1)
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a non-empty list of finite scores, got {list(values)}")
    return a


def pooled_std(ours, ens) -> float:
    """Sample std (ddof=1) over the union of the two arms' values."""
    a, b = _finite_scores("ours", ours), _finite_scores("ens", ens)
    if a.size + b.size < 2:
        raise ValueError("need at least 2 scores in total to compute a standard deviation")
    return float(np.std(np.concatenate([a, b]), ddof=1))


def returns_win(ours, ens) -> bool:
    return bool(np.mean(_finite_scores("ours", ours)) - np.mean(_finite_scores("ens", ens)) > pooled_std(ours, ens))


def diag_win(diag_diff: tuple[float, float, float]) -> bool:
    """`diag_diff` is `(diff, lo, hi)` from `rho_diff_ci(oracle_bellman_err, oracle_latent_err, gap)`."""
    return bool(diag_diff[0] > DIAG_DIFF_MIN and diag_diff[1] > 0)


def decide_pilot(ours: list[float], ens: list[float], diag_diff: tuple[float, float, float]) -> str:
    """"CONTINUE" if both wins hold, "MIXED" if exactly one, "PIVOT" if neither (see the module docstring)."""
    n = int(returns_win(ours, ens)) + int(diag_win(diag_diff))
    return ("PIVOT", "MIXED", "CONTINUE")[n]


# --------------------------------------------------------------------------- launcher
def run_dir(out_root: Path, arm: str, seed: int) -> Path:
    return Path(out_root) / arm / f"s{seed}"


def is_complete(out_dir: Path, agent_steps: int) -> bool:
    """True if `out_dir/metrics.jsonl` ends with the final checkpoint line (`step == agent_steps`).
    A missing, empty, or torn (unparseable) last line is incomplete."""
    path = Path(out_dir) / METRICS_FILE
    if not path.is_file():
        return False
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    if not lines:
        return False
    try:
        return json.loads(lines[-1]).get("step") == agent_steps
    except (json.JSONDecodeError, AttributeError):
        return False


def run_stamp_of(out_dir: Path) -> str | None:
    """The `config_stamp` (see `bcwm.pipeline.run.run_stamp`) on the last row of `out_dir/metrics.jsonl`, or
    None if the file is missing, empty or torn, or the row has no stamp (a run written before stamping)."""
    path = Path(out_dir) / METRICS_FILE
    if not path.is_file():
        return None
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    try:
        stamp = json.loads(lines[-1]).get("config_stamp") if lines else None
    except (json.JSONDecodeError, AttributeError):
        return None
    return stamp if isinstance(stamp, str) else None


def is_stale(out_dir: Path, agent_steps: int, stamp: str) -> bool:
    """True if `out_dir` holds a *complete* run (see `is_complete`) whose stamp is not `stamp` (including a run
    with no stamp). Such a run was produced by another config or code version."""
    return is_complete(out_dir, agent_steps) and run_stamp_of(out_dir) != stamp


@dataclass
class LaunchResult:
    ran: list = field(default_factory=list)           # [(arm, seed)] runs started and finished
    already_done: list = field(default_factory=list)  # [(arm, seed)] runs skipped because they were complete
    skipped: list = field(default_factory=list)       # [(arm, seed)] runs not launched because the budget stopped us
    stale: list = field(default_factory=list)         # [(arm, seed)] complete runs of another stamp: nothing was launched
    exit_code: int = 0                                # 1: stopped by the budget guard; 2: refused, stale runs


def _name(arm: str, seed: int) -> str:
    return f"{arm}/s{seed}"


def launch(cfg: Config, data_root, cache_root, out_root, ledger: CostLedger, tiny: bool = False,
           allow_reserve: bool = False, arms=ARMS, seeds=SEEDS) -> LaunchResult:
    """Run the nine pilot runs in order (all seeds of `ours`, then `ensemble`, then `base`), or the subset
    `arms` x `seeds` (each a non-empty subset of ARMS / SEEDS), still in that order whatever order they are
    given in, so `ensemble` always follows the `ours` run whose artifacts it reuses. The runbook launches
    `ours` seed 0 alone first and inspects it before fanning out.

    A run whose metrics file already ends with its final checkpoint is skipped (resume; note that an
    interrupted run restarts from scratch, but its cached phase artifacts are reused). "Final" includes the run's
    `config_stamp`: before launching anything, every complete run in the plan whose stamp differs from
    `run_stamp(cfg)` (or has none) is listed, nothing is launched, `exit_code` is 2 and `stale` names them. Such
    runs are never overwritten or deleted; the author moves them aside (or reruns with the config that made
    them). Before each run that
    will actually start, `ledger.check_can_launch` is called with the per-run cap `max_gpu_hours_per_run`
    (conservative: most runs use less). On `BudgetExceeded` nothing more is launched, the unlaunched runs are
    listed, and `exit_code` is 1. Any other exception from a run propagates (its cost is already in the ledger).
    """
    bad = [a for a in arms if a not in ARMS] + [s for s in seeds if s not in SEEDS]
    if bad or not arms or not seeds:
        raise ValueError(f"arms must be a non-empty subset of {ARMS} and seeds of {SEEDS}; got arms={tuple(arms)}, "
                         f"seeds={tuple(seeds)}")
    plan = [(arm, seed) for arm in ARMS if arm in arms for seed in SEEDS if seed in seeds]
    result = LaunchResult()
    stamp = run_stamp(cfg)
    stale = [(arm, seed) for arm, seed in plan if is_stale(run_dir(out_root, arm, seed), cfg.agent_steps, stamp)]
    if stale:
        result.stale, result.exit_code = stale, 2
        print(f"[pilot] REFUSING to launch: {len(stale)} complete run(s) came from another config or code version "
              f"(current stamp {stamp}); nothing was launched or changed:")
        for arm, seed in stale:
            d = run_dir(out_root, arm, seed)
            print(f"[pilot]   {_name(arm, seed)}: {d} (stamp {run_stamp_of(d)})")
        print("[pilot] move those directories aside, or rerun with the config that produced them.")
        return result
    for i, (arm, seed) in enumerate(plan):
        out_dir = run_dir(out_root, arm, seed)
        if is_complete(out_dir, cfg.agent_steps):
            print(f"[pilot] {_name(arm, seed)}: already complete, skipping")
            result.already_done.append((arm, seed))
            continue
        try:
            ledger.check_can_launch(est_hours=cfg.max_gpu_hours_per_run, cfg=cfg, allow_reserve=allow_reserve)
        except BudgetExceeded as e:
            result.skipped = [r for r in plan[i:] if not is_complete(run_dir(out_root, *r), cfg.agent_steps)]
            result.exit_code = 1
            print(f"[pilot] STOPPED by the budget guard: {e}")
            print(f"[pilot] skipped runs ({len(result.skipped)}): "
                  + ", ".join(_name(*r) for r in result.skipped))
            return result
        print(f"[pilot] launching {_name(arm, seed)} ({i + 1}/{len(plan)})")
        run_arm(cfg, arm, TASK, DATASET, seed, data_root, cache_root, out_dir,
                expected_len=None if tiny else _AUTO, ledger=ledger)
        result.ran.append((arm, seed))
    return result


# --------------------------------------------------------------------------- report: loading
def load_runs(out_root) -> dict[tuple[str, int], list[dict]]:
    """{(arm, seed): checkpoint rows} for all nine runs. Raises if a run's file is missing or empty."""
    runs, missing = {}, []
    for arm in ARMS:
        for seed in SEEDS:
            path = run_dir(out_root, arm, seed) / METRICS_FILE
            if not path.is_file():
                missing.append(_name(arm, seed))
                continue
            try:
                rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            except json.JSONDecodeError as e:
                raise ValueError(f"{_name(arm, seed)}: {path} has an unparseable line (torn write?): {e}") from e
            if not rows:
                missing.append(_name(arm, seed) + " (empty)")
                continue
            runs[(arm, seed)] = rows
    if missing:
        raise FileNotFoundError(f"no {METRICS_FILE} for: " + ", ".join(missing) + f" under {out_root}")
    return runs


def check_complete(runs, agent_steps: int) -> None:
    """Raise ValueError naming every run whose last row is not the final checkpoint (`step == agent_steps`)."""
    bad = [f"{_name(arm, seed)} (last step {runs[(arm, seed)][-1].get('step')!r}, expected {agent_steps})"
           for arm in ARMS for seed in SEEDS if runs[(arm, seed)][-1].get("step") != agent_steps]
    if bad:
        raise ValueError("incomplete runs, refusing to issue a verdict: " + "; ".join(bad))


def _ok(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def final_scores(runs, arm: str) -> list[float]:
    """The `score` on each seed's last checkpoint line, in seed order."""
    out = []
    for seed in SEEDS:
        score = runs[(arm, seed)][-1].get("score")
        if not _ok(score):
            raise ValueError(f"{_name(arm, seed)}: final checkpoint has no finite score ({score!r})")
        out.append(float(score))
    return out


def _arm_mean(runs, arm: str, key: str) -> float:
    vals = [r[key] for seed in SEEDS for r in runs[(arm, seed)] if _ok(r.get(key))]
    return float(np.mean(vals)) if vals else float("nan")


def _complete_rows(rows: list[dict], keys) -> tuple[list[dict], int]:
    """(rows with every `keys` value present and finite, number of rows dropped)."""
    kept = [r for r in rows if all(_ok(r.get(k)) for k in keys)]
    return kept, len(rows) - len(kept)


# --------------------------------------------------------------------------- report: rendering
def _f(x: float, nd: int = 2) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{x:.{nd}f}"


def _ci(lo: float, hi: float) -> str:
    return f"[{_f(lo, 3)}, {_f(hi, 3)}]"


def _score_table(runs) -> list[str]:
    lines = ["| method | final score (mean ± std) | note |", "|---|---|---|"]
    for arm in ARMS:
        s = np.asarray(final_scores(runs, arm))
        lines.append(f"| {arm} | {s.mean():.2f} ± {s.std(ddof=1):.2f} | seeds: {', '.join(f'{v:.1f}' for v in s)} |")
    for name, v in PUBLISHED[(TASK, DATASET)].items():
        note = "published" if name != "best" else "published, best of the columns above"
        lines.append(f"| {name} | {v:.1f} | {note} |")
    return lines


def _length_table(runs) -> list[str]:
    lines = ["| arm | mean imagined length | mean zero_len_frac |", "|---|---|---|"]
    for arm in ARMS:
        lines.append(f"| {arm} | {_f(_arm_mean(runs, arm, 'mean_len'), 2)} | "
                     f"{_f(_arm_mean(runs, arm, 'zero_len_frac'), 3)} |")
    return lines


def _diag_table(pooled) -> list[str]:
    """One row per diagnostic metric, then the Bellman errors and TD residuals divided by the row's
    `v_scale` (the std of real 1-step targets under the checkpoint's value function), so that a value
    function that grows over training does not by itself drive the correlation. Informational only: the verdict uses the
    raw `oracle_bellman_err`."""
    pct = int(round(100 * CI_LEVEL))
    lines = [f"| metric | ρ vs gap | {pct}% CI | rows used | rows dropped |", "|---|---|---|---|---|"]
    stats = [(k, (k, "gap"), lambda r, k=k: r[k]) for k in KEYS]
    stats += [(f"{k} / v_scale", (k, "v_scale", "gap"), lambda r, k=k: r[k] / r["v_scale"])
              for k in NORMALIZED]
    for name, keys, value in stats:
        kept, dropped = _complete_rows(pooled, keys)
        if "v_scale" in keys:
            kept = [r for r in kept if r["v_scale"] > 0]
            dropped = len(pooled) - len(kept)
        if len(kept) < MIN_ROWS:
            lines.append(f"| {name} | insufficient data | | {len(kept)} | {dropped} |")
            continue
        rho, lo, hi = spearman_ci([value(r) for r in kept], [r["gap"] for r in kept])
        lines.append(f"| {name} | {_f(rho, 3)} | {_ci(lo, hi)} | {len(kept)} | {dropped} |")
    return lines


def coverage_table(groups, alpha: float = Config.alpha) -> list[str]:
    """Markdown lines for the exploratory coverage section: one row per (label, rows) in `groups`, with the mean
    over rows of each `COVERAGE_KEYS` column (rows where it is null or absent are skipped per column; runs written
    before the columns existed show `n/a`). Nominal is 1 - `alpha`. Not part of any verdict."""
    lines = [f"Empirical coverage of the calibrated Bellman bound (nominal 1 − alpha = {1 - alpha:.2f}); post-hoc and"
             " exploratory, not pre-registered, and not used by the verdict. `*_coverage` is the mean over horizons"
             " k = 1..H_max, `*_coverage_min` the worst horizon; oracle = the policy's own evaluation episodes (where"
             " exchangeability can fail: the number to read), deploy = held-out dataset episodes at the logged actions,"
             " the calibrator's own population (an in-sample control: near nominal by construction, and a shortfall"
             " there is drift of the value function since the last refit, not a generalization gap). Means over"
             " checkpoint rows.", "",
             "| group | " + " | ".join(COVERAGE_KEYS) + " | rows with coverage |", "|---" * (len(COVERAGE_KEYS) + 2) + "|"]
    for label, rows in groups:
        cells = []
        for k in COVERAGE_KEYS:
            vals = [r[k] for r in rows if _ok(r.get(k))]
            cells.append(_f(float(np.mean(vals)), 3) if vals else "n/a")
        n = sum(any(_ok(r.get(k)) for k in COVERAGE_KEYS) for r in rows)
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {n} / {len(rows)} |")
    return lines


def build_report(runs, total_usd: float, agent_steps: int) -> str:
    """The markdown text of `results/pilot.md` for `runs` (see `load_runs`) and the ledger total. Raises
    ValueError if any run has not reached its final checkpoint (`agent_steps`)."""
    check_complete(runs, agent_steps)
    ours, ens = final_scores(runs, "ours"), final_scores(runs, "ensemble")
    pooled = [r for arm in ARMS for seed in SEEDS for r in runs[(arm, seed)]]

    # the decision statistic: rho(bellman) - rho(latent) against gap, on rows where all three are present
    dkeys = ("oracle_bellman_err", "oracle_latent_err", "gap")
    kept, dropped = _complete_rows(pooled, dkeys)
    diff, why = None, f"insufficient data: {len(kept)} rows left, {dropped} dropped"
    if len(kept) >= MIN_ROWS:
        try:
            diff = tuple(rho_diff_ci([r[dkeys[0]] for r in kept], [r[dkeys[1]] for r in kept],
                                     [r["gap"] for r in kept]))
        except ValueError as e:
            why = f"rho_diff_ci raised: {e}"
        else:
            if not all(math.isfinite(v) for v in diff):
                why = (f"rho_diff_ci is not finite {tuple(_f(v, 3) for v in diff)}, e.g. a constant "
                       "metric or gap has no rank correlation")
                diff = None
    d_win = diag_win(diff) if diff is not None else False
    verdict = decide_pilot(ours, ens, diff if diff is not None else (float("nan"),) * 3)

    gap_, std_ = float(np.mean(ours) - np.mean(ens)), pooled_std(ours, ens)
    L = ["# Pilot report: cheetah_run / medium", "",
         "## Final scores", ""] + _score_table(runs) + [
         "", "Scores are normalized returns on the last checkpoint of each run; std is the sample std (ddof=1)"
         " over the 3 seeds.", "",
         "## Imagined rollouts", ""] + _length_table(runs) + [
         "", "Means over every checkpoint row of the arm's 3 seeds, nulls excluded.", "",
         "## Diagnostic", "",
         f"Pooled {len(pooled)} checkpoint rows from {len(runs)} runs. Rows with a null in any involved value"
         " are dropped per statistic.", ""] + _diag_table(pooled) + ["",
         "Rows `... / v_scale` divide the Bellman error by the checkpoint's `v_scale` (std of the real 1-step"
         " targets under its value function), so a growing value scale alone cannot drive ρ. They are"
         " informational: the verdict uses the raw statistic below.", "",
         "### Decision statistic", ""]
    if diff is None:
        L += [f"ρ(oracle_bellman_err, gap) − ρ(oracle_latent_err, gap): decision statistic unavailable "
              f"({why}). The verdict below is computed with diag_win = False."]
    else:
        L += [f"ρ(oracle_bellman_err, gap) − ρ(oracle_latent_err, gap) = {_f(diff[0], 3)}, "
              f"{int(round(100 * CI_LEVEL))}% CI {_ci(diff[1], diff[2])} ({len(kept)} rows used, {dropped} dropped)."]
    L += ["", "## Verdict", "",
          f"- returns_win: mean(ours) − mean(ensemble) = {gap_:.2f} vs pooled std {std_:.2f} "
          f"(sample std of the 6 final scores) → {returns_win(ours, ens)}",
          f"- diag_win: needs diff > {DIAG_DIFF_MIN} and CI lower end > 0 → {d_win}"
          + ("" if diff is not None else " (decision statistic unavailable; diag_win = False)"),
          "", f"**Verdict: {verdict}**", "",
          "## Spend", "",
          f"Total spend in the ledger: ${total_usd:.2f}.", "",
          "## Coverage (exploratory)", ""] + coverage_table(
              [(arm, [r for seed in SEEDS for r in runs[(arm, seed)]]) for arm in ARMS]) + ["",
          "## Watch", ""]
    flagged = [(a, _arm_mean(runs, a, "zero_len_frac")) for a in ARMS]
    flagged = [(a, z) for a, z in flagged if math.isfinite(z) and z > GATE_SHUT]
    if flagged:
        L += [f"- arm `{a}`: mean zero_len_frac {z:.3f} > {GATE_SHUT}: the gate is shut (rollouts are almost "
              "always truncated at step 1), so the agent is effectively real-data only." for a, z in flagged]
    else:
        L += [f"- No arm has mean zero_len_frac > {GATE_SHUT}."]
    L += ["", build_flip_report(pooled, title="Post-hoc: diagnostic with flips separated (not pre-registered)",
                                include_preregistered=False).rstrip("\n")]
    return "\n".join(L) + "\n"


def write_report(out_root, ledger: CostLedger, out_path, agent_steps: int) -> str:
    """Load the nine runs, write the report to `out_path`, and return its text. Nothing is written if a
    run is missing, torn, or incomplete (`step != agent_steps` on its last row)."""
    text = build_report(load_runs(out_root), ledger.total_usd(), agent_steps)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text)
    return text
