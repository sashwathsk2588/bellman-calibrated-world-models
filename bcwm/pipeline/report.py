"""Result, ablation and diagnostic reports for whole sweeps: the paper's tables, read from `metrics.jsonl` files.

File-reading analysis only: no training, no simulator. `load_sweep` reads every run of a named sweep (through
`sweep.locate`, so reused pilot runs are found in place); the table functions take that `{Run: rows}` dict, and
`write_reports` writes `main.md`, `ablation.md`, `diagnostic.md` and `diagnostic_rows.csv` into a results directory.

Completeness. A run is *complete* when its last row has `step == agent_steps`. Incomplete runs are loaded
(`diagnostic_rows.csv` lists their rows, flagged `complete = False`) but every table uses complete runs only: a
half-trained run's score and metrics are not final-checkpoint values. A missing, empty or torn (unparseable) file
leaves the run absent. A complete run whose final `score` is null or non-finite has no score, so it does not count
as a complete seed in the score tables.

Main table (`main_table`): one row per (task, dataset) setting of `published.PUBLISHED`, for arms `ours` and `base`.
A cell is the mean ± sample std (ddof=1) of the seeds' final-checkpoint `score`, with n. The best published value
is `PUBLISHED[...]["best"]` and the method that attains it (argmax over the non-"best" columns). Two checks:
    beats base   `pilot.returns_win(ours, base)`: mean(ours) - mean(base) > pooled std of the six scores
                 (the pilot's returns rule, applied per setting)
    >= best      mean(ours) >= best published
A setting with fewer than `N_SEEDS` complete seeds for either arm shows `incomplete (n/3)` for that arm and counts
as "no" on both checks. `win_bar` counts both checks over the settings and returns MET iff each is true in at
least `WIN_BAR_MIN` (4) of them (the project's bar: beat the per-setting best published score in >= 4 of 6; "clearly
beat our own base" is made concrete as the returns rule).

Ablation table (`ablation_table`): one row per arm of the ablation setting (cheetah_run / medium), over complete
runs: final score, final-checkpoint `gap` (mean over seeds), mean `mean_len`, mean `zero_len_frac`, and the mean over
checkpoint rows of `|agent_matched_mean_len - agent_target_mean_len|` (length-match error; "—" for arms that do not
log the pair). Nulls are excluded from each mean. Every arm of the ablation sweep has a row; one with no loaded run
reads `0/0`, so a missing arm cannot vanish from the table. `agent_steps` is required: there is no "treat every
run as complete" mode.

Diagnostic tables (`diagnostic_tables`): the checkpoint rows of every complete run, pooled, with the run label
`arm/task/dataset/seed` as the bootstrap cluster (a bootstrap over whole runs, `diagnostic.*_clustered`). Pooled and
per-setting Spearman correlations of each `KEYS` metric (and the Bellman errors / TD residuals divided by `v_scale`)
with `gap`; and the contrasts rho(oracle_bellman_err, gap) - rho(X, gap) for X = oracle_pixel_err,
oracle_latent_err, oracle_td_residual (the last is the Fujimoto contrast: the critic's own TD residual against the
model-induced target error). Before every statistic, rows with a null in any involved value are dropped and the
count is reported; fewer than `MIN_ROWS` rows or fewer than two runs left means "insufficient data". Unlike the
pilot verdict (a pre-registered row bootstrap), these CIs resample whole runs. A last `### Coverage (exploratory)`
table (`pilot.coverage_table`) gives the mean `diagnostic.COVERAGE_KEYS` columns per arm; it is descriptive only and
outside every correlation and contrast. The CSV carries those columns after `KEYS`.

Run stamps. Each run's rows carry a `config_stamp` (`run.run_stamp`: the config and code version that produced it).
`load_sweep` reads runs of any stamp (a complete pilot run is found in place whatever its stamp), and every report
that `write_reports` writes opens with a `**Warning:**` line when the loaded runs do not share one stamp, or any
run has none (written before stamping): it counts the runs per stamp. Nothing is dropped; the author decides.
The launchers (`sweep.launch`, `pilot.launch`) refuse to reuse such runs.

The pilot's helpers (`_ok`, `_complete_rows`, `_f`, `_ci`, `returns_win`) are used in place from `pilot`.
"""
import csv
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from bcwm.eval.diagnostic import CI_LEVEL, COVERAGE_KEYS, KEYS, rho_diff_ci_clustered, spearman_ci_clustered
from bcwm.pipeline import sweep
from bcwm.pipeline.pilot import MIN_ROWS, NORMALIZED, _ci, _complete_rows, _f, _ok, coverage_table, returns_win
from bcwm.pipeline.run import METRICS_FILE
from bcwm.pipeline.sweep import Run
from bcwm.published import PUBLISHED

N_SEEDS = len(sweep.SEEDS)   # complete seeds an arm needs in a setting before its row counts
WIN_BAR_MIN = 4              # settings (of len(PUBLISHED)) that must satisfy each check
N_BOOT, BOOT_SEED = 2000, 0
DASH = "—"
CONTRASTS = ("oracle_pixel_err", "oracle_latent_err", "oracle_td_residual")   # each against oracle_bellman_err
CSV_LEAD = ("group", "arm", "task", "dataset", "seed", "complete", "step", "score", "gap", "v_scale", "mean_len",
            "zero_len_frac", "threshold") + KEYS + COVERAGE_KEYS


# --------------------------------------------------------------------------- loading
def _read_run(path: Path) -> list[dict] | None:
    """The checkpoint rows of the run directory `path`, or None if the file is missing, empty or torn."""
    f = Path(path) / METRICS_FILE
    if not f.is_file():
        return None
    try:
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    except json.JSONDecodeError:
        return None
    if not rows or not all(isinstance(r, dict) for r in rows):
        return None
    return rows


def load_sweep(name: str, out_root, pilot_root, agent_steps: int) -> dict[Run, list[dict]]:
    """{Run: checkpoint rows} for the runs of sweep `name` that have a readable metrics file at
    `sweep.locate(run, out_root, pilot_root, agent_steps, None)` (any run stamp: see `mixed_stamp_warning`).
    Missing, empty and torn files leave the run out; runs that have not reached `agent_steps` are loaded (see
    `run_complete`)."""
    runs = {}
    for run in sweep.runs_for(name):
        rows = _read_run(sweep.locate(run, out_root, pilot_root, agent_steps, None))
        if rows is not None:
            runs[run] = rows
    return runs


UNSTAMPED = "unstamped"


def mixed_stamp_warning(runs) -> str | None:
    """A `**Warning:** ...` line when the loaded runs do not all share one `config_stamp` (the last row's) or
    any has none, listing `stamp: number of runs` for each, else None."""
    counts: dict[str, int] = {}
    for rows in runs.values():
        stamp = rows[-1].get("config_stamp")
        label = stamp if isinstance(stamp, str) and stamp else UNSTAMPED
        counts[label] = counts.get(label, 0) + 1
    listing = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    if len(counts) > 1:
        return f"**Warning:** runs from {len(counts)} different configs/code versions are mixed: {listing}"
    if UNSTAMPED in counts:
        return ("**Warning:** no run carries a config stamp (they predate stamping), so the config and code that "
                f"produced them cannot be checked: {listing}")
    return None


def run_complete(rows: list[dict], agent_steps: int) -> bool:
    """True if the last row is the final checkpoint (`step == agent_steps`)."""
    return bool(rows) and rows[-1].get("step") == agent_steps


def _complete(runs, agent_steps: int) -> dict[Run, list[dict]]:
    return {r: rows for r, rows in runs.items() if run_complete(rows, agent_steps)}


def _final_scores(runs, task: str, dataset: str, arm: str, agent_steps: int) -> list[float]:
    """The final-checkpoint `score` of each complete seed of (task, dataset, arm) with a finite score, seed order."""
    out = []
    for seed in sweep.SEEDS:
        rows = runs.get(Run(task, dataset, arm, seed))
        if rows is not None and run_complete(rows, agent_steps) and _ok(rows[-1].get("score")):
            out.append(float(rows[-1]["score"]))
    return out


def _mean_std(vals: list[float], nd: int = 1) -> str:
    """`m ± s (n=k)` (sample std), `m (n=1)` for one value, `—` for none."""
    if not vals:
        return DASH
    if len(vals) == 1:
        return f"{vals[0]:.{nd}f} (n=1)"
    return f"{np.mean(vals):.{nd}f} ± {np.std(vals, ddof=1):.{nd}f} (n={len(vals)})"


def _mean(vals: list[float]) -> float:
    return float(np.mean(vals)) if vals else float("nan")


def _row_mean(runs, key: str) -> float:
    """Mean of the finite `key` values over all rows of `runs` (a list of row lists)."""
    return _mean([r[key] for rows in runs for r in rows if _ok(r.get(key))])


# --------------------------------------------------------------------------- main table
class SettingRow(NamedTuple):
    setting: tuple[str, str]
    ours: list[float]          # final scores of the complete seeds (fewer than N_SEEDS: incomplete)
    base: list[float]
    best: float                # best published value
    best_method: str           # the column attaining it
    beats_base: bool           # False whenever the setting is incomplete
    ge_best: bool              # False whenever the setting is incomplete
    complete: bool


def best_published(setting: tuple[str, str]) -> tuple[float, str]:
    """(best value, the method attaining it): the argmax over the non-"best" columns of `PUBLISHED[setting]`."""
    p = PUBLISHED[setting]
    method = max((m for m in p if m != "best"), key=p.__getitem__)
    return p[method], method


def main_rows(runs, agent_steps: int) -> list[SettingRow]:
    """One `SettingRow` per setting of `PUBLISHED`, in table order."""
    rows = []
    for setting in PUBLISHED:
        ours, base = (_final_scores(runs, *setting, arm, agent_steps) for arm in ("ours", "base"))
        best, method = best_published(setting)
        complete = len(ours) >= N_SEEDS and len(base) >= N_SEEDS
        rows.append(SettingRow(setting, ours, base, best, method,
                               complete and returns_win(ours, base), complete and float(np.mean(ours)) >= best,
                               complete))
    return rows


def win_bar(rows: list[SettingRow]) -> str:
    """`≥ best k/6, beats base m/6 (needs ≥ 4 on both): MET` (or `NOT MET`)."""
    n, k, m = len(rows), sum(r.ge_best for r in rows), sum(r.beats_base for r in rows)
    met = k >= WIN_BAR_MIN and m >= WIN_BAR_MIN
    return f"Win bar: ≥ best {k}/{n}, beats base {m}/{n} (needs ≥ {WIN_BAR_MIN} on both): {'MET' if met else 'NOT MET'}"


def _score_cell(vals: list[float]) -> str:
    return _mean_std(vals) if len(vals) >= N_SEEDS else f"incomplete ({len(vals)}/{N_SEEDS})"


def main_table(runs, agent_steps: int) -> list[str]:
    """Markdown lines: a header, one row per setting (`ours`, `base`, best published and its method, `beats base`,
    `≥ best`), a blank line and the `win_bar` line."""
    rows = main_rows(runs, agent_steps)
    lines = ["| setting | ours | base | best published | beats base | ≥ best |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r.setting[0]} / {r.setting[1]} | {_score_cell(r.ours)} | {_score_cell(r.base)} | "
                     f"{r.best:.1f} ({r.best_method}) | {'yes' if r.beats_base else 'no'} | "
                     f"{'yes' if r.ge_best else 'no'} |")
    return lines + ["", win_bar(rows)]


# --------------------------------------------------------------------------- ablation table
def _length_match_error(rows: list[dict]) -> list[float]:
    return [abs(r["agent_matched_mean_len"] - r["agent_target_mean_len"]) for r in rows
            if _ok(r.get("agent_matched_mean_len")) and _ok(r.get("agent_target_mean_len"))]


def ablation_table(runs, agent_steps: int) -> list[str]:
    """Markdown lines, one row per arm of the ablation sweep (and any other arm loaded for the ablation setting,
    e.g. the pilot's `base`) in `sweep.ARM_ORDER`, over complete runs: runs (complete/loaded), final score, final
    `gap`, mean `mean_len`, mean `zero_len_frac`, and the mean length-match error. An ablation arm with no loaded
    run still has its row, `0/0` with empty cells, so a missing arm is visible."""
    task, dataset = sweep.ABLATION_SETTING
    lines = ["| arm | runs complete | score (mean ± std) | final gap | mean_len | zero_len_frac | "
             "\\|matched − target\\| len |", "|---|---|---|---|---|---|---|"]
    ablation_arms = sweep.SWEEPS["ablation"][1]
    for arm in sweep.ARM_ORDER:
        loaded = {r: rows for r, rows in runs.items() if (r.task, r.dataset, r.arm) == (task, dataset, arm)}
        if not loaded and arm not in ablation_arms:
            continue
        done = _complete(loaded, agent_steps)
        rows = list(done.values())
        scores = [float(r[-1]["score"]) for r in rows if _ok(r[-1].get("score"))]
        gaps = [r[-1]["gap"] for r in rows if _ok(r[-1].get("gap"))]
        match = _length_match_error([r for rr in rows for r in rr])
        lines.append(f"| {arm} | {len(done)}/{len(loaded)} | {_mean_std(scores)} | {_f(_mean(gaps))} | "
                     f"{_f(_row_mean(rows, 'mean_len'))} | {_f(_row_mean(rows, 'zero_len_frac'), 3)} | "
                     f"{_f(_mean(match)) if match else DASH} |")
    return lines


# --------------------------------------------------------------------------- diagnostic tables
def group_label(run: Run) -> str:
    return f"{run.arm}/{run.task}/{run.dataset}/{run.seed}"


def _pool(runs, agent_steps: int) -> list[dict]:
    """Every row of every complete run, in run order, each with its run label as `_group` and its
    `(task, dataset)` as `_setting`."""
    return [{**row, "_group": group_label(run), "_setting": (run.task, run.dataset)}
            for run, rows in _complete(runs, agent_steps).items() for row in rows]


def _stats():
    """[(name, keys involved, value of a row)]: each `KEYS` metric, then `NORMALIZED` ones over `v_scale`."""
    stats = [(k, (k, "gap"), lambda r, k=k: r[k]) for k in KEYS]
    return stats + [(f"{k} / v_scale", (k, "v_scale", "gap"), lambda r, k=k: r[k] / r["v_scale"])
                    for k in NORMALIZED]


def _usable(pool, keys):
    """(rows with every `keys` value finite (and `v_scale` > 0), number dropped), counting `_complete_rows`'s
    drops plus the rows with a non-positive `v_scale`."""
    kept, _ = _complete_rows(pool, keys)
    if "v_scale" in keys:
        kept = [r for r in kept if r["v_scale"] > 0]
    return kept, len(pool) - len(kept)


def _enough(kept) -> bool:
    return len(kept) >= MIN_ROWS and len({r["_group"] for r in kept}) >= 2


def _corr_cells(pool, keys, value, n_boot: int, seed: int) -> str:
    """`ρ | CI | rows used | rows dropped` cells for the Spearman correlation of `value(row)` with `gap`."""
    kept, dropped = _usable(pool, keys)
    if not _enough(kept):
        return f"insufficient data | | {len(kept)} | {dropped}"
    rho, lo, hi = spearman_ci_clustered([value(r) for r in kept], [r["gap"] for r in kept],
                                        [r["_group"] for r in kept], n_boot, seed)
    return f"{_f(rho, 3)} | {_ci(lo, hi)} | {len(kept)} | {dropped}"


def _contrast_cells(pool, other: str, n_boot: int, seed: int) -> str:
    keys = ("oracle_bellman_err", other, "gap")
    kept, dropped = _usable(pool, keys)
    if not _enough(kept):
        return f"insufficient data | | {len(kept)} | {dropped}"
    diff, lo, hi = rho_diff_ci_clustered([r[keys[0]] for r in kept], [r[other] for r in kept],
                                         [r["gap"] for r in kept], [r["_group"] for r in kept], n_boot, seed)
    return f"{_f(diff, 3)} | {_ci(lo, hi)} | {len(kept)} | {dropped}"


def diagnostic_tables(runs, agent_steps: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> list[str]:
    """Markdown lines: a preamble, then the `### Pooled`, `### Per setting` and `### Contrasts` tables (see the
    module docstring), over the runs complete at `agent_steps`."""
    pool = _pool(runs, agent_steps)
    n_runs = len({r["_group"] for r in pool})
    pct = int(round(100 * CI_LEVEL))
    head = f"| ρ vs gap | {pct}% CI (run-clustered) | rows used | rows dropped |"
    lines = [f"Pooled {len(pool)} checkpoint rows from {n_runs} complete runs. Rows with a null in any involved "
             "value are dropped per statistic; CIs resample whole runs.", "",
             "### Pooled", "", "| metric " + head, "|---|---|---|---|---|"]
    lines += [f"| {name} | {_corr_cells(pool, keys, value, n_boot, seed)} |" for name, keys, value in _stats()]
    lines += ["", "### Per setting", "", "| setting | metric " + head, "|---|---|---|---|---|---|"]
    for setting in PUBLISHED:
        sub = [r for r in pool if r["_setting"] == setting]
        if len({r["_group"] for r in sub}) < 2:
            continue
        lines += [f"| {setting[0]} / {setting[1]} | {name} | {_corr_cells(sub, keys, value, n_boot, seed)} |"
                  for name, keys, value in _stats()]
    lines += ["", "### Contrasts", "",
              f"| contrast | ρ difference | {pct}% CI (run-clustered) | rows used | rows dropped |",
              "|---|---|---|---|---|"]
    lines += [f"| oracle_bellman_err − {other} | {_contrast_cells(pool, other, n_boot, seed)} |" for other in CONTRASTS]
    lines += ["", "Each contrast is ρ(oracle_bellman_err, gap) − ρ(X, gap), positive when the model-induced Bellman "
              "error tracks the gap better than X. X = oracle_td_residual is the Fujimoto contrast (the critic's "
              "own TD residual)."]
    by_arm = {}
    for r in pool:
        by_arm.setdefault(r["_group"].split("/")[0], []).append(r)
    lines += ["", "### Coverage (exploratory)", ""] + coverage_table(sorted(by_arm.items()))
    return lines


# --------------------------------------------------------------------------- csv + writing
def write_csv(runs, agent_steps: int, path) -> None:
    """One row per checkpoint of every loaded run (complete or not) to `path`: `group` (`arm/task/dataset/seed`),
    the run fields, `complete`, the leading metric columns (`CSV_LEAD`), then every other scalar column the rows
    carry (e.g. `agent_*`), sorted. Nulls and absent values are empty cells."""
    scalar = lambda v: v is None or isinstance(v, (bool, int, float, str))
    extra = sorted({k for rows in runs.values() for r in rows for k, v in r.items() if scalar(v)} - set(CSV_LEAD))
    cols = list(CSV_LEAD) + extra
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for run, rows in runs.items():
            ident = {"group": group_label(run), "arm": run.arm, "task": run.task, "dataset": run.dataset,
                     "seed": run.seed, "complete": run_complete(rows, agent_steps)}
            for r in rows:
                rec = {**r, **ident}
                w.writerow(["" if rec.get(c) is None or not scalar(rec.get(c)) else rec[c] for c in cols])


def write_reports(sweeps, out_root, pilot_root, results_dir, agent_steps: int, n_boot: int = N_BOOT) -> list[Path]:
    """Load the named `sweeps` (runs shared between sweeps are read once) and write `main.md`, `ablation.md`,
    `diagnostic.md` and `diagnostic_rows.csv` into `results_dir` (created if needed). Returns the paths written."""
    runs: dict[Run, list[dict]] = {}
    for name in sweeps:
        runs |= load_sweep(name, out_root, pilot_root, agent_steps)
    results = Path(results_dir)
    results.mkdir(parents=True, exist_ok=True)
    n_done = sum(run_complete(rows, agent_steps) for rows in runs.values())
    status = (f"{len(runs)} runs loaded from sweeps {', '.join(sweeps)}, {n_done} complete "
              f"(final checkpoint step {agent_steps}); incomplete runs are not used.")
    warn = mixed_stamp_warning(runs)
    warn = [warn, ""] if warn else []
    docs = {
        "main.md": ["# Main results", ""] + warn + [status, "",
                    "Final-checkpoint normalized return, mean ± sample std over seeds. `beats base` is the pilot's "
                    "returns rule (mean gap above the pooled std of the six scores); `≥ best` compares the mean with "
                    "the best published score.", ""] + main_table(runs, agent_steps),
        "ablation.md": ["# Ablation: {} / {}".format(*sweep.ABLATION_SETTING), ""] + warn + [status, ""]
                       + ablation_table(runs, agent_steps),
        "diagnostic.md": ["# Diagnostic: error metrics against the overestimation gap", ""] + warn + [status, ""]
                         + diagnostic_tables(runs, agent_steps, n_boot),
    }
    paths = []
    for name, lines in docs.items():
        paths.append(results / name)
        paths[-1].write_text("\n".join(lines) + "\n")
    paths.append(results / "diagnostic_rows.csv")
    write_csv(runs, agent_steps, paths[-1])
    return paths
