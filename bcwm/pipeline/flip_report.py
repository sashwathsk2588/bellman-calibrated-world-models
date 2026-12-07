"""The diagnostic re-tested with flipped episodes separated: a markdown report over pooled checkpoint rows.

Two clearly separated parts:
  PRE-REGISTERED (spec 5.4/5.5, unchanged)  rho(oracle_bellman_err, gap) - rho(oracle_latent_err, gap) with the
      row bootstrap `rho_diff_ci` and the `diag_win` rule of `bcwm.pipeline.pilot` (exactly what
      `decide_pilot` consumes), plus the run-clustered CI (`rho_diff_ci_clustered`) alongside.
  POST-HOC (not pre-registered; exploratory, added after the pilot preview failed). The same Bellman-minus-latent
  rank-correlation difference in separated views (`VIEWS`, computed by `flip_summary`):
      all          the pre-registered statistic again, as the reference row of the table;
      unflipped    x = `oracle_*_err_unflipped` (errors on unflipped eval episodes only,
                   `bcwm.eval.diagnostic.UNFLIPPED_KEYS`), y = `gap_unflipped`: flips removed from both sides;
      covariate    partial Spearman rho(x, gap | flip_rate) for each x, i.e. flip rate as a covariate;
      strat_none   stratified: the pre-registered statistic on rows with flip_rate == 0 only;
      strat_some   stratified: the same on rows with flip_rate > 0;
      gap_only     all-episode `oracle_*` against `gap_unflipped` (flips removed from y only; diagnostic).
  plus rho of each diagnostic metric (and of `gap`) against `flip_rate` and against `gap_unflipped`.
`latent_err` is the world model's `feat`-space error throughout (R14 keeps it as the pre-registered baseline).
Each view gives a row-bootstrap CI (the `decide_pilot` one) and a run-clustered CI; neither is a verdict.
The motivation: cheetah flips collapse an episode's return, so the per-checkpoint mean gap largely measures
the flip rate (see `bcwm.eval.flips`). Every statistic drops rows with a null in any involved value and reports
the count; fewer than `MIN_ROWS` rows -> "insufficient data". Clusters are runs, labelled `arm/s<seed>`
by `run_cluster_labels` -- strings, never tuples (see that function: tuple labels silently void every
clustered CI).
Nothing here feeds the pilot verdict.

Partial Spearman. rho(x, y | z) = (r_xy - r_xz r_yz) / sqrt((1 - r_xz^2)(1 - r_yz^2)) on the ranks, which equals
the Pearson correlation of the rank residuals after regressing rank(x) and rank(y) on rank(z). A constant z
(e.g. a resample with no flips) leaves nothing to control for, so it falls back to the plain rho; |r_xz| or
|r_yz| = 1 gives NaN (dropped from the bootstrap like a constant variable).
"""
import math

import numpy as np

from bcwm.eval.diagnostic import (CI_LEVEL, KEYS, UNFLIPPED_KEYS, _as_samples, _cluster_draws, _cluster_rows,
                                  _percentile_ci, _rank_corr, rho_diff_ci, rho_diff_ci_clustered,
                                  spearman_ci_clustered)

MIN_ROWS = 3
DIAG_DIFF_MIN = 0.2      # mirrors bcwm.pipeline.pilot.DIAG_DIFF_MIN (kept local: pilot imports this module)
PAIR = ("oracle_bellman_err", "oracle_latent_err")
PAIR_UNFLIPPED = UNFLIPPED_KEYS


def _ok(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _no_flips(r) -> bool:
    return _ok(r.get("flip_rate")) and r["flip_rate"] == 0


def _some_flips(r) -> bool:
    return _ok(r.get("flip_rate")) and r["flip_rate"] > 0


# name -> (label, x pair, outcome, covariate, row filter)
VIEWS = {
    "all": ("all rows (pre-registered statistic)", PAIR, "gap", None, None),
    "unflipped": ("unflipped episodes only (x and y)", PAIR_UNFLIPPED, "gap_unflipped", None, None),
    "covariate": ("flip_rate as covariate (partial ρ | flip_rate)", PAIR, "gap", "flip_rate", None),
    "strat_none": ("stratum: rows with flip_rate = 0", PAIR, "gap", None, _no_flips),
    "strat_some": ("stratum: rows with flip_rate > 0 (still flip-confounded)", PAIR, "gap", None, _some_flips),
    "gap_only": ("all-episode x vs gap_unflipped (y only)", PAIR, "gap_unflipped", None, None),
}


def _kept(rows, keys):
    kept = [r for r in rows if all(_ok(r.get(k)) for k in keys)]
    return kept, len(rows) - len(kept)


def _f(x, nd=3) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{x:.{nd}f}"


def _ci(t) -> str:
    return f"[{_f(t[1])}, {_f(t[2])}]"


def _md_cell(s) -> str:
    """Free text as a markdown table cell: `|` is the column separator, so escape it. An unescaped pipe in a
    label (`VIEWS["covariate"]` carries one) opens an extra cell and the row outruns its header."""
    return str(s).replace("|", r"\|")


def run_cluster_labels(rows) -> list[str]:
    """The cluster label of each row: its run identity, `arm/s<seed>`, one per row and in row order.

    This is the seam every clustered CI in this module is built on, so it is public and pinned by test
    `test_clustered_ci_groups_rows_by_run_identity`. The labels are **strings on purpose**: `_cluster_rows`
    flattens with `np.asarray(groups, dtype=object).reshape(-1)`, so tuple labels like `(arm, seed)` would
    split into twice as many scalars and raise `ValueError` — which `_safe` swallows into `clustered = None`,
    silently turning every clustered CI into `n/a` instead of crashing. Keep them strings."""
    return [f"{r.get('arm')}/s{r.get('seed')}" for r in rows]


def _n_groups(rows) -> int:
    return len(set(run_cluster_labels(rows)))


def _safe(fn, *args):
    """(fn(*args), None), or (None, the message) if it raises ValueError (fewer than 2 runs, ...); the report
    prints the message, so a failure is never shown as a bare n/a."""
    try:
        return fn(*args), None
    except ValueError as e:
        return None, str(e)


# --------------------------------------------------------------------------- partial rank correlation
def partial_rank_corr(x, y, z) -> float:
    """Partial Spearman rho(x, y | z) (see the module docstring)."""
    x, y, z = (np.asarray(a, np.float64) for a in (x, y, z))
    if np.ptp(z) == 0:
        return _rank_corr(x, y)
    rxy, rxz, ryz = _rank_corr(x, y), _rank_corr(x, z), _rank_corr(y, z)
    if not all(math.isfinite(v) for v in (rxy, rxz, ryz)):
        return float("nan")
    den = math.sqrt(max((1.0 - rxz ** 2) * (1.0 - ryz ** 2), 0.0))
    if den < 1e-12:
        return float("nan")
    return float((rxy - rxz * ryz) / den)


def partial_rho_diff_ci(x1, x2, y, z, groups=None, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(diff, lo, hi) for rho(x1, y | z) - rho(x2, y | z): a paired percentile bootstrap at `CI_LEVEL`, over rows
    (`groups` None, as `rho_diff_ci`) or over whole runs (as `rho_diff_ci_clustered`)."""
    x1, x2, y, z = _as_samples(x1, x2, y, z)
    rng = np.random.default_rng(seed)
    clusters = None if groups is None else _cluster_rows(groups, y.size)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, y.size, y.size) if clusters is None else _cluster_draws(rng, clusters)
        draws[b] = partial_rank_corr(x1[idx], y[idx], z[idx]) - partial_rank_corr(x2[idx], y[idx], z[idx])
    return (partial_rank_corr(x1, y, z) - partial_rank_corr(x2, y, z), *_percentile_ci(draws))


# --------------------------------------------------------------------------- statistics
def rho_diff_stats(rows, outcome: str, n_boot: int = 2000, x=PAIR, covariate: str | None = None,
                   where=None) -> dict:
    """rho(x[0], outcome) - rho(x[1], outcome) (partial on `covariate` if given) on the rows passing `where`
    with every involved value finite: `row` (row bootstrap) and `clustered` (run bootstrap; None with fewer than
    2 runs), each (diff, lo, hi) or None. With the defaults it is the pre-registered statistic."""
    pool = [r for r in rows if where is None or where(r)]
    keys = (*x, outcome) + ((covariate,) if covariate else ())
    kept, dropped = _kept(pool, keys)
    out = {"n": len(kept), "dropped": dropped, "filtered": len(rows) - len(pool), "runs": _n_groups(kept),
           "row": None, "clustered": None, "why": "too few rows", "clustered_why": "too few rows"}
    if len(kept) < MIN_ROWS:
        return out
    cols = [[r[k] for r in kept] for k in keys]
    if covariate is None:
        out["row"], out["why"] = _safe(rho_diff_ci, *cols, n_boot)
        out["clustered"], out["clustered_why"] = _safe(rho_diff_ci_clustered, *cols, run_cluster_labels(kept), n_boot)
    else:
        out["row"], out["why"] = _safe(partial_rho_diff_ci, *cols, None, n_boot)
        out["clustered"], out["clustered_why"] = _safe(partial_rho_diff_ci, *cols, run_cluster_labels(kept), n_boot)
    return out


def flip_summary(rows, n_boot: int = 2000) -> dict:
    """{view name: `rho_diff_stats`} for every view in `VIEWS` (machine-readable secondary outputs)."""
    return {name: rho_diff_stats(rows, y, n_boot, x=x, covariate=z, where=w)
            for name, (_, x, y, z, w) in VIEWS.items()}


def summary_to_json(x):
    """A `flip_summary` (or any nested value) as strict JSON: tuples -> lists, non-finite floats -> None."""
    if isinstance(x, dict):
        return {k: summary_to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [summary_to_json(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def corr_stats(rows, x: str, y: str, n_boot: int = 2000) -> dict:
    """Spearman rho(x, y) with its run-clustered CI (or None), on rows where both are finite."""
    kept, dropped = _kept(rows, (x, y))
    out = {"n": len(kept), "dropped": dropped, "clustered": None, "clustered_why": "too few rows"}
    if len(kept) >= MIN_ROWS:
        out["clustered"], out["clustered_why"] = _safe(spearman_ci_clustered, [r[x] for r in kept],
                                                       [r[y] for r in kept], run_cluster_labels(kept), n_boot)
    return out


# --------------------------------------------------------------------------- report
def _diff_line(label: str, s: dict) -> str:
    if s["row"] is None:
        return f"- {label}: insufficient data ({s['why']}; {s['n']} rows used, {s['dropped']} dropped)"
    d = s["row"]
    clu = f"run-clustered CI {_ci(s['clustered'])}" if s["clustered"] else f"run-clustered CI n/a ({s['clustered_why']})"
    return (f"- {label}: {_f(d[0])}, row-bootstrap CI {_ci(d)}, {clu} "
            f"({s['n']} rows from {s['runs']} runs used, {s['dropped']} dropped)")


def _view_row(label: str, s: dict) -> str:
    if s["row"] is None:
        return f"| {_md_cell(label)} | insufficient data ({_md_cell(s['why'])}) | | | {s['n']} / {s['runs']} |"
    clu = _ci(s["clustered"]) if s["clustered"] else f"n/a ({_md_cell(s['clustered_why'])})"
    return f"| {_md_cell(label)} | {_f(s['row'][0])} | {_ci(s['row'])} | {clu} | {s['n']} / {s['runs']} |"


def _corr_cell(s: dict) -> str:
    c = s["clustered"]
    return f"insufficient data ({_md_cell(s['clustered_why'])})" if c is None else f"{_f(c[0])} {_ci(c)}"


def build_flip_report(rows: list[dict], n_boot: int = 2000, title: str = "Diagnostic with flips separated",
                      include_preregistered: bool = True, summary: dict | None = None) -> str:
    """The markdown report (see the module docstring) over pooled checkpoint `rows`. With
    `include_preregistered=False` only the post-hoc part is rendered (the pilot report already states the
    pre-registered statistic). `summary` is a precomputed `flip_summary(rows, n_boot)` (saves recomputing)."""
    pct = int(round(100 * CI_LEVEL))
    with_flips = [r for r in rows if _ok(r.get("flip_rate"))]
    L = [f"## {title}", "",
         f"{len(rows)} checkpoint rows from {_n_groups(rows)} runs; {len(with_flips)} carry flip columns. "
         f"All CIs are {pct}% percentile bootstrap; clusters are runs (arm, seed).", ""]
    if include_preregistered:
        pre = rho_diff_stats(rows, "gap", n_boot)
        win = pre["row"] is not None and pre["row"][0] > DIAG_DIFF_MIN and pre["row"][1] > 0
        L += ["### PRE-REGISTERED (spec 5.4/5.5, unchanged)", "",
              _diff_line("ρ(oracle_bellman_err, gap) − ρ(oracle_latent_err, gap)", pre),
              f"- diag_win (row-bootstrap CI; needs diff > {DIAG_DIFF_MIN} and lower end > 0): {win}", ""]
    L += ["### POST-HOC (not pre-registered; exploratory)", ""]
    if not with_flips:
        return "\n".join(L + ["No row has flip columns (rows written before `bcwm.eval.flips`); nothing to report.",
                              ""])
    flipped = sum(r["n_flipped"] for r in with_flips if _ok(r.get("n_flipped")))
    total = sum(r["n_eval_episodes"] for r in with_flips if _ok(r.get("n_eval_episodes")))
    sources = sorted({str(r.get("flip_source")) for r in with_flips})
    rules = sorted({str(r.get("flip_rule")) for r in with_flips})
    L += [f"Flipped episodes: {flipped} of {total}; flip signal: {', '.join(sources)}; rule: {'; '.join(rules)}.", "",
          "| arm | rows | mean flip_rate |", "|---|---|---|"]
    for a in sorted({r.get("arm") for r in with_flips}, key=str):
        fr = [r["flip_rate"] for r in with_flips if r.get("arm") == a]
        L.append(f"| {a} | {len(fr)} | {_f(sum(fr) / len(fr))} |")
    summary = flip_summary(rows, n_boot) if summary is None else summary
    L += ["", "ρ(Bellman error, ·) − ρ(latent error, ·), flips separated several ways:", "",
          "| view | diff | row-bootstrap CI (as decide_pilot) | run-clustered CI | rows / runs |",
          "|---|---|---|---|---|"]
    L += [_view_row(VIEWS[name][0], s) for name, s in summary.items()]
    L += ["", "Reading the table:",
          "- Row-bootstrap CI: resamples checkpoints; it is what `decide_pilot` consumes. Run-clustered CI: resamples "
          "whole runs, the honest one given autocorrelated checkpoints within a run (undefined with a single run).",
          "- The strata views are the less model-dependent read; the partial-ρ view assumes a rank-linear flip effect "
          "on a discrete flip_rate with many ties at 0.",
          "- The unflipped view drops whole flipped episodes, including their upright prefix, which holds the "
          "entry-into-flip states where a Bellman error would most plausibly predict failure: a selection on the "
          "outcome that may understate the Bellman side.",
          "", f"| metric | ρ vs flip_rate [{pct}% run-clustered CI] | rows | ρ vs gap_unflipped [{pct}% run-clustered CI]"
          " | rows |", "|---|---|---|---|---|"]
    for k in (*KEYS, *UNFLIPPED_KEYS, "gap"):
        a, b = corr_stats(rows, k, "flip_rate", n_boot), corr_stats(rows, k, "gap_unflipped", n_boot)
        L.append(f"| {k} | {_corr_cell(a)} | {a['n']} | {_corr_cell(b)} | {b['n']} |")
    L += ["", "Post-hoc statistics were chosen after the pre-registered one failed: read them as hypotheses for "
          "the next run, not as a verdict.", ""]
    return "\n".join(L)
