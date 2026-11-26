"""Re-score a finished run's checkpoint rows on the one shared `bcwm.eval.flips` rule, from `metrics.jsonl`
alone -- no rebuild, no simulator, no cached artifacts, no GPU -- and check the views against what the run
recorded.

    python scripts/rescore_flips.py                                   # the g2 defaults below
    python scripts/rescore_flips.py --rows runs/g2/ours-s0/metrics.jsonl \
        [--baseline runs/g2/ours-s0/flips.json | --no-baseline] [--report out.md] [--summary-json out.json] \
        [--rows-out rows.jsonl] [--exclude-steps 25000] [--n-boot 2000] [--baseline-n-boot 2000] [--tol 1e-9]

What "re-score" means here, and what it cannot mean. A metrics row carries the flip *columns*
(`bcwm.eval.flips.FLIP_COLUMNS`: `flip_rate`, `n_flipped`, `n_eval_episodes`, `gap_unflipped`, `flip_source`,
`flip_rule`) and the unflipped error columns, not the per-entry `torso_zz` series the detector reads. The labels
therefore cannot be recomputed from rows; what is re-scored is the set of flip-separated *views*
(`bcwm.pipeline.flip_report.VIEWS`) over those columns. The shared rule is **enforced** rather than re-applied:
every row's `flip_rule` must equal `bcwm.eval.flips.FLIP_RULE` verbatim, else this exits 2 instead of pooling
rows scored under different rules. That is not hypothetical -- `bcwm/eval/flips.py` names another convention
live in this repo (the flip investigation's findings and `sim_absorbing.py`, which call an episode upright iff
median zz > 0.5 over the last 50 entries), and mixing it with this one is exactly the mistake this check exists
to catch. Rescoring rows written under a different rule needs the episodes back, which means a replay:
`scripts/diag_flips.py` without `--from-rows`.

**What a CONSISTENT result does and does not establish.** It does not validate the flip labels. The views are
recomputed from the same stored flip columns by the same seeded code, so the check catches a changed rule, a
changed view definition or a corrupted row -- but *not* an error made when the episodes were first labelled.
Validating that needs the episodes back (`diag_flips.py` without `--from-rows`), and for g2 they are not on
this machine. Nor is every view that agrees worth the same: a view with no rows (`n=0`, `row` and `clustered`
null -- `strat_none` whenever no checkpoint has flip_rate 0) reproduces *the absence of numbers*. The script
labels those "vacuous" and counts only the rest, so the honest summary of g2 is **five substantive views plus
one empty stratum**, never "all six views reproduce".

A consistency check, not a redefinition. `runs/g2/ours-s0/flips.md` is the system of record for g2's flip
numbers: `run_arm` wrote it inline after every checkpoint, already on the canonical rule. This script must
REPRODUCE it. `--baseline` (default: the `flips.json` next to the rows -- the machine-readable twin of that
flips.md, written by the same `flip_summary` call) compares **every** per-view field `flip_report` writes
(`COMPARED`: `n`, `dropped`, `filtered`, `runs`, `row`, `clustered`, `why`, `clustered_why` -- numbers within
`--tol`, reason strings exactly), and prints each view as CONSISTENT or DIFFERS. The bootstraps are seeded
(`flip_report.partial_rho_diff_ci(seed=0)`), so at the baseline's own `--n-boot` (2000, the inline default, or
whatever `--baseline-n-boot` says it was) and with no `--exclude-steps` the match should be exact; with either
changed the numbers are not comparable, so the comparison is skipped and says why.
**Exit 3 = the views differ from the baseline.** That is a finding to report, not something this script resolves:
the recorded numbers stand until someone adjudicates which side is wrong.

Mechanics. The report is `scripts/diag_flips.py --rows-in` -- one tested report path, not a second copy of it.
The rows of every `--rows` file are merged into one jsonl and the keep set's arms / seeds (and the title's task /
dataset) are read off the rows themselves, which is also what makes this work on the g2 layout: g2 is flat,
`runs/g2/<arm>-s<seed>`, while `diag_flips --from-rows` only walks the pilot's `<out-root>/<arm>/s<seed>` tree.
In `--rows-in` mode `diag_flips`' required `--out-root` is used for nothing but that keep set, so this passes the
rows file's own directory. Several `--rows` files pool several runs, which is what the run-clustered CI needs:
with one run it reads n/a (one group cannot be resampled) and only the row bootstrap -- over correlated
checkpoints, so optimistic -- is defined.

Post-hoc and exploratory. The views other than `all` were chosen after the pilot preview's pre-registered
statistic failed; none of them feeds `decide_pilot` or the verdict. Exit 0 = done and consistent (or the
comparison was skipped), 2 = rows missing or not usable under the shared rule, 3 = the views differ.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_flips  # noqa: E402  (sibling script: the report path)

from bcwm.eval.flips import FLIP_COLUMNS, FLIP_RULE  # noqa: E402

ROWS = Path("runs/g2/ours-s0/metrics.jsonl")      # g2 is flat: runs/g2/<arm>-s<seed>/
BASELINE_NAME = "flips.json"                      # written next to metrics.jsonl by run_arm, every checkpoint
BASELINE_N_BOOT = 2000                            # the inline default the baseline was written with
# Every per-view field `flip_report.rho_diff_stats` writes, so no field goes unchecked: `n`/`row`/`clustered`
# are the recorded numbers, `dropped`/`filtered`/`runs` the row accounting (a moved dropped count is one of the
# corruptions this check is advertised as catching, so it is compared rather than assumed), and
# `why`/`clustered_why` the reason strings.
COMPARED = ("n", "dropped", "filtered", "runs", "row", "clustered", "why", "clustered_why")


def read_rows(paths) -> tuple[list[dict], list[str]]:
    """(rows, problems): every row of every `paths` file in order, and one message per unreadable file."""
    rows, problems = [], []
    for p in paths:
        if not Path(p).is_file():
            problems.append(f"no rows file {p}")
            continue
        try:
            new = [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
        except json.JSONDecodeError as e:
            problems.append(f"{p} is not valid jsonl: {e}")
            continue
        if not new:
            problems.append(f"{p} holds no rows")
        rows += new
    return rows, problems


def check_rule(rows) -> list[str]:
    """One message per row that cannot be pooled under the shared rule: missing flip columns, or a `flip_rule`
    that is not `bcwm.eval.flips.FLIP_RULE` (see the module docstring on why that is fatal, not a warning)."""
    problems = []
    for i, r in enumerate(rows):
        where = f"row {i} (step {r.get('step')}, {r.get('arm')}/s{r.get('seed')})"
        missing = [k for k in FLIP_COLUMNS if k not in r]
        if missing:
            problems.append(f"{where} has no {', '.join(missing)}: written before the flip columns existed, "
                            f"so it cannot be re-scored from rows (replay it with scripts/diag_flips.py)")
        elif r["flip_rule"] != FLIP_RULE:
            problems.append(f"{where} was scored under flip_rule {r['flip_rule']!r}, this code's rule is "
                            f"{FLIP_RULE!r}; re-score it from its episodes (scripts/diag_flips.py without "
                            f"--from-rows) rather than pooling two rules")
    return problems


def row_totals(rows) -> str:
    """The flip totals of `rows`, the line to cross-check against flips.md's own "Flipped episodes: N of M"."""
    flipped = sum(r.get("n_flipped") or 0 for r in rows)
    evaluated = sum(r.get("n_eval_episodes") or 0 for r in rows)
    sources = sorted({r.get("flip_source") for r in rows if r.get("flip_source")})
    runs = sorted({f"{r.get('arm')}/s{r.get('seed')}" for r in rows})
    return (f"{len(rows)} rows from {len(runs)} runs ({', '.join(runs)}); flipped episodes: {flipped} of "
            f"{evaluated}; flip signal: {'/'.join(sources)}; rule: {FLIP_RULE}")


def _one(rows, field):
    """The single distinct non-null value of `field` over `rows`, or None when absent or not unique."""
    vals = {r[field] for r in rows if r.get(field) is not None}
    return vals.pop() if len(vals) == 1 else None


def is_vacuous(view: dict) -> bool:
    """True when `view` holds no statistic to compare: no rows kept and no interval under either bootstrap.
    Reproducing such a view reproduces the ABSENCE of numbers, which is not evidence of agreement -- `strat_none`
    on a run with no flip-free checkpoint is the live example, and it must not be counted as a substantive
    view (see the module docstring)."""
    return not view.get("n") and view.get("row") is None and view.get("clustered") is None


def compare_views(new: dict, old: dict, tol: float) -> tuple[list[str], bool, int]:
    """(lines, differs, substantive): per view, whether `new` reproduces the baseline `old` within `tol`, and
    how many views that agreed actually carried a statistic. Both are the `views` mapping of a `--summary-json`
    file (`flip_report.summary_to_json`). Every field in `COMPARED` is checked, numbers within `tol` and
    strings exactly."""
    lines, differs, substantive = [], False, 0

    def same(a, b):
        if a is None or b is None:
            return a is None and b is None
        if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
            return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b)
                    and all(same(x, y) for x, y in zip(a, b)))
        if isinstance(a, str) or isinstance(b, str):
            return a == b                      # reason strings: exact, no tolerance to apply
        return abs(float(a) - float(b)) <= tol

    for name in sorted(set(new) | set(old)):
        if name not in new or name not in old:
            lines.append(f"  {name:<11} DIFFERS   only in {'the rescore' if name in new else 'the baseline'}")
            differs = True
            continue
        bad = [f for f in COMPARED if not same(new[name].get(f), old[name].get(f))]
        if bad:
            lines.append(f"  {name:<11} DIFFERS   " + "; ".join(
                f"{f}: rescore {new[name].get(f)!r} vs recorded {old[name].get(f)!r}" for f in bad))
            differs = True
        elif is_vacuous(new[name]):
            lines.append(f"  {name:<11} CONSISTENT (vacuous: empty stratum, n=0, no statistic to compare -- "
                         f"reproducing it is not evidence)")
        else:
            substantive += 1
            lines.append(f"  {name:<11} CONSISTENT {new[name].get('row')!r} (n={new[name].get('n')})")
    return lines, differs, substantive


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", nargs="+", type=Path, default=[ROWS],
                    help=f"metrics.jsonl of each run to pool (default {ROWS})")
    ap.add_argument("--baseline", type=Path,
                    help=f"the run's recorded views (default: {BASELINE_NAME} beside the first --rows file)")
    ap.add_argument("--no-baseline", action="store_true", help="skip the consistency check against the run")
    ap.add_argument("--report", type=Path, help="write the markdown report here (it is printed either way)")
    ap.add_argument("--summary-json", type=Path, help="write every view's (diff, lo, hi) here")
    ap.add_argument("--rows-out", type=Path, help="write the merged rows here (jsonl)")
    ap.add_argument("--exclude-steps", type=int, nargs="+", default=[], help="drop these steps from the report")
    ap.add_argument("--n-boot", type=int, default=BASELINE_N_BOOT)
    ap.add_argument("--baseline-n-boot", type=int, default=BASELINE_N_BOOT,
                    help="the --n-boot the baseline was written with (default %(default)s, run_arm's inline "
                         "default); the comparison is skipped unless --n-boot matches it")
    ap.add_argument("--tol", type=float, default=1e-9, help="absolute tolerance of the baseline comparison")
    args = ap.parse_args(argv)
    if args.baseline is not None and args.no_baseline:
        ap.error("--baseline and --no-baseline are exclusive")

    rows, problems = read_rows(args.rows)
    problems += check_rule(rows) if rows else []
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 2
    print(f"[rescore_flips] {row_totals(rows)}")

    with tempfile.TemporaryDirectory() as tmp:
        merged = Path(args.rows_out) if args.rows_out else Path(tmp) / "rows.jsonl"
        merged.parent.mkdir(parents=True, exist_ok=True)
        merged.write_text("".join(json.dumps(r) + "\n" for r in rows))
        summary_json = Path(args.summary_json) if args.summary_json else Path(tmp) / "views.json"
        # --out-root is required by diag_flips but unused in --rows-in mode: there it only builds the (arm,
        # seed) keep set, which the two flags below supply from the rows. So this value is a placeholder, not a
        # layout claim -- g2's rows live in a flat runs/g2/<arm>-s<seed>, which is not an --out-root at all.
        inner = ["--out-root", str(Path(args.rows[0]).resolve().parent), "--rows-in", str(merged),
                 "--arms", *sorted({str(r.get("arm")) for r in rows}),
                 "--seeds", *sorted({str(r.get("seed")) for r in rows}),
                 "--n-boot", str(args.n_boot), "--summary-json", str(summary_json)]
        for field in ("task", "dataset"):                 # only for the report title; absent in synthetic rows
            if (v := _one(rows, field)) is not None:
                inner += [f"--{field}", str(v)]
        if args.exclude_steps:
            inner += ["--exclude-steps", *(str(s) for s in args.exclude_steps)]
        if args.report is not None:
            inner += ["--report", str(args.report)]
        code = diag_flips.main(inner)
        if code != 0:
            return code
        views = json.loads(summary_json.read_text())["views"]

    baseline = args.baseline or Path(args.rows[0]).parent / BASELINE_NAME
    if args.no_baseline:
        print("[rescore_flips] baseline comparison skipped (--no-baseline)")
        return 0
    if not baseline.is_file():
        print(f"[rescore_flips] baseline comparison skipped: no {baseline} to compare against")
        return 0
    if args.exclude_steps or args.n_boot != args.baseline_n_boot:
        print(f"[rescore_flips] baseline comparison skipped: {baseline} was written over all steps at "
              f"--n-boot {args.baseline_n_boot}, this run excluded {sorted(args.exclude_steps)} at "
              f"--n-boot {args.n_boot}")
        return 0
    old = json.loads(baseline.read_text())["views"]
    lines, differs, substantive = compare_views(views, old, args.tol)
    print(f"[rescore_flips] against {baseline} (the run's own recorded views, abs tol {args.tol:g}, every field "
          f"of {', '.join(COMPARED)}):")
    print("\n".join(lines))
    if differs:
        print("[rescore_flips] the re-score does NOT reproduce the recorded views. The recorded numbers are "
              "the system of record: report this rather than overwriting them.", file=sys.stderr)
        return 3
    vacuous = len(lines) - substantive
    print(f"[rescore_flips] {substantive} substantive view(s) reproduce the run's recorded numbers"
          + (f", plus {vacuous} empty stratum/strata that carry no statistic" if vacuous else ""))
    print("[rescore_flips] what this does NOT establish: the labels themselves. The views are recomputed from "
          "the same stored flip columns by the same seeded code, so this catches a changed rule, a changed view "
          "definition or a corrupted row -- not an error made when the episodes were first labelled, which "
          "would need the episodes back (scripts/diag_flips.py without --from-rows).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
