"""Named sweeps: print the cost plan, launch the runs, write the reports.

    python scripts/sweep.py plan   --sweep main|ablation|pivot [--out-root runs/sweeps] [--ledger runs/ledger.csv] \
        [--pilot-root runs/pilot] [--tiny]
    python scripts/sweep.py launch --sweep NAME --data-root /data/vd4rl --cache-root /cache [--out-root runs/sweeps] \
        [--ledger runs/ledger.csv] [--pilot-root runs/pilot] [--tiny] [--allow-reserve]
    python scripts/sweep.py report [--sweep NAME ...] [--out-root runs/sweeps] [--pilot-root runs/pilot] \
        [--results-dir results] [--tiny]

`plan` only reads: it prints one row per run (done / todo), the estimated dollars, and the cumulative total
against `budget_usd - reserve_usd`. `launch` runs the sweep in cache-friendly order, checking the budget before
every run and skipping runs that already finished (so it can be re-run after an interruption). Pilot runs
(cheetah_run / medium, arms ours / ensemble / base) that are complete under `--pilot-root` are reused in place.
It exits nonzero if the budget guard stopped it. `--tiny` uses Config.tiny() and skips the episode-length check
(smoke tests only); `launch --tiny` needs explicit `--out-root` and `--ledger` and never reuses the real pilot
runs unless `--pilot-root` is given.
`report` only reads the metrics files: it loads the named sweeps (default: all three; `--sweep` may repeat) and
writes `main.md`, `ablation.md`, `diagnostic.md` and `diagnostic_rows.csv` into `--results-dir`. A run counts as
complete when its last row has `step == agent_steps` (from `--tiny` or the default config); incomplete runs are
shown as such, never used as results. Restricting `--sweep` leaves the tables that need other sweeps' runs incomplete.
"""
import argparse
import sys
from pathlib import Path

from bcwm.config import Config
from bcwm.pipeline import report, sweep
from bcwm.pipeline.costlog import CostLedger

DEFAULT_OUT_ROOT, DEFAULT_LEDGER, DEFAULT_PILOT_ROOT = Path("runs/sweeps"), Path("runs/ledger.csv"), Path("runs/pilot")
DEFAULT_RESULTS_DIR = Path("results")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "launch", "report"):
        p = sub.add_parser(name, help=f"{name} a sweep")
        if name == "report":
            p.add_argument("--sweep", action="append", choices=sorted(sweep.SWEEPS),
                           help="repeatable; default: every sweep")
            p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help=f"default {DEFAULT_RESULTS_DIR}")
        else:
            p.add_argument("--sweep", required=True, choices=sorted(sweep.SWEEPS))
        p.add_argument("--out-root", type=Path, default=None, help=f"default {DEFAULT_OUT_ROOT}")
        p.add_argument("--ledger", type=Path, default=None, help=f"default {DEFAULT_LEDGER}")
        p.add_argument("--pilot-root", type=Path, default=None, help=f"default {DEFAULT_PILOT_ROOT} (none with --tiny)")
        p.add_argument("--tiny", action="store_true",
                       help="Config.tiny() (launch: also no episode-length check); launch needs explicit "
                       "--out-root/--ledger" if name == "launch" else "use Config.tiny()'s agent_steps and budget")
        if name == "launch":
            p.add_argument("--data-root", required=True, type=Path)
            p.add_argument("--cache-root", required=True, type=Path)
            p.add_argument("--allow-reserve", action="store_true", help="let the launch spend the held-back reserve")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "report":
        cfg = Config.tiny() if args.tiny else Config.default()
        pilot_root = args.pilot_root or (None if args.tiny else DEFAULT_PILOT_ROOT)
        for path in report.write_reports(args.sweep or sorted(sweep.SWEEPS), args.out_root or DEFAULT_OUT_ROOT,
                                         pilot_root, args.results_dir, cfg.agent_steps):
            print(f"[report] wrote {path}")
        return 0
    if args.cmd == "launch" and args.tiny and (args.out_root is None or args.ledger is None):
        ap.error("launch --tiny would write smoke-test runs and ledger rows into the real sweep paths; "
                 "pass explicit --out-root and --ledger (e.g. a scratch directory)")
    out_root = args.out_root or DEFAULT_OUT_ROOT
    ledger = CostLedger(args.ledger or DEFAULT_LEDGER)
    pilot_root = args.pilot_root or (None if args.tiny else DEFAULT_PILOT_ROOT)
    cfg = Config.tiny() if args.tiny else Config.default()
    if args.cmd == "plan":
        print(sweep.plan(cfg, args.sweep, out_root, ledger, pilot_root), end="")
        return 0
    return sweep.launch(cfg, args.sweep, args.data_root, args.cache_root, out_root, ledger, pilot_root=pilot_root,
                        tiny=args.tiny, allow_reserve=args.allow_reserve).exit_code


if __name__ == "__main__":
    sys.exit(main())
