"""The pilot: launch the nine runs, then write results/pilot.md with the CONTINUE / MIXED / PIVOT verdict.

    python scripts/pilot.py launch --data-root /data/vd4rl --cache-root /cache [--out-root runs/pilot] \
        [--ledger runs/ledger.csv] [--arms ours ensemble base] [--seeds 0 1 2] [--tiny] [--allow-reserve]
    python scripts/pilot.py report --data-root /data/vd4rl --cache-root /cache [--out-root runs/pilot] \
        [--ledger runs/ledger.csv] [--results results/pilot.md]

`launch` runs arms ours, ensemble, base for seeds 0-2 on cheetah_run / medium, checking the budget before every
run and skipping runs that already finished (so it can be re-run after an interruption). `--arms` / `--seeds`
restrict it to a subset (still run in the order ours, ensemble, base), e.g. `--arms ours --seeds 0` to inspect
one run before fanning out (docs/cloud.md). It exits nonzero if the
budget guard stopped it. `--tiny` uses Config.tiny() and skips the episode-length check (smoke tests only).
`report` only reads files; `--data-root` and `--cache-root` are accepted for symmetry and not used.
"""
import argparse
import sys
from pathlib import Path

from bcwm.config import Config
from bcwm.pipeline.costlog import CostLedger
from bcwm.pipeline import pilot


DEFAULT_OUT_ROOT, DEFAULT_LEDGER = Path("runs/pilot"), Path("runs/ledger.csv")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("launch", "report"):
        p = sub.add_parser(name, help=f"{name} the pilot")
        p.add_argument("--data-root", required=True, type=Path)
        p.add_argument("--cache-root", required=True, type=Path)
        p.add_argument("--out-root", type=Path, default=None, help=f"default {DEFAULT_OUT_ROOT}")
        p.add_argument("--ledger", type=Path, default=None, help=f"default {DEFAULT_LEDGER}")
        p.add_argument("--tiny", action="store_true",
                       help="Config.tiny() (launch: also no episode-length check); needs explicit --out-root/--ledger"
                       if name == "launch" else "expect Config.tiny()'s agent_steps in the metrics files")
        if name == "launch":
            p.add_argument("--allow-reserve", action="store_true", help="let the launch spend the held-back reserve")
            p.add_argument("--arms", nargs="+", choices=pilot.ARMS, default=list(pilot.ARMS),
                           help="arms to run (default: all; always run in the order ours, ensemble, base)")
            p.add_argument("--seeds", nargs="+", type=int, choices=pilot.SEEDS, default=list(pilot.SEEDS),
                           help="seeds to run (default: 0 1 2)")
        else:
            p.add_argument("--results", type=Path, default=Path("results/pilot.md"), help="report output path")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "launch" and args.tiny and (args.out_root is None or args.ledger is None):
        ap.error("launch --tiny would write smoke-test runs and ledger rows into the real pilot paths; "
                 "pass explicit --out-root and --ledger (e.g. a scratch directory)")
    out_root = args.out_root or DEFAULT_OUT_ROOT
    ledger = CostLedger(args.ledger or DEFAULT_LEDGER)
    cfg = Config.tiny() if args.tiny else Config.default()
    if args.cmd == "launch":
        return pilot.launch(cfg, args.data_root, args.cache_root, out_root, ledger, tiny=args.tiny,
                            allow_reserve=args.allow_reserve, arms=tuple(args.arms), seeds=tuple(args.seeds)).exit_code
    try:
        text = pilot.write_report(out_root, ledger, args.results, cfg.agent_steps)
    except (OSError, ValueError) as e:  # missing / torn / incomplete runs, null final scores
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(next(l for l in text.splitlines() if l.startswith("**Verdict:")).strip("*"))
    print(f"wrote {args.results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
