"""The pilot: launch the nine runs, then write results/pilot.md with the CONTINUE / MIXED / PIVOT verdict.

    python scripts/pilot.py launch --data-root /data/vd4rl --cache-root /cache [--out-root runs/pilot] \
        [--ledger runs/ledger.csv] [--tiny] [--allow-reserve]
    python scripts/pilot.py report --data-root /data/vd4rl --cache-root /cache [--out-root runs/pilot] \
        [--ledger runs/ledger.csv] [--results results/pilot.md]

`launch` runs arms ours, ensemble, base for seeds 0-2 on cheetah_run / medium, checking the budget before every
run and skipping runs that already finished (so it can be re-run after an interruption). It exits nonzero if the
budget guard stopped it. `--tiny` uses Config.tiny() and skips the episode-length check (smoke tests only).
`report` only reads files; `--data-root` and `--cache-root` are accepted for symmetry and not used.
"""
import argparse
import sys
from pathlib import Path

from bcwm.config import Config
from bcwm.pipeline.costlog import CostLedger
from bcwm.pipeline import pilot


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("launch", "report"):
        p = sub.add_parser(name, help=f"{name} the pilot")
        p.add_argument("--data-root", required=True, type=Path)
        p.add_argument("--cache-root", required=True, type=Path)
        p.add_argument("--out-root", type=Path, default=Path("runs/pilot"))
        p.add_argument("--ledger", type=Path, default=Path("runs/ledger.csv"))
        if name == "launch":
            p.add_argument("--tiny", action="store_true", help="Config.tiny() and no episode-length check")
            p.add_argument("--allow-reserve", action="store_true", help="let the launch spend the held-back reserve")
        else:
            p.add_argument("--results", type=Path, default=Path("results/pilot.md"), help="report output path")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    ledger = CostLedger(args.ledger)
    if args.cmd == "launch":
        cfg = Config.tiny() if args.tiny else Config.default()
        return pilot.launch(cfg, args.data_root, args.cache_root, args.out_root, ledger,
                            tiny=args.tiny, allow_reserve=args.allow_reserve).exit_code
    text = pilot.write_report(args.out_root, ledger, args.results)
    print(next(l for l in text.splitlines() if l.startswith("**Verdict:")).strip("*"))
    print(f"wrote {args.results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
