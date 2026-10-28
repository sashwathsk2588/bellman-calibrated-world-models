"""Run Phases 0-3 for one arm / setting / seed and print the RunSummary as JSON.

    python scripts/run_arm.py --arm ours --task cheetah_run --dataset medium --seed 0 \
        --data-root /data/vd4rl --cache-root /cache --out runs/ours-s0 [--ledger runs/ledger.csv] [--tiny]

`--tiny` uses Config.tiny() and skips the episode-length check (for smoke tests on synthetic data).

`--override FIELD=VALUE` (repeatable) edits the Config before the run, to recover a run that ran out of
GPU memory at the default sizes:

    python scripts/run_arm.py ... --override wm_batch=8 --override batch_real=128

The overridden fields are hashed into the phase cache keys, so an overridden run builds **new** artifacts
and its score is not comparable with runs at the default sizes. Keep such runs out of the pilot's output
root by giving them their own `--out`.
"""
import argparse
import json
import logging
from pathlib import Path

from bcwm.agent.td3bc import ARMS
from bcwm.config import Config, apply_overrides, parse_overrides
from bcwm.data.vd4rl import _AUTO
from bcwm.pipeline.costlog import CostLedger
from bcwm.pipeline.run import run_arm, summary_dict


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--task", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--cache-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ledger", type=Path, default=None, help="CSV cost ledger to append phase GPU-hours to")
    ap.add_argument("--tiny", action="store_true", help="Config.tiny() and no episode-length check")
    ap.add_argument("--override", action="append", default=[], metavar="FIELD=VALUE",
                    help="edit a Config field before the run (repeatable); changes the phase cache keys")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    cfg = Config.tiny() if args.tiny else Config.default()
    if args.override:
        overrides = parse_overrides(args.override)
        cfg = apply_overrides(cfg, overrides)
        logging.getLogger(__name__).warning(
            "config overridden (%s): new cache keys, so this run is NOT comparable with default-size runs",
            ", ".join(f"{k}={v}" for k, v in sorted(overrides.items())))
    summary = run_arm(cfg, args.arm, args.task, args.dataset, args.seed, args.data_root, args.cache_root, args.out,
                      expected_len=None if args.tiny else _AUTO,
                      ledger=CostLedger(args.ledger) if args.ledger else None)
    print(json.dumps(summary_dict(summary), indent=2))


if __name__ == "__main__":
    main()
