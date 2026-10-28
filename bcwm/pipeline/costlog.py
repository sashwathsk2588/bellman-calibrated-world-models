"""GPU-hour / dollar ledger (an append-only CSV) and the budget guard that reads it."""
import csv
from datetime import datetime, timezone
from pathlib import Path

from bcwm.config import Config

COLUMNS = ("timestamp", "run_id", "phase", "gpu_hours", "usd_per_hour", "usd")


class BudgetExceeded(RuntimeError):
    """A launch would spend past the allowed budget."""


class CostLedger:
    def __init__(self, path: Path):
        self.path = Path(path)

    def record(self, run_id: str, phase: str, gpu_hours: float, usd_per_hour: float) -> None:
        """Append one row; `usd = gpu_hours * usd_per_hour`."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.is_file()
        with open(self.path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(COLUMNS)
            w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), run_id, phase,
                        repr(float(gpu_hours)), repr(float(usd_per_hour)), repr(float(gpu_hours) * float(usd_per_hour))])

    def total_usd(self) -> float:
        if not self.path.is_file():
            return 0.0
        with open(self.path, newline="") as f:
            # skip a repeated header row (e.g. two ledgers concatenated)
            return sum(float(row["usd"]) for row in csv.DictReader(f) if row["usd"] != "usd")

    def run_hours(self) -> dict[str, float]:
        """Total GPU-hours per `run_id` (the sum over its phase rows); `{}` if there is no ledger yet."""
        hours: dict[str, float] = {}
        if not self.path.is_file():
            return hours
        with open(self.path, newline="") as f:
            for row in csv.DictReader(f):
                if row["run_id"] != "run_id":   # skip a repeated header row, as `total_usd` does
                    hours[row["run_id"]] = hours.get(row["run_id"], 0.0) + float(row["gpu_hours"])
        return hours

    def check_can_launch(self, est_hours: float, cfg: Config, allow_reserve: bool = False) -> None:
        """Raise `BudgetExceeded` if `total + est_hours * cfg.gpu_usd_per_hour` would exceed
        `budget_usd - reserve_usd`. With `allow_reserve` the reserve may be spent, but never more than
        `budget_usd` in all."""
        limit = cfg.budget_usd if allow_reserve else cfg.budget_usd - cfg.reserve_usd
        total, est = self.total_usd(), est_hours * cfg.gpu_usd_per_hour
        if total + est > limit:
            raise BudgetExceeded(
                f"launch needs ~${est:.2f} ({est_hours:.2f} h at ${cfg.gpu_usd_per_hour}/h) on top of "
                f"${total:.2f} spent; limit is ${limit:.2f}"
                + ("" if allow_reserve else f" (budget ${cfg.budget_usd:.0f} minus ${cfg.reserve_usd:.0f} reserve)"))
