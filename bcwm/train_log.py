"""Training diagnostics for the Phase 0 / Phase 1 / ensemble loops.

Every `LOG_EVERY` steps, and at the last step (so a tiny run with fewer steps still logs once), a loop
calls `log_metrics`: the step's metrics are fetched to host floats, appended as one JSON line to an
optional log file, and a non-finite value raises `FloatingPointError` (after the row is written, so the
log shows what diverged). `bcwm.pipeline.run` places the log next to the cached artifact.

`jsonable_row` is the strict-JSON row form shared with the Phase 3 metrics file.
"""
import json
from pathlib import Path

import jax
import numpy as np

LOG_EVERY = 1000


def should_log(step: int, total: int, every: int | None = None) -> bool:
    """True when `step` (1-based count of steps done) is a multiple of `every` (default LOG_EVERY) or
    the last step."""
    every = LOG_EVERY if every is None else every
    return step % every == 0 or step == total


def jsonable_row(row: dict) -> dict:
    """Strict-JSON copy of `row`: NumPy scalars become Python ones, NaN / +-inf / None become null, and
    the keys whose value was NaN or +-inf are listed under `nonfinite`."""
    out, nonfinite = {}, []
    for k, v in row.items():
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, float) and not np.isfinite(v):
            nonfinite.append(k)
            v = None
        out[k] = v
    out["nonfinite"] = nonfinite
    return out


def log_metrics(path, phase: str, step: int, metrics: dict) -> dict:
    """Fetch `metrics` (scalars, device or host) as floats, append `{phase, step, **metrics}` to `path`
    (JSONL; skipped when `path` is None), and raise FloatingPointError if any value is NaN or +-inf.
    Returns the host floats."""
    host = {k: float(v) for k, v in jax.device_get(metrics).items()}
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        row = jsonable_row({"phase": phase, "step": step, **host})
        with open(path, "a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    bad = sorted(k for k, v in host.items() if not np.isfinite(v))
    if bad:
        raise FloatingPointError(f"{phase} training diverged at step {step}: non-finite {bad} in {host}")
    return host
