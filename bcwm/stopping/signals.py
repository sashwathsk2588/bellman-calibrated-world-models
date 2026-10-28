"""Stop signals for truncating imagined rollouts, and matching their thresholds on mean length.

A `StopSignal` maps a (latent, action, step) to a score where higher means less trustworthy; a
rollout is cut when the score exceeds a threshold. The ablation compares four of them at matched
average rollout length, so `match_threshold` finds the threshold that gives a target mean length.
"""
from typing import Any, Callable, Literal, Optional

import flax.struct
import jax.numpy as jnp
import numpy as np

from bcwm.calib.estimator import ConformalCalibrator, HeadParams, predict_error
from bcwm.stopping.ensemble import EnsParams, ens_disagreement

Kind = Literal["calibrated_bellman", "calibrated_pixel", "raw_bellman", "ensemble", "fixed", "horizon"]

# kind -> the fields it needs; every other field must be left out
_REQUIRED: dict[str, tuple[str, ...]] = {
    "calibrated_bellman": ("head", "calib"),
    "calibrated_pixel": ("head", "calib"),  # same score; the caller passes the pixel head and calibrator
    "raw_bellman": ("head",),
    "ensemble": ("ens",),
    "fixed": (),
    "horizon": (),  # score = step index k; the threshold is the (possibly fractional, per-rollout) horizon
}


@flax.struct.dataclass
class StopSignal:
    """A frozen pytree, so it can be passed into jitted rollouts. `kind` is static (it picks the
    traced branch); `head` / `calib` / `ens` are pytree children, `None` when the kind does not use them."""
    kind: Kind = flax.struct.field(pytree_node=False)
    head: Optional[HeadParams] = None
    calib: Optional[ConformalCalibrator] = None
    ens: Optional[EnsParams] = None

    def __post_init__(self):
        if self.kind not in _REQUIRED:
            raise ValueError(f"unknown stop-signal kind {self.kind!r}; known: {sorted(_REQUIRED)}")
        need = _REQUIRED[self.kind]
        for name in ("head", "calib", "ens"):
            given = getattr(self, name) is not None
            if name in need and not given:
                raise ValueError(f"StopSignal kind {self.kind!r} requires {name!r}")
            if given and name not in need:
                raise ValueError(f"StopSignal kind {self.kind!r} does not use {name!r}; leave it out")

    def score(self, f, a, k):
        """f32 [B]; higher = less trustworthy. `k` is the 1-based imagination step (int or int array,
        1..H_max); the `ensemble` and `fixed` kinds ignore it and `horizon` returns it. jit-safe."""
        if self.kind in ("calibrated_bellman", "calibrated_pixel"):
            return self.calib.upper(predict_error(self.head, f, a, k), k)
        if self.kind == "raw_bellman":
            return predict_error(self.head, f, a, k)
        if self.kind == "ensemble":
            return ens_disagreement(self.ens, f, a)
        if self.kind == "horizon":  # a rollout passes step k iff k <= threshold
            return jnp.broadcast_to(jnp.asarray(k, jnp.float32), jnp.shape(f)[:-1])
        return jnp.zeros(jnp.shape(f)[:-1], jnp.float32)  # fixed


def match_threshold(rollout_len_fn: Callable[[float], Any], target_mean_len: float,
                    lo: float, hi: float, tol: float = 0.05, max_iter: int = 40) -> float:
    """Bisect for the threshold in [lo, hi] whose mean rollout length is within `tol` of the target.

    `rollout_len_fn(threshold) -> array [B]` is any Python callable (it is not assumed to be jitted).
    Mean length is monotone in the threshold; the direction is read off the two endpoints rather
    than assumed, so the search works whichever way the caller's rule truncates.

    Raises ValueError if the target is not within the range spanned by the endpoint means (checked
    before any bisection, so an unreachable target or a constant signal fails after two calls), or
    if `max_iter` bisection steps do not reach `tol`.
    """
    if not lo < hi:
        raise ValueError(f"need lo < hi, got lo={lo}, hi={hi}")
    if not tol > 0:
        raise ValueError(f"tol must be positive, got {tol}")

    def mean_len(t):
        return float(np.mean(np.asarray(rollout_len_fn(t), np.float64)))

    m_lo, m_hi = mean_len(lo), mean_len(hi)
    if not min(m_lo, m_hi) <= target_mean_len <= max(m_lo, m_hi):
        raise ValueError(f"target mean length {target_mean_len} is outside the range "
                         f"[{min(m_lo, m_hi)}, {max(m_lo, m_hi)}] reachable on thresholds [{lo}, {hi}]")
    for t, m in ((lo, m_lo), (hi, m_hi)):
        if abs(m - target_mean_len) <= tol:
            return float(t)
    increasing = m_hi > m_lo
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        m = mean_len(mid)
        if abs(m - target_mean_len) <= tol:
            return float(mid)
        if (m < target_mean_len) == increasing:
            lo = mid
        else:
            hi = mid
    raise ValueError(f"match_threshold did not converge: no threshold within tol={tol} of target {target_mean_len} "
                     f"after max_iter={max_iter} bisections (final bracket [{lo}, {hi}])")
