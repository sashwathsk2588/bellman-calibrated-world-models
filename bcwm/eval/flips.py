"""Flip detection on evaluated episodes, and the per-checkpoint flip columns of the metrics row.

Why. In the pilot, cheetah_run returns were bimodal: unflipped episodes scored ~50-52, flipped ones 4-20 with
the cheetah stuck on its back. A flipped episode's realised return collapses while the start-state Q does not,
so the per-checkpoint mean gap mostly measured the flip rate. These columns let the diagnostic be re-tested
with flipped episodes separated (post-hoc; the pre-registered statistic is unchanged, see
`bcwm.pipeline.flip_report`).

Definition (one definition, shared by the run rows, `scripts/diag_flips.py` and the coverage split):
  canonical  `torso_zz` = physics.named.data.xmat['torso', 'zz'], the z-component of the torso's z axis,
             recorded per entry by `bcwm.eval.evaluate` when the env exposes `torso_zz()` (PixelDMC does).
             ~+1 upright, -1 on its back. An episode is FLIPPED iff the median `torso_zz` over its last
             `FLIP_TAIL` entries is < `ZZ_MAX` = 0.3, i.e. it ends stuck on its back OR reared up on its hind
             end with the torso near vertical (rooty ~ -1.5 gives zz ~ +0.07; the stuck episode in the HF
             medium data, 20220108T052253-a5be129b, sits in that pose from step ~340 at reward ~0.01). A
             running cheetah's zz dips below 0.3 only transiently, which the median ignores. A flip that
             recovers before the tail counts as unflipped; the flip investigation found that rare (0/20
             recovered from on-back, 10% from rear-vertical under logged actions).
  proxy      only for episodes without `torso_zz` (e.g. episodes saved before it was recorded, or a fake
             env): flipped iff the mean reward over the last `FLIP_TAIL` entries is < `REWARD_TAIL_MAX` per
             agent step. Calibrated on cheetah_run only (an unflipped cheetah earns ~1.0 per agent step at
             action_repeat 2; unflipped dataset episodes never drop below a 0.49 mean over 50 steps, the
             stuck one sits at 0.01-0.02); a cheetah that stalls upright would read as flipped. Validate it
             against the torso signal (`proxy_labels`) before trusting it.
`flip_source` says which signal decided. Episodes shorter than `FLIP_TAIL` entries use all their entries.
The rule is written into every row as `flip_rule`, so rows remain interpretable if the constants change;
nothing here is in a Config hash group, the config_stamp or a cache key.
Not the rule of the flip investigation (its findings and `sim_absorbing.py`) or `scripts/bc_frozen_latents.py`:
those call an episode upright iff median zz > 0.5 over the last 50 steps, so re-score on one common rule before
comparing flip rates across them.
"""
import math

import numpy as np

TORSO_KEY = "torso_zz"
FLIP_TAIL = 100          # entries (agent steps), ~200 env steps at action_repeat 2; 20% of a 501-entry episode
ZZ_MAX = 0.3            # torso up-axis z below this (median over the tail) = on its back or reared vertical
REWARD_TAIL_MAX = 0.1    # proxy threshold, reward per agent step (summed over action_repeat)
FLIP_RULE = f"torso_zz median<{ZZ_MAX} over last {FLIP_TAIL} (proxy: mean reward<{REWARD_TAIL_MAX})"
FLIP_COLUMNS = ("flip_rate", "n_flipped", "n_eval_episodes", "gap_unflipped", "flip_source", "flip_rule")


def _tail(x) -> np.ndarray:
    return np.asarray(x, np.float64)[-FLIP_TAIL:]


def flip_source(ep: dict) -> str:
    """"torso" if `ep` carries a finite, non-empty `torso_zz` series, else "reward" (the proxy)."""
    z = ep.get(TORSO_KEY)
    return "torso" if z is not None and len(z) and np.all(np.isfinite(z)) else "reward"


def _proxy_flipped(ep: dict) -> bool:
    return bool(_tail(ep["reward"]).mean() < REWARD_TAIL_MAX)


def is_flipped(ep: dict) -> bool:
    """The flip label of one episode (see the module docstring)."""
    if flip_source(ep) == "torso":
        return bool(np.median(_tail(ep[TORSO_KEY])) < ZZ_MAX)
    return _proxy_flipped(ep)


def flip_labels(episodes: list[dict]) -> np.ndarray:
    """bool [E]: `is_flipped` of each episode."""
    return np.asarray([is_flipped(e) for e in episodes], bool)


def proxy_labels(episodes: list[dict]) -> np.ndarray:
    """bool [E]: the reward-tail proxy on every episode, even those with `torso_zz` (to validate the proxy)."""
    return np.asarray([_proxy_flipped(e) for e in episodes], bool)


def flip_onset(ep: dict) -> int | None:
    """None if `ep` is not flipped; else the entry index where its final flipped stretch starts, so entries
    `>= onset` are the flipped part: the first entry of the final run of `torso_zz < ZZ_MAX` (torso) or of
    `reward < REWARD_TAIL_MAX` (proxy). A single above-threshold reading inside the stuck stretch moves the onset
    later, never earlier. If the final entry itself is above threshold (the median / mean still said flipped),
    the onset is the end of the episode."""
    if not is_flipped(ep):
        return None
    if flip_source(ep) == "torso":
        ok = np.asarray(ep[TORSO_KEY], np.float64) >= ZZ_MAX
    else:
        ok = np.asarray(ep["reward"], np.float64) >= REWARD_TAIL_MAX
    idx = np.flatnonzero(ok)
    return int(idx[-1] + 1) if idx.size else 0


def flip_columns(episodes: list[dict], episode_gaps) -> dict:
    """The flip columns of one checkpoint's row (`FLIP_COLUMNS`): `flip_rate` = flipped / evaluated,
    `gap_unflipped` = mean gap over unflipped episodes (NaN when every episode flipped), `flip_source` =
    "torso", "reward" or "mixed". `episode_gaps` is `EvalResult.episode_gaps`, one per episode."""
    gaps = np.asarray(episode_gaps, np.float64).reshape(-1)
    if not episodes or gaps.size != len(episodes):
        raise ValueError(f"need one gap per episode, got {gaps.size} gaps for {len(episodes)} episodes")
    flipped = flip_labels(episodes)
    sources = {flip_source(e) for e in episodes}
    keep = gaps[~flipped]
    return {"flip_rate": float(flipped.mean()), "n_flipped": int(flipped.sum()), "n_eval_episodes": len(episodes),
            "gap_unflipped": float(keep.mean()) if keep.size else math.nan,
            "flip_source": sources.pop() if len(sources) == 1 else "mixed", "flip_rule": FLIP_RULE}
