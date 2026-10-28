"""V-D4RL (Offline-DV2 npz layout) loader, episode split, and NumPy samplers.

Time-index convention (Dreamer): see bcwm/types.py. An episode with L env-agent steps has
L + 1 entries per array. A real transition is
(image[t], action[t+1], reward[t+1], discount[t+1], image[t+1]).
"""
from pathlib import Path

import numpy as np

from bcwm.data.frames import gather_episode_frames, stack_episode_frames
from bcwm.types import SeqBatch, TransBatch

REQUIRED_KEYS = ("image", "action", "reward", "discount", "is_first", "is_last")
_ALIASES = {"mixed": ("mixed", "medium_replay")}
_AUTO = object()  # expected_len default: 1000 // action_repeat


def resolve_dir(root: Path, task: str, dataset: str) -> Path:
    """root/main/{task}/{dataset}/64px; `mixed` falls back to `medium_replay`."""
    tried = [Path(root) / "main" / task / name / "64px" for name in _ALIASES.get(dataset, (dataset,))]
    for p in tried:
        if p.is_dir():
            return p
    raise FileNotFoundError(f"no V-D4RL directory for {task}/{dataset}; tried: " + ", ".join(map(str, tried)))


def load_episodes(path: Path, action_repeat: int, expected_len=_AUTO) -> list[dict]:
    """Load every *.npz in `path` (sorted by filename). Each episode is a dict of arrays
    plus `_file`. `is_terminal` is derived as `discount == 0` when absent.

    expected_len: episode length (len(action) - 1) must be expected_len or expected_len + 1.
    Defaults to 1000 // action_repeat; None disables the check.
    """
    if expected_len is _AUTO:
        expected_len = 1000 // action_repeat
    files = sorted(Path(path).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no .npz episodes in {path}")
    episodes = []
    for f in files:
        with np.load(f) as z:
            ep = {k: z[k] for k in z.files}
        for k in REQUIRED_KEYS:
            if k not in ep:
                raise KeyError(f"{f.name}: missing required key '{k}' (found {sorted(ep)})")
        n = len(ep["action"])
        if any(len(ep[k]) != n for k in REQUIRED_KEYS):
            raise ValueError(f"{f.name}: arrays have inconsistent lengths")
        length = n - 1
        if expected_len is not None and length not in (expected_len, expected_len + 1):
            raise ValueError(
                f"{f.name}: episode length {length} not in {{{expected_len}, {expected_len + 1}}}; "
                f"check that action_repeat={action_repeat} matches how the dataset was recorded"
            )
        ep["is_first"] = ep["is_first"].astype(bool)
        ep["is_last"] = ep["is_last"].astype(bool)
        ep["is_terminal"] = ep["is_terminal"].astype(bool) if "is_terminal" in ep else ep["discount"] == 0
        ep["_file"] = f.name
        episodes.append(ep)
    return episodes


def split_episodes(eps: list[dict], heldout_frac: float, seed: int) -> tuple[list, list]:
    """Split by whole episode into (train, heldout). Deterministic given `seed`: episodes are
    sorted by filename before the seeded shuffle. At least one episode lands in each side
    when heldout_frac is in (0, 1) and there are >= 2 episodes."""
    eps = sorted(eps, key=lambda e: e["_file"])
    n = len(eps)
    n_ho = int(round(heldout_frac * n))
    if 0 < heldout_frac < 1 and n >= 2:
        n_ho = min(max(n_ho, 1), n - 1)
    perm = np.random.default_rng(seed).permutation(n)
    ho_idx = set(perm[:n_ho].tolist())
    train = [e for i, e in enumerate(eps) if i not in ho_idx]
    heldout = [e for i, e in enumerate(eps) if i in ho_idx]
    return train, heldout


def sample_sequences(eps: list[dict], batch: int, length: int, rng: np.random.Generator) -> SeqBatch:
    """`batch` windows of `length` consecutive entries, each inside a single episode.
    The episode is drawn uniformly (among those long enough), then the start index
    uniformly from [0, n_entries - length]."""
    usable = [e for e in eps if len(e["action"]) >= length]
    if not usable:
        raise ValueError(f"no episode has at least length={length} entries")
    ep_idx = rng.integers(0, len(usable), size=batch)
    cols = {k: [] for k in SeqBatch._fields}
    for i in ep_idx:
        e = usable[i]
        s = int(rng.integers(0, len(e["action"]) - length + 1))
        for k in cols:
            cols[k].append(e[k][s:s + length])
    return SeqBatch(**{k: np.stack(v) for k, v in cols.items()})


def _trans(e: dict, idx, frame_stack: int = 1, fold: bool = True) -> TransBatch:
    stack = stack_episode_frames if fold else gather_episode_frames
    return TransBatch(
        image=stack(e["image"], idx, frame_stack), action=e["action"][idx + 1],
        reward=e["reward"][idx + 1], discount=e["discount"][idx + 1],
        next_image=stack(e["image"], idx + 1, frame_stack),
    )


def sample_transitions(eps: list[dict], batch: int, rng, frame_stack: int = 1, fold: bool = True) -> TransBatch:
    """`batch` transitions drawn uniformly (with replacement) over all real transitions. `image` and
    `next_image` are uint8 [batch, H, W, 3 * frame_stack] (see bcwm.data.frames); 1 is a plain frame.

    `fold=False` skips the host-side channel interleave and returns the gathered frames as uint8
    [batch, frame_stack, H, W, 3] (oldest first) for the caller to fold on the device with
    `bcwm.data.frames.fold_frames`; the same draws, and the folded result is bit-identical to `fold=True`.
    The interleave dominates host sampling time at frame_stack > 1, so the teacher's loop uses this."""
    counts = np.array([len(e["action"]) - 1 for e in eps])
    flat = rng.integers(0, counts.sum(), size=batch)
    ep_idx = np.searchsorted(np.cumsum(counts), flat, side="right")
    local = flat - np.concatenate([[0], np.cumsum(counts)[:-1]])[ep_idx]    # time index inside its episode
    out = None
    for i in np.unique(ep_idx):                       # one vectorized gather per episode; rows keep draw order
        pos = np.flatnonzero(ep_idx == i)
        part = _trans(eps[i], local[pos], frame_stack, fold)
        if out is None:
            out = [np.empty((batch,) + f.shape[1:], f.dtype) for f in part]
        for o, f in zip(out, part):
            o[pos] = f
    return TransBatch(*out)


def all_transitions(eps: list[dict], frame_stack: int = 1) -> TransBatch:
    """Every real transition, in episode order then time order. Images are stacked as in
    `sample_transitions`, per episode, so a stack never crosses an episode boundary."""
    parts = [_trans(e, np.arange(len(e["action"]) - 1), frame_stack) for e in eps]
    return TransBatch(*(np.concatenate(f) for f in zip(*parts)))
