"""Frame stacking for the Phase 0 teacher.

A single 64x64 frame carries no velocity, so the teacher sees the last `k` frames of an episode
concatenated on the channel axis, oldest to newest: uint8 [..., H, W, 3k]. Channels 3j .. 3j + 2 hold
frame `t - (k - 1 - j)`, so the last three channels are always the current frame.

Episode starts: a frame index below 0 is clamped to 0, so an episode's first frame repeats. Stacks
never mix episodes (they are built per episode, before episodes are flattened into batches).

`stack_episode_frames` is the NumPy form over one whole episode. It is `gather_episode_frames` (the cheap
host part: index the frames, [n, k, H, W, 3]) followed by the channel interleave. The interleave
(moveaxis + reshape) is the expensive part on the host (~8x the gather at k = 3, batch 256), so the
teacher's training loop gathers on the host and folds on the device with `fold_frames`, which produces
exactly the same bytes. `stack_window_frames` is the jit-safe form over world-model training windows,
which start anywhere in an episode. A window state whose
history is cut off by the window start has an *unknown* (not repeated) past, so it is reported as not
`full`; the ranking loss drops those states.
"""
import jax
import jax.numpy as jnp
import numpy as np


def gather_episode_frames(image: np.ndarray, idx: np.ndarray, k: int) -> np.ndarray:
    """uint8 [T, H, W, 3] episode, int [n] indices -> uint8 [n, k, H, W, 3]: for each `i` in `idx`, frames
    `i - k + 1 .. i` oldest to newest, with indices below 0 clamped to 0. No channel interleave."""
    src = np.maximum(np.asarray(idx)[:, None] - np.arange(k - 1, -1, -1)[None], 0)  # [n, k], oldest first
    return image[src]


def fold_frames(x):
    """uint8 [..., k, H, W, 3] -> uint8 [..., H, W, 3k]: the frame axis moves into the channels, oldest
    first (channels 3j .. 3j + 2 hold frame j). jnp, so it runs inside a jitted function on the device."""
    k, h, w = x.shape[-4:-1]
    return jnp.moveaxis(x, -4, -2).reshape(x.shape[:-4] + (h, w, 3 * k))


def stack_episode_frames(image: np.ndarray, idx: np.ndarray, k: int) -> np.ndarray:
    """uint8 [T, H, W, 3] episode, int [n] indices -> uint8 [n, H, W, 3k]: for each `i` in `idx`, frames
    `i - k + 1 .. i` oldest to newest, with indices below 0 clamped to 0."""
    stacked = gather_episode_frames(image, idx, k)                                # [n, k, H, W, 3]
    n, _, h, w, _ = stacked.shape
    return np.moveaxis(stacked, 1, 3).reshape(n, h, w, 3 * k)


def stack_window_frames(image, is_first, k: int):
    """uint8 [B, T, H, W, 3], bool [B, T] -> (uint8 [B, T, H, W, 3k], full bool [B, T]). Jit-safe.

    Frame `t - j` is replaced by the latest `is_first` frame in `0 .. t` when that lies after it (the
    previous episode's frames are not history), and clamped to 0 at the window start.
    `full[b, t]` is True iff `t >= k - 1`, or an `is_first` lies in `t - k + 1 .. t`; otherwise the
    window start cut the history short and the missing frames are only a stand-in.
    """
    B, T = is_first.shape
    t = jnp.arange(T)
    last_first = jax.lax.cummax(jnp.where(is_first, t[None], -1), axis=1)            # [B, T]; -1: none yet
    back = jnp.arange(k - 1, -1, -1)                                                  # oldest first
    src = jnp.maximum(jnp.maximum(t[None, :, None] - back[None, None], last_first[..., None]), 0)  # [B, T, k]
    stacked = image[jnp.arange(B)[:, None, None], src]                                # [B, T, k, H, W, 3]
    h, w = image.shape[2:4]
    stacked = jnp.moveaxis(stacked, 2, 4).reshape(B, T, h, w, 3 * k)
    full = (t[None] >= k - 1) | ((last_first >= t[None] - k + 1) & (last_first >= 0))
    return stacked, full
