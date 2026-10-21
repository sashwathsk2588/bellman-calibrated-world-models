"""Frozen latent dataset for Phase 3: every real transition encoded once by the frozen world model.

The WM does not train in Phase 3, so the posterior of every dataset frame is computed once up front.
`observe` runs over each *full* episode (so every state is filtered from the episode start) with a
fixed key, and the result is flattened over every transition t = 0..len-1 of every episode, in episode
order then time order. Dreamer convention (see bcwm.types): transition t is
(post_t, action[t+1], reward[t+1], discount[t+1], post_{t+1}).

Real TD batches and imagination start states are sampled from `LatentData`; the Phase-2 support index
is fit on `support_key(feat, action)` of it. Arrays are host NumPy.
"""
from typing import NamedTuple

import jax
import numpy as np

from bcwm.types import RSSMState, SeqBatch
from bcwm.world_model.rssm import WMParams, feat, observe

ENCODE_CHUNK = 16  # episodes per observe call (episodes of equal length are batched together)


class LatentData(NamedTuple):
    """Flattened transitions; every leaf has leading axis N = total number of transitions."""
    start: RSSMState        # posterior state at t (deter [N, deter], logits / stoch [N, stoch, classes])
    feat: np.ndarray        # f32 [N, D]  feat(start)
    action: np.ndarray      # f32 [N, A]  action[t+1], taken at frame t
    reward: np.ndarray      # f32 [N]     reward[t+1]
    discount: np.ndarray    # f32 [N]     discount[t+1]
    next_feat: np.ndarray   # f32 [N, D]  feat of the posterior at t+1


@jax.jit
def _posterior(wm: WMParams, batch: SeqBatch, key):
    post, _ = observe(wm, batch, key)
    return post, feat(post)


def encode_episodes(wm: WMParams, eps: list[dict], key) -> LatentData:
    """Encode every transition of `eps` with the frozen `wm`. Deterministic given `key`: the chunk
    whose first episode is eps[i] is filtered with `fold_in(key, i)`."""
    if not eps:
        raise ValueError("encode_episodes needs at least one episode")
    by_len: dict[int, list[int]] = {}
    for i, e in enumerate(eps):
        by_len.setdefault(len(e["action"]), []).append(i)
    per_ep: list[LatentData | None] = [None] * len(eps)
    for idxs in by_len.values():
        for c in range(0, len(idxs), ENCODE_CHUNK):
            chunk = idxs[c:c + ENCODE_CHUNK]
            batch = SeqBatch(*(np.stack([eps[i][k] for i in chunk]) for k in SeqBatch._fields))
            post, f = jax.device_get(_posterior(wm, batch, jax.random.fold_in(key, chunk[0])))
            for j, i in enumerate(chunk):
                e = eps[i]
                per_ep[i] = LatentData(
                    start=RSSMState(*(np.asarray(x[j, :-1]) for x in post)),
                    feat=f[j, :-1],
                    action=np.asarray(e["action"][1:], np.float32),
                    reward=np.asarray(e["reward"][1:], np.float32),
                    discount=np.asarray(e["discount"][1:], np.float32),
                    next_feat=f[j, 1:],
                )
    return jax.tree_util.tree_map(lambda *xs: np.concatenate(xs), *per_ep)


def take(lat: LatentData, idx) -> LatentData:
    """The transitions at integer indices `idx` (NumPy fancy indexing on every leaf)."""
    return jax.tree_util.tree_map(lambda x: x[idx], lat)
