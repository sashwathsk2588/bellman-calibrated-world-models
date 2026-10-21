"""Array containers shared across modules.

Time-index convention (Dreamer): image[t] results from action[t], action[0] is zeros,
reward[t] is received on arriving at image[t]. A real transition is
(image[t], action[t+1], reward[t+1], discount[t+1], image[t+1]).
"""
from typing import NamedTuple

import numpy as np


class SeqBatch(NamedTuple):
    """Sequences, each array shaped (B, T, ...)."""
    image: np.ndarray     # uint8 (B, T, H, W, 3)
    action: np.ndarray    # (B, T, A)
    reward: np.ndarray    # (B, T)
    discount: np.ndarray  # (B, T)
    is_first: np.ndarray  # bool (B, T)
    is_last: np.ndarray   # bool (B, T)


class TransBatch(NamedTuple):
    """Real transitions, each array shaped (B, ...)."""
    image: np.ndarray       # uint8 (B, H, W, 3)
    action: np.ndarray      # (B, A)
    reward: np.ndarray      # (B,)
    discount: np.ndarray    # (B,)
    next_image: np.ndarray  # uint8 (B, H, W, 3)


class RSSMState(NamedTuple):
    deter: np.ndarray   # (B, deter)
    logits: np.ndarray  # (B, stoch, classes)
    stoch: np.ndarray   # (B, stoch, classes) one-hot / straight-through sample
