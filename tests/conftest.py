import uuid
from pathlib import Path

import jax
import numpy as np
import pytest

# On a GPU, JAX's default float32 matmul precision is reduced (TF32-like), which breaks the tests that compare two
# computations exactly or to ~1e-6 (kNN distances, teacher keys, RSSM observe vs obs_step). Full precision makes
# them pass on an RTX 4090 as on CPU, where it is already the default. Training code keeps JAX's default.
jax.config.update("jax_default_matmul_precision", "highest")

N_EPISODES = 6
EP_LEN = 20  # arrays carry EP_LEN + 1 entries (Dreamer layout)


def write_synthetic_dataset(directory: Path, drop: tuple[str, ...] = (), action_dim: int = 2) -> Path:
    """Write N_EPISODES npz files in the Offline-DV2 layout, named
    {timestamp}-{uuid}-{length}.npz. Keys in `drop` are omitted. `action_dim` 6 matches cheetah_run."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    n = EP_LEN + 1
    for i in range(N_EPISODES):
        action = rng.uniform(-1.0, 1.0, size=(n, action_dim)).astype(np.float32)
        action[0] = 0.0
        reward = -np.sum((action - 0.5) ** 2, axis=-1).astype(np.float32)
        discount = np.ones(n, np.float32)
        if i % 2:  # some episodes end in a true terminal
            discount[-1] = 0.0
        is_first = np.zeros(n, bool)
        is_first[0] = True
        is_last = np.zeros(n, bool)
        is_last[-1] = True
        data = {
            "image": rng.integers(0, 256, size=(n, 64, 64, 3), dtype=np.uint8),
            "action": action,
            "reward": reward,
            "discount": discount,
            "is_first": is_first,
            "is_last": is_last,
        }
        for k in drop:
            del data[k]
        name = f"20201020T1200{i:02d}-{uuid.UUID(int=int(rng.integers(0, 2**62))).hex}-{EP_LEN}.npz"
        np.savez_compressed(directory / name, **data)
    return directory


@pytest.fixture
def synthetic_dataset(tmp_path) -> Path:
    return write_synthetic_dataset(tmp_path / "data")


@pytest.fixture
def synthetic_dataset_missing_reward(tmp_path) -> Path:
    return write_synthetic_dataset(tmp_path / "data_noreward", drop=("reward",))
