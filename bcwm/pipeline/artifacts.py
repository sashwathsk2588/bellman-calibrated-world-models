"""On-disk cache of phase artifacts (teacher, world model, support index, ensemble).

An artifact lives at `root/{group}/{key}.pkl`. Pytrees are converted to host NumPy (`jax.device_get`)
before pickling, so a cache written on a GPU machine loads on a CPU one. Writes go to a temp file in the
same directory and are published with `os.replace`, so a crash never leaves a partial file at the final
path. A file that fails to unpickle (truncated copy, incompatible class) is logged, deleted and rebuilt. Flax structs with static fields (WMParams, KnnSupport, EnsParams) pickle as ordinary dataclasses.
"""
import logging
import os
import pickle
import tempfile
from pathlib import Path
from typing import Callable, TypeVar

import jax

T = TypeVar("T")
log = logging.getLogger(__name__)


class ArtifactCache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, group: str, key: str) -> Path:
        return self.root / group / f"{key}.pkl"

    def log_path(self, group: str, key: str) -> Path:
        """Where the training log of the artifact at `path(group, key)` goes (JSONL, same directory)."""
        return self.root / group / f"{key}.log.jsonl"

    def get_or_build(self, group: str, key: str, build: Callable[[], T]) -> T:
        """The cached artifact if present and readable, else `build()` stored and returned. A build that
        raises stores nothing; a cached file that cannot be unpickled is deleted (with a warning) and
        rebuilt."""
        path = self.path(group, key)
        if path.is_file():
            try:
                with open(path, "rb") as f:
                    return pickle.load(f)
            except Exception as e:  # noqa: BLE001 - any unreadable artifact is rebuilt, never trusted
                log.warning("cache %s/%s: cannot unpickle %s (%s: %s); deleting it and rebuilding",
                            group, key, path, type(e).__name__, e)
                path.unlink(missing_ok=True)
        value = build()
        atomic_pickle(path, jax.device_get(value))
        return value


def atomic_pickle(path: Path, host_value) -> None:
    """Pickle `host_value` to `path` via a temp file in the same directory and `os.replace`, so `path`
    never holds a partial file. The caller converts device arrays first (`jax.device_get`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(host_value, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
