"""On-disk cache of phase artifacts (teacher, world model, support index, ensemble).

An artifact lives at `root/{group}/{key}.pkl`. Pytrees are converted to host NumPy (`jax.device_get`)
before pickling, so a cache written on a GPU machine loads on a CPU one. Writes go to a temp file in the
same directory and are published with `os.replace`, so a crash never leaves a partial file at the final
path. Flax structs with static fields (WMParams, KnnSupport, EnsParams) pickle as ordinary dataclasses.
"""
import os
import pickle
import tempfile
from pathlib import Path
from typing import Callable, TypeVar

import jax

T = TypeVar("T")


class ArtifactCache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, group: str, key: str) -> Path:
        return self.root / group / f"{key}.pkl"

    def log_path(self, group: str, key: str) -> Path:
        """Where the training log of the artifact at `path(group, key)` goes (JSONL, same directory)."""
        return self.root / group / f"{key}.log.jsonl"

    def get_or_build(self, group: str, key: str, build: Callable[[], T]) -> T:
        """The cached artifact if present, else `build()` stored and returned. A build that raises
        stores nothing."""
        path = self.path(group, key)
        if path.is_file():
            with open(path, "rb") as f:
                return pickle.load(f)
        value = build()
        self._write(path, jax.device_get(value))
        return value

    @staticmethod
    def _write(path: Path, host_value) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(host_value, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
