"""Latent kNN dataset-support index.

A query is "in support" when its distance (mean distance to the k nearest train keys in
PCA space, combined with the norm of its PCA residual) is at most a threshold: the
`quantile` of the same distance measured on held-out keys. Phase 1 uses it on teacher-encoder features to mask
unsupported candidate actions; Phases 2/3 use it on world-model latents to truncate
imagined rollouts.

`KnnSupport` is a JAX pytree, so `distance` and `in_support` can be called inside
jit / `lax.scan`. `fit` runs eagerly.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

_STD_FLOOR = 1e-6  # features with std below this are treated as constant (std := 1)


def support_key(f, action):
    """f32[B, F], f32[B, A] -> f32[B, F+A]. The only place support keys are built."""
    return jnp.concatenate([f, action], axis=-1)


@struct.dataclass
class KnnSupport:
    mean: jax.Array        # (D,)
    std: jax.Array         # (D,) zero-std features replaced by 1
    proj: jax.Array        # (D, P) PCA projection
    train_proj: jax.Array  # (N, P) projected, standardized train keys
    threshold: jax.Array   # () quantile of held-out distances
    k: int = struct.field(pytree_node=False)
    chunk: int = struct.field(pytree_node=False)

    @classmethod
    def fit(cls, train_keys, heldout_keys, pca_dim: int, k: int, quantile: float,
            chunk: int = 4096) -> "KnnSupport":
        train = jnp.asarray(train_keys, jnp.float32)
        held = jnp.asarray(heldout_keys, jnp.float32)
        n, d = train.shape
        if not 1 <= k <= n:
            raise ValueError(f"k={k} must be in [1, N={n}]")
        if not 0.0 < quantile <= 1.0:
            raise ValueError(f"quantile={quantile} must be in (0, 1]")
        mean = train.mean(0)
        std = train.std(0)
        std = jnp.where(std < _STD_FLOOR, 1.0, std)
        z = (train - mean) / std
        _, _, vt = jnp.linalg.svd(z, full_matrices=False)
        p = min(pca_dim, vt.shape[0])  # pca_dim >= D keeps every dimension
        proj = vt[:p].T
        sup = cls(mean=mean, std=std, proj=proj, train_proj=z @ proj,
                  threshold=jnp.zeros(()), k=k, chunk=chunk)
        return sup.replace(threshold=jnp.quantile(sup.distance(held), quantile))

    def distance(self, x):
        """f32[B, D] -> f32[B]: sqrt(knn_dist**2 + ||r||**2).

        knn_dist is the mean distance to the k nearest train keys in PCA space; r is the
        standardized query minus its projection onto the kept components, so drift in
        dropped directions is still caught. r = 0 when every dimension is kept.
        """
        z = (jnp.asarray(x, jnp.float32) - self.mean) / self.std
        q = z @ self.proj
        if self.proj.shape[1] == self.proj.shape[0]:  # all dims kept: residual is exactly 0
            resid_sq = jnp.zeros(z.shape[0])
        else:
            resid_sq = ((z - q @ self.proj.T) ** 2).sum(-1)
        b = q.shape[0]
        if b <= self.chunk:
            knn = self._knn_dist(q)
        else:
            pad = -b % self.chunk
            q = jnp.pad(q, ((0, pad), (0, 0)))
            knn = jax.lax.map(self._knn_dist, q.reshape(-1, self.chunk, q.shape[-1]))
            knn = knn.reshape(-1)[:b]
        return jnp.sqrt(knn ** 2 + resid_sq)

    def in_support(self, x):
        """f32[B, D] -> bool[B]."""
        return self.distance(x) <= self.threshold

    def _knn_dist(self, q):
        """Brute-force kNN for one chunk of projected queries (C, P) -> (C,)."""
        t = self.train_proj
        sq = (q ** 2).sum(-1)[:, None] + (t ** 2).sum(-1)[None] - 2.0 * q @ t.T
        _, idx = jax.lax.top_k(-sq, self.k)  # neighbours picked by the fast expansion
        # Re-measure exactly on the chosen neighbours: no cancellation error, so a train
        # point's distance to itself is exactly 0.
        diff = q[:, None, :] - t[idx]
        return jnp.sqrt((diff ** 2).sum(-1)).mean(-1)
