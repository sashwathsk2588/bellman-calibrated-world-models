"""Latent kNN dataset-support index.

A query is "in support" when its distance (mean distance to the k nearest train keys in
PCA space, combined with the norm of its PCA residual) is at most a threshold: the
`quantile` of the same distance measured on held-out keys. Phase 1 uses it on teacher-encoder features to mask
unsupported candidate actions; Phases 2/3 use it on world-model latents to truncate
imagined rollouts.

Action weighting (final review C2). A key is `[state features (D_state) | action (A)]`. After
standardization every column has unit variance, so with D_state ~ 1000-1500 and A ~ 6 the action barely
moves the distance and a random action passes about as often as the logged one. `fit(action_dim=A,
action_weight=w)` multiplies the standardized action columns by `w` (stored in `scale`, so fit, the
threshold and every query use the same weighting). `w = "balanced"` is sqrt(D_state / A): the action
block then carries as much total variance as the state block (`Config.support_action_weight`).

`KnnSupport` is a JAX pytree, so `distance` and `in_support` can be called inside
jit / `lax.scan`. `fit` runs eagerly.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

_STD_FLOOR = 1e-6  # features with std below this are treated as constant (std := 1)


def support_key(f, action):
    """f32[B, F], f32[B, A] -> f32[B, F+A]. The only place support keys are built."""
    return jnp.concatenate([f, action], axis=-1)


def resolve_action_weight(weight, d_state: int, d_action: int) -> float:
    """`Config.support_action_weight` as a number: "balanced" -> sqrt(d_state / d_action), else a
    finite positive float."""
    if isinstance(weight, str):
        if weight != "balanced":
            raise ValueError(f"support_action_weight must be 'balanced' or a positive float, got {weight!r}")
        return math.sqrt(d_state / d_action)
    w = float(weight)
    if not (math.isfinite(w) and w > 0):
        raise ValueError(f"support_action_weight must be 'balanced' or a positive float, got {weight!r}")
    return w


@struct.dataclass
class KnnSupport:
    mean: jax.Array        # (D,)
    std: jax.Array         # (D,) zero-std features replaced by 1
    scale: jax.Array       # (D,) per-column weight after standardization (action columns: the weight)
    proj: jax.Array        # (D, P) PCA projection
    train_proj: jax.Array  # (N, P) projected, standardized train keys
    threshold: jax.Array   # () quantile of held-out distances
    k: int = struct.field(pytree_node=False)
    chunk: int = struct.field(pytree_node=False)

    @classmethod
    def fit(cls, train_keys, heldout_keys, pca_dim: int, k: int, quantile: float,
            chunk: int = 4096, action_dim: int = 0, action_weight=1.0) -> "KnnSupport":
        """Fit on `train_keys` (the index) and set the threshold from `heldout_keys`. The last
        `action_dim` columns are the action; their standardized values are multiplied by
        `resolve_action_weight(action_weight, D - action_dim, action_dim)` (see the module docstring)."""
        train = jnp.asarray(train_keys, jnp.float32)
        held = jnp.asarray(heldout_keys, jnp.float32)
        n, d = train.shape
        if not 1 <= k <= n:
            raise ValueError(f"k={k} must be in [1, N={n}]")
        if not 0.0 < quantile <= 1.0:
            raise ValueError(f"quantile={quantile} must be in (0, 1]")
        if not 0 <= action_dim < d:
            raise ValueError(f"action_dim={action_dim} must be in [0, D={d})")
        scale = np.ones(d, np.float32)
        if action_dim:
            scale[d - action_dim:] = resolve_action_weight(action_weight, d - action_dim, action_dim)
        scale = jnp.asarray(scale)
        mean = train.mean(0)
        std = train.std(0)
        std = jnp.where(std < _STD_FLOOR, 1.0, std)
        z = (train - mean) / std * scale
        _, _, vt = jnp.linalg.svd(z, full_matrices=False)
        p = min(pca_dim, vt.shape[0])  # pca_dim >= D keeps every dimension
        proj = vt[:p].T
        sup = cls(mean=mean, std=std, scale=scale, proj=proj, train_proj=z @ proj,
                  threshold=jnp.zeros(()), k=k, chunk=chunk)
        return sup.replace(threshold=jnp.quantile(sup.distance(held), quantile))

    def distance(self, x):
        """f32[B, D] -> f32[B]: sqrt(knn_dist**2 + ||r||**2).

        knn_dist is the mean distance to the k nearest train keys in PCA space; r is the
        standardized query minus its projection onto the kept components, so drift in
        dropped directions is still caught. r = 0 when every dimension is kept.
        """
        z = (jnp.asarray(x, jnp.float32) - self.mean) / self.std * self.scale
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


def action_probe_rates(support: KnnSupport, feat, action, key, sigma: float = 0.3) -> dict[str, float]:
    """In-support rates of `support_key(feat, a)` for the logged actions, Gaussian perturbations of them
    (std `sigma`, clipped to [-1, 1]) and uniform-random actions in [-1, 1]. A support check that
    responds to the action rejects the latter two more often than the first."""
    feat, action = jnp.asarray(feat, jnp.float32), jnp.asarray(action, jnp.float32)
    k_pert, k_unif = jax.random.split(key)
    candidates = {
        "logged": action,
        "perturbed": jnp.clip(action + sigma * jax.random.normal(k_pert, action.shape), -1.0, 1.0),
        "uniform": jax.random.uniform(k_unif, action.shape, minval=-1.0, maxval=1.0),
    }
    return {name: float(jnp.mean(support.in_support(support_key(feat, a)))) for name, a in candidates.items()}
