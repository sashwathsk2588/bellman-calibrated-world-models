"""Phase 1 auxiliary objective: preserve the teacher's action value-rankings in the world model.

For each state in a sequence we compare a handful of candidate actions (the logged action plus
Gaussian perturbations of it). The teacher scores them with `teacher_q_from_feat` on the state's
teacher features (each image is encoded once, not once per candidate); the world model's
auxiliary `q_head` on the posterior latent should rank them the same way. Only candidates the
dataset supports (latent kNN check on teacher features) take part, so the loss never asks the
model to reproduce teacher values at out-of-distribution actions.

Alignment (Dreamer convention, see bcwm.types): the action taken at `image[t]` is `action[t + 1]`.
For t = 0 .. T-2 the state is `image[t]` / `post_feat[t]` and its logged action is `action[t + 1]`;
the last timestep has no next action and is dropped.

Frame stacking: the teacher scores a stack of the last `cfg.frame_stack` frames (see bcwm.data.frames),
built from the sequence with `stack_window_frames`. A window usually starts mid-episode, so a state with
fewer than `frame_stack` frames of history in the window (`full` False) has no trustworthy teacher
input. Such a state forms no pairs: its candidates are masked out, the always-supported logged action
included.

The teacher scores and the support mask are constants with respect to the world-model params
(`stop_gradient`); only `q_wm` (and through it the posterior features) receives gradient.
"""
import jax
import jax.numpy as jnp
import numpy as np

from bcwm.config import Config
from bcwm.data.frames import fold_frames, gather_episode_frames, stack_window_frames
from bcwm.support.knn import KnnSupport, support_key
from bcwm.teacher.iql import TeacherParams, teacher_feat, teacher_q_from_feat
from bcwm.world_model.rssm import q_head

FEAT_CHUNK = 2048  # transitions per teacher forward pass while fitting the support


def sample_candidates(action, n: int, sigma: float, key):
    """f32[B, A] -> f32[B, n + 1, A]. Index 0 is the logged action, exactly; the other n are
    Gaussian perturbations of it (std `sigma`), clipped to [-1, 1]."""
    noise = sigma * jax.random.normal(key, (action.shape[0], n, action.shape[-1]), action.dtype)
    perturbed = jnp.clip(action[:, None, :] + noise, -1.0, 1.0)
    return jnp.concatenate([action[:, None, :], perturbed], axis=1)


def pairwise_rank_loss(q_wm, q_t, mask, margin, temp):
    """Mean over valid pairs of softplus(-(q_wm[i] - q_wm[j]) / temp); 0 when there are none.

    q_wm, q_t: f32[B, N]; mask: bool[B, N]. (i, j) is valid when q_t[i] > q_t[j] + margin and both
    candidates are supported. Pairs are taken within each row, and the mean is over all valid pairs
    in the batch.
    """
    gap_t = q_t[:, :, None] - q_t[:, None, :]
    valid = (gap_t > margin) & mask[:, :, None] & mask[:, None, :]
    gap_wm = q_wm[:, :, None] - q_wm[:, None, :]
    per_pair = jax.nn.softplus(-gap_wm / temp)
    count = valid.sum()
    return jnp.where(valid, per_pair, 0.0).sum() / jnp.maximum(count, 1)


def fit_teacher_support(teacher: TeacherParams, train_eps: list[dict], heldout_eps: list[dict],
                        cfg: Config, chunk: int = FEAT_CHUNK) -> KnnSupport:
    """kNN support over keys `support_key(teacher_feat(stacked image), action)` of every real transition in
    `train_eps` (the index) and `heldout_eps` (the threshold), with the action columns weighted by
    `cfg.support_action_weight`. Runs eagerly; teacher features are extracted `chunk` transitions at a
    time, since datasets have 100k-200k frames (see `_teacher_keys` for the memory bound)."""
    return KnnSupport.fit(_teacher_keys(teacher, train_eps, chunk, cfg),
                          _teacher_keys(teacher, heldout_eps, chunk, cfg),
                          cfg.pca_dim, cfg.knn_k, cfg.quantile, action_dim=train_eps[0]["action"].shape[-1],
                          action_weight=cfg.support_action_weight)


def _teacher_keys(teacher: TeacherParams, eps: list[dict], chunk: int, cfg: Config) -> np.ndarray:
    """f32 [N, F + A]: `support_key(teacher_feat(stacked image[t]), action[t + 1])` for every real transition
    t of every episode, in episode then time order. Built per episode and at most `chunk` transitions at a
    time (stacks never cross episodes, the first frame repeats at an episode start). Only `image` is
    stacked, and never more than a chunk of it exists at once: the whole split stacked would be ~13 GB
    for 90k transitions at `frame_stack` 3, and `next_image` is not needed here."""
    out = []
    for e in eps:
        for lo in range(0, len(e["action"]) - 1, chunk):
            idx = np.arange(lo, min(lo + chunk, len(e["action"]) - 1))
            image = fold_frames(jnp.asarray(gather_episode_frames(e["image"], idx, cfg.frame_stack)))
            out.append(np.asarray(support_key(teacher_feat(teacher, image),
                                              jnp.asarray(e["action"][idx + 1], jnp.float32))))
    return np.concatenate(out)


def make_rank_fn(teacher: TeacherParams, teacher_support: KnnSupport, cfg: Config):
    """Build `rank_fn(p, post_feat, batch, key) -> f32` for `wm_loss`. jit-safe: `teacher` and
    `teacher_support` are closed over as constants."""
    n_cand = cfg.n_candidates + 1
    sg = jax.lax.stop_gradient

    def rank_fn(p, post_feat, batch, key):
        stacked, full = stack_window_frames(jnp.asarray(batch.image), jnp.asarray(batch.is_first),
                                            cfg.frame_stack)
        image = stacked[:, :-1]                                    # state t = 0 .. T-2
        logged = jnp.asarray(batch.action, jnp.float32)[:, 1:]     # action taken at image[t]
        B, T1 = logged.shape[:2]
        A = logged.shape[-1]
        cand = sample_candidates(logged.reshape(-1, A), cfg.n_candidates, cfg.perturb_sigma, key)
        cand_flat = cand.reshape(-1, A)                            # [B * (T-1) * N, A], state-major

        flat_image = image.reshape((-1,) + image.shape[2:])
        t_feat = jnp.repeat(sg(teacher_feat(teacher, flat_image)), n_cand, axis=0)  # encoded once per state
        q_t = sg(teacher_q_from_feat(teacher, t_feat, cand_flat))
        in_sup = sg(teacher_support.in_support(support_key(t_feat, cand_flat)))
        mask = in_sup.reshape(B * T1, n_cand).at[:, 0].set(True)   # the logged action is always supported
        mask = mask & full[:, :-1].reshape(B * T1, 1)              # no full history: no valid pairs

        state = post_feat[:, :-1].reshape(B * T1, 1, -1)
        q_wm = q_head(p, jnp.broadcast_to(state, (B * T1, n_cand, state.shape[-1])),
                      cand_flat.reshape(B * T1, n_cand, A))
        return pairwise_rank_loss(q_wm, q_t.reshape(B * T1, n_cand), mask, cfg.rank_margin, cfg.rank_temp)

    return rank_fn
