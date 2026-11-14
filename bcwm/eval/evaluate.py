"""Policy evaluation in the simulator: normalized return and the value overestimation gap.

The agent acts on an online-filtered posterior (no re-running `observe` over the history):

    post_0 = obs_step(zero_state, zero_action, image_0)
    a_t    = act(agent, agent_feat(post_t));   image_{t+1}, r_{t+1} = env.step(a_t)
    post_{t+1} = obs_step(post_t, a_t, image_{t+1})

Per episode, `gap = q_min(f_0, act(f_0)) - sum_t gamma^t r_{t+1}` over all agent steps (gamma =
`cfg.gamma`), i.e. the critic's value estimate at the reset frame minus the realised discounted return;
`start_q` is the mean over episodes of that value estimate q_min(f_0, act(f_0)).
Each episode is also stored in `SeqBatch` field layout (Dreamer convention: `action[0]` is zeros,
`reward[0]` is 0, `discount` is all ones since DMC has no terminal states, uint8 images), so the oracle
metrics in `bcwm.eval.diagnostic` reuse `open_loop_errors` on it directly.

If the env has a `torso_zz()` method (PixelDMC does), each episode also carries `torso_zz`, float32 [T + 1]:
the torso's up-axis z-component at every entry, the canonical flip signal of `bcwm.eval.flips`. The key is
absent otherwise; consumers of the SeqBatch layout read only `SeqBatch._fields`, so it is ignored there.
`episode_gaps` keeps the per-episode gaps (whose mean is `gap`), so flipped episodes can be separated.
"""
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from bcwm.agent.td3bc import act, q_min
from bcwm.config import Config
from bcwm.envs.dmc import make_env, normalized_score
from bcwm.types import RSSMState
from bcwm.world_model.rssm import WMParams, agent_feat, obs_step


@dataclass(frozen=True)
class EvalResult:
    score: float          # mean normalized return over episodes (raw return / 10)
    gap: float            # mean over episodes of q_min(f_0, pi(f_0)) - sum_t gamma^t r_{t+1}
    episodes: list[dict]  # SeqBatch-layout dicts (T + 1 entries per array), real transitions
    start_q: float = float("nan")  # mean over episodes of q_min(f_0, pi(f_0)) at the reset frame
    episode_gaps: tuple = ()       # per-episode gaps, in episode order (mean = `gap`)


@jax.jit
def _filter_and_act(wm: WMParams, agent, prev_state: RSSMState, prev_action, image, key):
    """One online step: posterior at `image`, the action chosen from it, and q_min of that pair."""
    post, _ = obs_step(wm, prev_state, prev_action, image[None], key)
    f = agent_feat(post)  # the features the agent trained on (R14)
    a = act(agent, f)
    return post, a[0], q_min(agent, f, a)[0]


def _zero_state(cfg: Config) -> RSSMState:
    return RSSMState(jnp.zeros((1, cfg.deter)), jnp.zeros((1, cfg.stoch, cfg.classes)),
                     jnp.zeros((1, cfg.stoch, cfg.classes)))


def _run_episode(cfg: Config, wm: WMParams, agent, env, key) -> tuple[dict, float, float, float]:
    """One episode: (SeqBatch-layout dict, raw return, gap, start-state Q)."""
    action_dim = env.action_dim
    torso = getattr(env, "torso_zz", None)
    image = np.asarray(env.reset(), np.uint8)
    zz = [] if torso is None else [float(torso())]
    state, a, q0 = _filter_and_act(wm, agent, _zero_state(cfg), jnp.zeros((1, action_dim)), image,
                                   jax.random.fold_in(key, 0))
    images, actions, rewards = [image], [np.zeros(action_dim, np.float32)], [0.0]
    raw, disc_return, done, t = 0.0, 0.0, False, 0
    while not done:
        a_np = np.asarray(a, np.float32)
        image, r, done = env.step(a_np)
        image = np.asarray(image, np.uint8)
        images.append(image)
        actions.append(a_np)
        rewards.append(float(r))
        if torso is not None:
            zz.append(float(torso()))
        raw += float(r)
        disc_return += cfg.gamma ** t * float(r)
        t += 1
        if not done:
            state, a, _ = _filter_and_act(wm, agent, state, a[None], image, jax.random.fold_in(key, t))
    n = len(images)
    is_first, is_last = np.zeros(n, bool), np.zeros(n, bool)
    is_first[0], is_last[-1] = True, True
    episode = {"image": np.stack(images), "action": np.stack(actions), "reward": np.asarray(rewards, np.float32),
               "discount": np.ones(n, np.float32), "is_first": is_first, "is_last": is_last}
    if torso is not None:
        episode["torso_zz"] = np.asarray(zz, np.float32)
    return episode, raw, float(q0) - disc_return, float(q0)


def evaluate(cfg: Config, task: str, wm: WMParams, agent, seed: int, n_episodes: int,
             env_factory: Callable = make_env) -> EvalResult:
    """Run `n_episodes` episodes of `agent` in `env_factory(task, seed, action_repeat=cfg.action_repeat)`
    (one env, reset between episodes). The score is the mean of `normalized_score(raw return)`."""
    if n_episodes < 1:
        raise ValueError(f"n_episodes must be >= 1, got {n_episodes}")
    env = env_factory(task, seed, action_repeat=cfg.action_repeat)
    key = jax.random.PRNGKey(seed)
    episodes, scores, gaps, start_qs = [], [], [], []
    for i in range(n_episodes):
        episode, raw, gap, q0 = _run_episode(cfg, wm, agent, env, jax.random.fold_in(key, i))
        episodes.append(episode)
        scores.append(normalized_score(raw))
        gaps.append(gap)
        start_qs.append(q0)
    return EvalResult(float(np.mean(scores)), float(np.mean(gaps)), episodes, float(np.mean(start_qs)),
                      tuple(gaps))
