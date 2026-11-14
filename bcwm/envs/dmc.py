"""Pixel DeepMind Control env for evaluation only. Training code must never import this."""
import numpy as np

IMAGE_SIZE = 64
CAMERA_ID = 0
SCORE_DIVISOR = 10.0  # DMC returns are in [0, 1000]; scores are reported on [0, 100]


def normalized_score(raw_return: float) -> float:
    return raw_return / SCORE_DIVISOR


class PixelDMC:
    """dm_control task rendered to 64x64 uint8 RGB. `step` repeats the action
    `action_repeat` times and returns the summed reward."""

    def __init__(self, domain: str, task: str, seed: int, action_repeat: int = 2):
        from dm_control import suite  # lazy: keeps normalized_score importable without a simulator

        self._env = suite.load(domain, task, task_kwargs={"random": seed})
        self._action_repeat = action_repeat
        spec = self._env.action_spec()
        self.action_dim = int(np.prod(spec.shape))
        self._low, self._high = spec.minimum, spec.maximum

    def _render(self) -> np.ndarray:
        return self._env.physics.render(IMAGE_SIZE, IMAGE_SIZE, camera_id=CAMERA_ID)

    def torso_zz(self) -> float:
        """z-component of the torso's up axis (~+1 upright, -1 on its back); NaN if the model has no `torso`
        body. Recorded per entry by `bcwm.eval.evaluate` as the flip signal (`bcwm.eval.flips`)."""
        try:
            return float(self._env.physics.named.data.xmat["torso", "zz"])
        except KeyError:
            return float("nan")

    def reset(self) -> np.ndarray:
        self._env.reset()
        return self._render()

    def step(self, a) -> tuple[np.ndarray, float, bool]:
        a = np.clip(np.asarray(a, np.float64).reshape(-1), self._low, self._high)
        reward, done = 0.0, False
        for _ in range(self._action_repeat):
            ts = self._env.step(a)
            reward += float(ts.reward or 0.0)
            if ts.last():
                done = True
                break
        return self._render(), reward, done


def make_env(task: str, seed: int, action_repeat: int = 2) -> PixelDMC:
    """`task` is e.g. `walker_walk`: split at the first underscore into domain and task."""
    domain, _, name = task.partition("_")
    return PixelDMC(domain, name, seed, action_repeat)
