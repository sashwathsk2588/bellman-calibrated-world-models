"""Check that the evaluation camera matches the dataset's camera (Task 14, Step 3).

    python scripts/check_camera.py --task cheetah_run --dataset medium --data-root /data/vd4rl [--n-resets 20]

Compares the per-channel mean (0-255 scale) of `make_env(task, 0).reset()` frames against the dataset's
`is_first` frames. PASS when every channel agrees within 10/255, FAIL (exit code 1) otherwise; on FAIL fix
the camera in `bcwm/envs/dmc.py` before running anything else.
"""
import argparse
from collections import namedtuple
from pathlib import Path

import numpy as np

from bcwm.data.vd4rl import resolve_dir
from bcwm.envs.dmc import make_env

TOLERANCE = 10.0  # per-channel mean difference, on the 0-255 scale

CameraCheck = namedtuple("CameraCheck", "env_mean data_mean max_abs_diff passed")


def channel_means(frames: np.ndarray) -> np.ndarray:
    """Mean of each colour channel over all frames and pixels: f64 [3]."""
    return np.asarray(frames, np.float64).mean(axis=(0, 1, 2))


def _check_frames(frames: np.ndarray, name: str) -> None:
    if frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) == 0:
        raise ValueError(f"{name} frames must be a non-empty [N, H, W, 3] array, got shape {frames.shape}")


def compare_camera(env_frames: np.ndarray, data_frames: np.ndarray, tol: float = TOLERANCE) -> CameraCheck:
    """Per-channel mean comparison; `passed` iff every channel differs by at most `tol` (inclusive)."""
    _check_frames(env_frames, "env")
    _check_frames(data_frames, "dataset")
    env_mean, data_mean = channel_means(env_frames), channel_means(data_frames)
    diff = float(np.max(np.abs(env_mean - data_mean)))
    return CameraCheck(env_mean, data_mean, diff, bool(diff <= tol))


def format_result(r: CameraCheck, tol: float = TOLERANCE) -> str:
    fmt = lambda m: "[" + ", ".join(f"{x:6.2f}" for x in m) + "]"
    verdict = "PASS" if r.passed else "FAIL"
    return (f"env     RGB mean: {fmt(r.env_mean)}\n"
            f"dataset RGB mean: {fmt(r.data_mean)}\n"
            f"{verdict}: max channel difference {r.max_abs_diff:.2f} (threshold {tol:g}/255)\n")


def first_frames(directory: Path) -> np.ndarray:
    """The `is_first` frame of every episode in `directory`: u8 [n_episodes, H, W, 3]."""
    files = sorted(Path(directory).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no .npz episodes in {directory}")
    out = []
    for f in files:
        with np.load(f) as z:
            out.append(z["image"][z["is_first"].astype(bool)])
    return np.concatenate(out)


def main(argv=None, env_factory=make_env) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--n-resets", type=int, default=20, help="env resets to average over (default 20)")
    args = ap.parse_args(argv)

    env = env_factory(args.task, 0)
    env_frames = np.stack([env.reset() for _ in range(args.n_resets)])
    data_frames = first_frames(resolve_dir(args.data_root, args.task, args.dataset))
    print(f"{len(env_frames)} env reset frames vs {len(data_frames)} dataset is_first frames")
    result = compare_camera(env_frames, data_frames)
    print(format_result(result), end="")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
