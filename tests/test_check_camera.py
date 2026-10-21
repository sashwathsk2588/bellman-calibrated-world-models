import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import write_synthetic_dataset


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_camera.py"
    spec = importlib.util.spec_from_file_location("check_camera_script", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cc = _load_script()


def _frames(means, n=4, size=8):
    """n constant frames whose three channels have exactly the given means (0-255 scale)."""
    return np.broadcast_to(np.asarray(means, np.uint8), (n, size, size, 3)).copy()


def test_channel_means_averages_over_frames_and_pixels():
    f = np.zeros((2, 4, 4, 3), np.uint8)
    f[0, ..., 0] = 100
    f[1, ..., 1] = 50
    f[..., 2] = 255
    np.testing.assert_allclose(cc.channel_means(f), [50.0, 25.0, 255.0])


def test_matching_cameras_pass_and_report_the_largest_channel_gap():
    r = cc.compare_camera(_frames([100, 120, 140]), _frames([105, 112, 140]))
    assert r.passed and r.max_abs_diff == pytest.approx(8.0)
    np.testing.assert_allclose(r.env_mean, [100, 120, 140])
    np.testing.assert_allclose(r.data_mean, [105, 112, 140])


def test_the_threshold_is_inclusive_at_10_of_255():
    assert cc.TOLERANCE == 10.0
    assert cc.compare_camera(_frames([100, 100, 100]), _frames([110, 100, 100])).passed
    assert not cc.compare_camera(_frames([100, 100, 100]), _frames([111, 100, 100])).passed


def test_one_bad_channel_fails_even_when_the_others_agree():
    r = cc.compare_camera(_frames([100, 100, 100]), _frames([100, 100, 130]))
    assert not r.passed and r.max_abs_diff == pytest.approx(30.0)


def test_compare_rejects_empty_or_misshapen_input():
    with pytest.raises(ValueError, match="frames"):
        cc.compare_camera(np.zeros((0, 8, 8, 3), np.uint8), _frames([1, 2, 3]))
    with pytest.raises(ValueError, match="frames"):
        cc.compare_camera(np.zeros((4, 8, 8), np.uint8), _frames([1, 2, 3]))


def test_report_line_is_pass_or_fail():
    ok = cc.compare_camera(_frames([100, 100, 100]), _frames([100, 100, 100]))
    bad = cc.compare_camera(_frames([100, 100, 100]), _frames([200, 100, 100]))
    assert cc.format_result(ok).rstrip().splitlines()[-1].startswith("PASS")
    assert cc.format_result(bad).rstrip().splitlines()[-1].startswith("FAIL")


def test_first_frames_picks_only_is_first_frames(tmp_path):
    d = write_synthetic_dataset(tmp_path / "main" / "t" / "medium" / "64px")
    frames = cc.first_frames(d)
    assert frames.shape == (6, 64, 64, 3) and frames.dtype == np.uint8  # one per episode
    with np.load(sorted(d.glob("*.npz"))[0]) as z:
        np.testing.assert_array_equal(frames[0], z["image"][0])


class _FlatEnv:
    def __init__(self, level):
        self.level = level

    def reset(self):
        return np.full((64, 64, 3), self.level, np.uint8)


def test_main_compares_env_resets_with_the_dataset(tmp_path, capsys):
    write_synthetic_dataset(tmp_path / "main" / "t" / "medium" / "64px")  # uniform noise: mean ~127.5
    assert cc.main(["--task", "t", "--dataset", "medium", "--data-root", str(tmp_path), "--n-resets", "3"],
                   env_factory=lambda task, seed, action_repeat=2: _FlatEnv(128)) == 0
    assert "PASS" in capsys.readouterr().out
    assert cc.main(["--task", "t", "--dataset", "medium", "--data-root", str(tmp_path), "--n-resets", "3"],
                   env_factory=lambda task, seed, action_repeat=2: _FlatEnv(30)) == 1
    assert "FAIL" in capsys.readouterr().out
