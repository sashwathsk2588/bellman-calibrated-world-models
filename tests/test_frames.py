import jax.numpy as jnp
import numpy as np

from bcwm.data.frames import fold_frames, gather_episode_frames, stack_episode_frames, stack_window_frames
from bcwm.data.vd4rl import all_transitions, sample_transitions


def _ramp(n, side=2):
    """uint8 [n, side, side, 3] whose frame t is filled with the value t."""
    return np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None, None], (n, side, side, 3)).copy()


def _blocks(stacked, k):
    """uint8 [..., H, W, 3k] -> the value of each 3-channel block's first pixel, [..., k]."""
    return stacked[..., 0, 0, :].reshape(stacked.shape[:-3] + (k, 3))[..., 0]


def _episode(ep_id, n=8, action_dim=2):
    return {
        "image": np.full((n, 4, 4, 3), ep_id, np.uint8), "action": np.zeros((n, action_dim), np.float32),
        "reward": np.zeros(n, np.float32), "discount": np.ones(n, np.float32),
    }


def test_episode_stack_repeats_first_frame_at_start():
    out = stack_episode_frames(_ramp(6), np.array([0, 1, 4]), 3)
    assert out.shape == (3, 2, 2, 9) and out.dtype == np.uint8
    np.testing.assert_array_equal(_blocks(out, 3), [[0, 0, 0], [0, 0, 1], [2, 3, 4]])  # oldest to newest


def test_flattened_transitions_never_cross_episodes():
    eps = [_episode(1), _episode(2)]
    tb = all_transitions(eps, 3)
    for stacked in (tb.image, tb.next_image):
        assert stacked.shape == (14, 4, 4, 9)
        ids = _blocks(stacked, 3)
        assert (ids == ids[:, :1]).all()                          # one id per stack
        np.testing.assert_array_equal(ids[:, 0], [1] * 7 + [2] * 7)


def test_window_stack_marks_partial_history():
    image = jnp.asarray(_ramp(6))[None]                           # [1, 6, 2, 2, 3]
    is_first = jnp.asarray([[False, False, False, True, False, False]])
    out, full = stack_window_frames(image, is_first, 3)
    assert out.shape == (1, 6, 2, 2, 9) and out.dtype == jnp.uint8
    np.testing.assert_array_equal(np.asarray(full), [[False, False, True, True, True, True]])
    np.testing.assert_array_equal(
        _blocks(np.asarray(out), 3)[0], [[0, 0, 0], [0, 0, 1], [0, 1, 2], [3, 3, 3], [3, 3, 4], [3, 4, 5]])


def test_window_stack_of_a_whole_episode_matches_the_episode_stack():
    image = _ramp(7)
    is_first = np.zeros((1, 7), bool)
    is_first[0, 0] = True
    out, full = stack_window_frames(jnp.asarray(image)[None], jnp.asarray(is_first), 3)
    assert bool(full.all())
    np.testing.assert_array_equal(np.asarray(out)[0], stack_episode_frames(image, np.arange(7), 3))


def test_frame_stack_1_is_unchanged():
    eps = [_episode(1), _episode(2)]
    eps[1]["image"] = np.random.default_rng(0).integers(0, 256, (8, 4, 4, 3), dtype=np.uint8)
    eps[1]["reward"] = np.arange(8, dtype=np.float32)
    got = all_transitions(eps, 1)
    want = [np.concatenate([e[k][s] for e in eps]) for k, s in (
        ("image", slice(0, -1)), ("action", slice(1, None)), ("reward", slice(1, None)),
        ("discount", slice(1, None)), ("image", slice(1, None)))]
    for g, w in zip(got, want):
        np.testing.assert_array_equal(g, w)
    for g, d in zip(all_transitions(eps), got):                   # frame_stack defaults to 1
        np.testing.assert_array_equal(g, d)


def test_sampled_stacked_transitions_are_rows_of_all_transitions():
    eps = [_episode(1), _episode(2)]
    eps[0]["image"] = np.random.default_rng(1).integers(0, 256, (8, 4, 4, 3), dtype=np.uint8)
    eps[1]["image"] = np.random.default_rng(2).integers(0, 256, (8, 4, 4, 3), dtype=np.uint8)
    allt = all_transitions(eps, 3)
    b = sample_transitions(eps, 16, np.random.default_rng(0), frame_stack=3)
    assert b.image.shape == (16, 4, 4, 9) and b.next_image.shape == (16, 4, 4, 9)
    rows = {(x.tobytes(), y.tobytes()) for x, y in zip(allt.image, allt.next_image)}
    assert all((x.tobytes(), y.tobytes()) in rows for x, y in zip(b.image, b.next_image))


def test_fold_frames_on_device_equals_the_host_stack():
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, (9, 5, 4, 3), dtype=np.uint8)
    idx = np.array([0, 1, 2, 8, 5, 5])                            # includes episode-start clamping and a repeat
    for k in (1, 2, 3):
        gathered = gather_episode_frames(image, idx, k)
        assert gathered.shape == (6, k, 5, 4, 3) and gathered.dtype == np.uint8
        folded = fold_frames(jnp.asarray(gathered))
        assert folded.shape == (6, 5, 4, 3 * k) and folded.dtype == jnp.uint8
        np.testing.assert_array_equal(np.asarray(folded), stack_episode_frames(image, idx, k))


def test_fold_frames_keeps_leading_axes():
    x = np.random.default_rng(4).integers(0, 256, (2, 3, 3, 4, 4, 3), dtype=np.uint8)   # [B, T, k, H, W, 3]
    want = np.stack([np.stack([stack_episode_frames(x[b, t], np.array([2]), 3)[0] for t in range(3)])
                     for b in range(2)])
    np.testing.assert_array_equal(np.asarray(fold_frames(jnp.asarray(x))), want)


def test_unfolded_samples_fold_to_the_folded_samples():
    eps = [_episode(1), _episode(2)]
    eps[0]["image"] = np.random.default_rng(1).integers(0, 256, (8, 4, 4, 3), dtype=np.uint8)
    eps[1]["image"] = np.random.default_rng(2).integers(0, 256, (8, 4, 4, 3), dtype=np.uint8)
    for k in (1, 3):
        raw = sample_transitions(eps, 16, np.random.default_rng(0), frame_stack=k, fold=False)
        ref = sample_transitions(eps, 16, np.random.default_rng(0), frame_stack=k)
        assert raw.image.shape == (16, k, 4, 4, 3) and raw.next_image.shape == (16, k, 4, 4, 3)
        np.testing.assert_array_equal(np.asarray(fold_frames(jnp.asarray(raw.image))), ref.image)
        np.testing.assert_array_equal(np.asarray(fold_frames(jnp.asarray(raw.next_image))), ref.next_image)
        for a, b in zip(raw[1:4], ref[1:4]):
            np.testing.assert_array_equal(a, b)
