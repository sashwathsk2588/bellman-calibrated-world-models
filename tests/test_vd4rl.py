import numpy as np
import pytest

from bcwm.data.vd4rl import (
    all_transitions,
    load_episodes,
    resolve_dir,
    sample_sequences,
    sample_transitions,
    split_episodes,
)


def test_alias_mixed_to_medium_replay(tmp_path):
    p = tmp_path / "main/cheetah_run/medium_replay/64px"; p.mkdir(parents=True)
    assert resolve_dir(tmp_path, "cheetah_run", "mixed") == p


def test_resolve_prefers_exact_name(tmp_path):
    p = tmp_path / "main/cheetah_run/mixed/64px"; p.mkdir(parents=True)
    (tmp_path / "main/cheetah_run/medium_replay/64px").mkdir(parents=True)
    assert resolve_dir(tmp_path, "cheetah_run", "mixed") == p


def test_resolve_missing_names_every_path(tmp_path):
    with pytest.raises(FileNotFoundError) as ei:
        resolve_dir(tmp_path, "cheetah_run", "mixed")
    msg = str(ei.value)
    assert "main/cheetah_run/mixed/64px" in msg and "main/cheetah_run/medium_replay/64px" in msg
    with pytest.raises(FileNotFoundError, match="main/cheetah_run/medium/64px"):
        resolve_dir(tmp_path, "cheetah_run", "medium")


def test_missing_key_raises(synthetic_dataset_missing_reward):
    with pytest.raises(KeyError, match="reward"):
        load_episodes(synthetic_dataset_missing_reward, 2, expected_len=None)


def test_is_terminal_derived(synthetic_dataset):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    assert all((e["is_terminal"] == (e["discount"] == 0)).all() for e in eps)
    assert any(e["is_terminal"].any() for e in eps)


def test_loaded_episode_layout(synthetic_dataset):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    assert len(eps) == 6
    e = eps[0]
    assert e["image"].shape == (21, 64, 64, 3) and e["image"].dtype == np.uint8
    assert e["is_first"][0] and e["is_last"][-1] and e["is_first"].sum() == 1
    assert isinstance(e["_file"], str) and e["_file"].endswith(".npz")
    assert [x["_file"] for x in eps] == sorted(x["_file"] for x in eps)


def test_episode_length_check(synthetic_dataset):
    with pytest.raises(ValueError, match="action_repeat"):
        load_episodes(synthetic_dataset, 2, expected_len=500)


def test_episode_length_default_and_accepts_plus_one(synthetic_dataset):
    with pytest.raises(ValueError, match="action_repeat"):
        load_episodes(synthetic_dataset, 2)  # default expects 500
    assert len(load_episodes(synthetic_dataset, 2, expected_len=19)) == 6  # 20 == 19 + 1
    assert len(load_episodes(synthetic_dataset, 2, expected_len=20)) == 6


def test_split_is_by_episode(synthetic_dataset):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    tr, ho = split_episodes(eps, 0.34, seed=0)
    assert {e["_file"] for e in tr}.isdisjoint({e["_file"] for e in ho}) and len(ho) == 2
    assert len(tr) + len(ho) == len(eps)


def test_split_deterministic_given_seed(synthetic_dataset):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    names = lambda es: [e["_file"] for e in es]
    a, b = split_episodes(eps, 0.34, seed=3), split_episodes(list(reversed(eps)), 0.34, seed=3)
    assert names(a[1]) == names(b[1]) and names(a[0]) == names(b[0])
    assert any(names(split_episodes(eps, 0.34, seed=s)[1]) != names(a[1]) for s in range(10))


def test_sequences_never_cross_episodes(synthetic_dataset):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    b = sample_sequences(eps, batch=64, length=8, rng=np.random.default_rng(0))
    assert b.image.shape == (64, 8, 64, 64, 3)
    assert not b.is_last[:, :-1].any()
    assert not b.is_first[:, 1:].any()


def test_sequences_cover_full_start_range(synthetic_dataset):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    b = sample_sequences(eps, batch=512, length=8, rng=np.random.default_rng(0))
    # starts in [0, 21 - 8]: windows beginning at the episode start and ending at its end occur
    assert b.is_first[:, 0].any() and b.is_last[:, -1].any()
    assert b.action.shape == (512, 8, 2) and b.reward.shape == (512, 8)
    assert b.is_first.dtype == bool and b.is_last.dtype == bool


def test_sequence_too_long_raises(synthetic_dataset):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    with pytest.raises(ValueError, match="length"):
        sample_sequences(eps, batch=2, length=22, rng=np.random.default_rng(0))


def test_transition_alignment(synthetic_dataset):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    t, e = all_transitions(eps), eps[0]
    np.testing.assert_array_equal(t.action[0], e["action"][1])
    np.testing.assert_allclose(t.reward[0], e["reward"][1])
    np.testing.assert_array_equal(t.next_image[0], e["image"][1])
    np.testing.assert_array_equal(t.image[0], e["image"][0])
    assert len(t.action) == 6 * 20
    np.testing.assert_array_equal(t.image[20], eps[1]["image"][0])  # no cross-episode pairing


def test_sample_transitions_are_real_transitions(synthetic_dataset):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    allt = all_transitions(eps)
    b = sample_transitions(eps, batch=32, rng=np.random.default_rng(0))
    assert b.image.shape == (32, 64, 64, 3) and b.action.shape == (32, 2) and b.reward.shape == (32,)
    keys = {(x.tobytes(), y.tobytes()) for x, y in zip(allt.image, allt.next_image)}
    assert all((x.tobytes(), y.tobytes()) in keys for x, y in zip(b.image, b.next_image))
    # the reward formula links action and reward: reward = -|a - 0.5|^2
    np.testing.assert_allclose(b.reward, -np.sum((b.action - 0.5) ** 2, -1), atol=1e-5)
