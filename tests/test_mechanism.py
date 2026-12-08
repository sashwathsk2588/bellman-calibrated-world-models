"""bcwm.eval.diagnostic, mechanism-check statistics (post-hoc; read against ruling R16): truncation at the first
failing step, the support-only length and the 0.8 cap on the target, per-episode kept-error sums, the paired episode
bootstrap with its insufficient-data flag, overlap and the verdict. Threshold matching itself reuses
`recalib.matched_threshold` and is tested with the script. NumPy inputs only: no world model, no JAX compilation,
no simulator."""
import math

import numpy as np
import pytest

from bcwm.eval.diagnostic import (capped_target, episode_kept_sums, horizon_scores, jaccard, kept_lengths, kept_mask,
                                  overall_verdict, paired_diff_ci, run_passes, support_only_length)

T, F = True, False


def test_kept_lengths_stop_at_first_failure():
    scores = np.array([[0, 0, 5, 0], [9, 0, 0, 0]], np.float64)
    support = np.ones((2, 4), bool)
    np.testing.assert_array_equal(kept_lengths(scores, support, 1.0), [2, 0])   # later passing steps don't count
    cut = support.copy()
    cut[0, 1] = False
    np.testing.assert_array_equal(kept_lengths(scores, cut, 1.0), [1, 0])       # the support gate cuts too
    scores[0, 0] = np.inf                    # the conformal upper bound can be +inf (calib/estimator.py)
    np.testing.assert_array_equal(kept_lengths(scores, support, 1.0), [0, 0])
    np.testing.assert_array_equal(kept_lengths(scores, support, np.inf), [0, 4])  # never passes, even at +inf


def test_kept_mask_shape_and_cut():
    np.testing.assert_array_equal(kept_mask(np.array([0, 2]), 3), [[F, F, F], [T, T, F]])


def test_horizon_scores_mean_length_continuous():
    """`k - u_i`: a fractional per-window horizon, so mean length moves continuously with the threshold."""
    scores = horizon_scores(1000, 5, seed=0)
    support = np.ones((1000, 5), bool)
    m20 = kept_lengths(scores, support, 2.0).mean()
    m25 = kept_lengths(scores, support, 2.5).mean()
    assert abs((m25 - m20) - 0.5) <= 0.06


def test_support_only_length():
    assert support_only_length(np.array([[T, T, F], [T, T, T]])) == pytest.approx(2.5)


def test_cap_applies_when_target_exceeds_support():
    """L = min(logged mean_len, 0.8 x L_support): a closed-loop L the open-loop support gate can't reach is capped
    and flagged, and the signals still have room to choose."""
    target, capped = capped_target(4.47, 4.0)
    assert target == pytest.approx(3.2) and capped is True   # Python bool: the flag goes into the CSV / JSON
    target, capped = capped_target(2.5, 4.0)
    assert target == pytest.approx(2.5) and capped is False


def test_episode_kept_sums():
    err = np.array([[1, 2], [3, 4], [5, 6]], np.float64)
    mask = np.array([[T, F], [T, T], [F, F]])
    sums, counts = episode_kept_sums(err, mask, np.array([0, 0, 1]), 2)
    np.testing.assert_array_equal(sums, [8, 0])
    np.testing.assert_array_equal(counts, [3, 0])


def _ckpt(rng, n_eps, mu_a, mu_b):
    """(sums_a, counts_a, sums_b, counts_b) for one checkpoint: per-step errors N(mu, 0.2), 5-14 kept steps per
    episode, counts drawn separately for each signal (they keep different steps)."""
    ca, cb = rng.integers(5, 15, n_eps), rng.integers(5, 15, n_eps)
    sa = np.array([rng.normal(mu_a, 0.2, c).sum() for c in ca])
    sb = np.array([rng.normal(mu_b, 0.2, c).sum() for c in cb])
    return sa, ca.astype(np.float64), sb, cb.astype(np.float64)


def test_paired_ci_brackets_a_clear_difference():
    rng = np.random.default_rng(2)
    ckpts = [_ckpt(rng, 40, 1.0, 0.5) for _ in range(2)]    # a = ensemble 1.0 per step, b = ours 0.5
    d, lo, hi, insufficient = paired_diff_ci(ckpts, n_boot=500, seed=0)
    assert abs(d - 0.5) < 0.05
    assert 0 < lo <= d <= hi
    assert insufficient is False                             # Python bool: it reaches the summary JSON


def test_paired_ci_zero_when_identical():
    s, c, _, _ = _ckpt(np.random.default_rng(3), 30, 1.0, 1.0)
    d, lo, hi, insufficient = paired_diff_ci([(s, c, s.copy(), c.copy())], n_boot=300, seed=0)
    assert d == 0
    assert lo <= 0 <= hi
    assert insufficient is False


def test_paired_ci_insufficient_data():
    """Only 1 of 20 episodes keeps any step: ~36% of draws ((19/20)^20) resample none of it, so d is NaN there,
    far above `MECH_MAX_NAN_FRAC`. The run is flagged, not raised, and its interval is NaN."""
    counts = np.zeros(20)
    counts[0] = 5.0
    sums_a, sums_b = counts * 1.0, counts * 0.5
    d, lo, hi, insufficient = paired_diff_ci([(sums_a, counts.copy(), sums_b, counts.copy())], n_boot=200, seed=0)
    assert insufficient is True
    assert math.isnan(lo) and math.isnan(hi)


def test_jaccard():
    a = np.array([[T, F], [T, T]])
    assert jaccard(a, a.copy()) == 1.0
    assert jaccard(np.array([T, F, T]), np.array([F, T, F])) == 0.0
    assert math.isnan(jaccard(np.zeros(4, bool), np.zeros(4, bool)))


def test_verdicts():
    assert run_passes(0.01, 0.5, 4, False) is True           # Python bool: `passes` goes into the summary JSON
    assert run_passes(0.0, 0.5, 4, False) is False           # CI lo must be strictly above 0
    assert run_passes(0.1, 0.9, 4, False) is False           # overlap must be strictly below MECH_OVERLAP_MAX
    assert run_passes(0.1, 0.5, 1, False) is False           # fewer than MECH_MIN_CKPTS usable checkpoints
    assert run_passes(0.1, 0.5, 4, True) is False            # insufficient data never passes
    assert overall_verdict([True, True], [0.5, 0.5]) == "pass"
    assert overall_verdict([True, False], [0.5, 0.5]) == "mixed"
    assert overall_verdict([False, False], [0.5, 0.5]) == "fail"
    assert overall_verdict([True, True], [0.5, 0.95]) == "fail"   # any overlap >= 0.9 fails the whole check
    assert overall_verdict([True], [0.5]) == "pass"               # the g2-only fallback
