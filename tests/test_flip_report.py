"""bcwm.pipeline.flip_report on synthetic rows where the flip rate drives the mean gap: the pre-registered
statistic is unchanged, the post-hoc ones separate flips, and the two parts are labelled."""
import math
import re

import numpy as np
import pytest

from test_pilot import make_report

from bcwm.eval import flips
from bcwm.eval.diagnostic import KEYS, rho_diff_ci, rho_diff_ci_clustered, spearman_ci
from bcwm.eval.flips import TORSO_KEY, flip_columns
from bcwm.pipeline import flip_report
from bcwm.pipeline.flip_report import (VIEWS, _md_cell, build_flip_report, corr_stats, flip_summary,
                                       partial_rank_corr, partial_rho_diff_ci, rho_diff_stats,
                                       run_cluster_labels)


def synthetic_rows(n_runs=6, per_run=10, seed=0):
    """Latent error tracks the flip rate (which dominates `gap`); Bellman error tracks `gap_unflipped`."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_runs):
        arm, s = ("ours", "ensemble")[g % 2], g // 2
        for c in range(per_run):
            n_flipped = int(rng.integers(0, 7))
            flip = n_flipped / 10
            gu = float(rng.normal(2.0, 1.0))
            row = {k: float(rng.normal()) for k in KEYS}
            row.update(arm=arm, seed=s, step=(c + 1) * 25000,
                       oracle_latent_err=flip + 0.05 * float(rng.normal()),
                       oracle_bellman_err=gu + 0.2 * float(rng.normal()),
                       oracle_bellman_err_unflipped=gu + 0.2 * float(rng.normal()),
                       oracle_latent_err_unflipped=float(rng.normal()),
                       gap=gu * (1 - flip) + 40.0 * flip, gap_unflipped=gu, flip_rate=flip,
                       n_flipped=n_flipped, n_eval_episodes=10, flip_source="torso", flip_rule="rule-x")
            rows.append(row)
    return rows


def _cell_seps(row: str) -> int:
    r"""Cell separators = pipes NOT backslash-escaped. A `\|` renders as a literal pipe inside a cell."""
    return len(re.findall(r"(?<!\\)\|", row))


def test_preregistered_statistic_is_exactly_rho_diff_ci_on_the_same_rows():
    rows = synthetic_rows()
    s = rho_diff_stats(rows, "gap", n_boot=200)
    x1, x2, y = ([r[k] for r in rows] for k in ("oracle_bellman_err", "oracle_latent_err", "gap"))
    assert s["row"] == rho_diff_ci(x1, x2, y, 200)
    assert s["clustered"] == rho_diff_ci_clustered(x1, x2, y, [f"{r['arm']}/s{r['seed']}" for r in rows], 200)
    assert s["n"] == 60 and s["runs"] == 6 and s["dropped"] == 0


def test_separating_flips_reverses_the_sign_on_this_construction():
    rows = synthetic_rows()
    assert rho_diff_stats(rows, "gap", 200)["row"][0] < 0              # latent wins on the flip-driven gap
    assert rho_diff_stats(rows, "gap_unflipped", 200)["row"][0] > 0.5  # Bellman wins once flips are removed
    assert corr_stats(rows, "oracle_latent_err", "flip_rate", 200)["clustered"][0] > 0.8


def test_null_gap_unflipped_rows_are_dropped_and_counted():
    rows = synthetic_rows()
    for r in rows[:7]:
        r["gap_unflipped"] = None          # every episode flipped -> NaN -> null in the jsonl row
    s = rho_diff_stats(rows, "gap_unflipped", 100)
    assert s["n"] == 53 and s["dropped"] == 7
    assert rho_diff_stats(rows, "gap", 100)["n"] == 60   # the pre-registered statistic is unaffected


def test_report_labels_preregistered_before_post_hoc():
    text = build_flip_report(synthetic_rows(), n_boot=100)
    pre, post = text.index("PRE-REGISTERED"), text.index("POST-HOC (not pre-registered")
    assert pre < post
    assert "ρ(oracle_bellman_err, gap) − ρ(oracle_latent_err, gap)" in text[pre:post]
    assert f"| {_md_cell(VIEWS['unflipped'][0])} |" in text[post:]
    assert f"| {_md_cell(VIEWS['covariate'][0])} |" in text[post:]
    assert "diag_win" in text[pre:post] and "diag_win" not in text[post:]
    for k in (*KEYS, "gap"):
        assert f"| {k} |" in text[post:]
    assert "rule: rule-x" in text and "signal: torso" in text
    assert "n/a" not in text and "insufficient" not in text   # every CI computed: no silently swallowed error


def test_post_hoc_only_mode_and_rows_without_flip_columns():
    text = build_flip_report(synthetic_rows(), n_boot=50, include_preregistered=False)
    assert "PRE-REGISTERED" not in text and "POST-HOC" in text
    old = [{k: v for k, v in r.items() if k not in ("flip_rate", "gap_unflipped")} for r in synthetic_rows()]
    text = build_flip_report(old, n_boot=50)
    assert "No row has flip columns" in text and "PRE-REGISTERED" in text


def test_insufficient_data_and_single_run():
    assert "insufficient data" in build_flip_report(synthetic_rows(n_runs=1, per_run=2), n_boot=20)
    one_run = synthetic_rows(n_runs=1, per_run=10)
    s = rho_diff_stats(one_run, "gap", 50)
    assert s["row"] is not None and s["clustered"] is None   # one run cannot be cluster-resampled
    assert "n/a (need at least 2 groups" in build_flip_report(one_run, n_boot=50)


def test_clustered_ci_groups_rows_by_run_identity():
    """The cluster label the clustered CI is built on is the run identity (arm, seed): one cluster per distinct
    run, and two rows of the same run always share a label. Closes the rulings-ledger reading "no test pins the
    cluster labels passed to the clustered CI" (cited by text: the line differs between branches). Without
    this, a label that silently dropped `seed` (pooling two runs) or `arm` would not have been caught."""
    rows = synthetic_rows(n_runs=6, per_run=10)
    labels = run_cluster_labels(rows)                        # the call flip_report itself makes
    expected = {(r["arm"], r["seed"]) for r in rows}
    assert len(labels) == len(rows)                          # one label per row, as `_cluster_rows` requires
    assert len(set(labels)) == len(expected) == 6
    by_label: dict = {}
    for r, l in zip(rows, labels):
        by_label.setdefault(l, set()).add((r["arm"], r["seed"]))
    assert all(len(v) == 1 for v in by_label.values()), by_label   # no label ever mixes two runs
    # The format is NOT numerically load-bearing: `_cluster_rows` groups by label identity and returns row
    # indices, so the text never enters a computation and `ours-0` would give identical numbers. It is pinned
    # because `test_preregistered_statistic_is_exactly_rho_diff_ci_on_the_same_rows` hard-codes this format
    # while claiming to compare "the call flip_report makes": if the format changed, that test would stay
    # green while silently no longer testing the module's own labels. `scripts/rescore_flips.py` (:100, :117)
    # rebuilds the same string with no shared constant, so one pin serves both.
    assert labels == [f"{r['arm']}/s{r['seed']}" for r in rows]
    assert all(isinstance(l, str) for l in labels)           # strings: `_cluster_rows` splits tuple labels apart


def test_one_run_leaves_the_clustered_ci_undefined():
    """One contributing run must leave the clustered interval undefined with a stated reason while the row
    bootstrap still returns a number, so a report can never show a pass beside a silently undefined honest CI."""
    rows = synthetic_rows(n_runs=1, per_run=10)
    stats = rho_diff_stats(rows, "gap", 50)
    assert stats["runs"] == 1 and len(set(run_cluster_labels(rows))) == 1
    assert stats["clustered"] is None                        # the clustered interval does not exist at all
    assert stats["clustered_why"] and "group" in stats["clustered_why"].lower()
    assert stats["row"] is not None and all(math.isfinite(v) for v in stats["row"])
    assert stats["why"] is None                              # the row bootstrap's own reason stays empty
    assert f"n/a ({stats['clustered_why']})" in build_flip_report(rows, n_boot=50)   # surfaced, not a bare n/a


def test_pilot_report_appends_post_hoc_section_after_the_verdict(tmp_path):
    flips = {"flip_rate": 0.2, "gap_unflipped": 1.0, "n_flipped": 2, "n_eval_episodes": 10,
             "flip_source": "torso", "flip_rule": "r"}
    text = make_report(tmp_path, **{arm: flips for arm in ("ours", "ensemble", "base")})
    assert "**Verdict: CONTINUE**" in text                       # the verdict is untouched
    assert text.index("**Verdict:") < text.index("## Watch") < text.index("## Post-hoc: diagnostic with flips")
    assert "PRE-REGISTERED" not in text


def test_pilot_report_without_flip_columns_says_so(tmp_path):
    assert "No row has flip columns" in make_report(tmp_path)


# --------------------------------------------------------------------------- separation: synthetic proofs
def _covers_zero(ci) -> bool:
    return ci[1] <= 0 <= ci[2]


def flip_driven_rows(n_runs=6, per_run=20, seed=1):
    """The gap is driven ENTIRELY by flips: a flipped episode's gap is ~40, an unflipped one's is N(2, 1)
    independent of every error. Bellman error (all episodes) rises with the flip rate, as off-distribution
    on-its-back states would make it; latent error is noise. Errors on unflipped episodes are noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_runs):
        for c in range(per_run):
            n_flipped = 0 if rng.random() < 0.4 else int(rng.integers(1, 7))
            flip, gu = n_flipped / 10, float(rng.normal(2.0, 1.0))
            row = {k: float(rng.normal()) for k in KEYS}
            row.update(arm=("ours", "ensemble")[g % 2], seed=g // 2, step=(c + 1) * 25000,
                       oracle_bellman_err=float(np.exp(3 * flip) + 0.05 * rng.normal()),
                       oracle_latent_err=float(rng.normal()),
                       oracle_bellman_err_unflipped=float(rng.normal()),
                       oracle_latent_err_unflipped=float(rng.normal()),
                       gap=gu * (1 - flip) + 40.0 * flip, gap_unflipped=gu, flip_rate=flip,
                       n_flipped=n_flipped, n_eval_episodes=10, flip_source="torso", flip_rule="r")
            rows.append(row)
    return rows


def test_partial_rank_corr_equals_correlation_of_rank_residuals():
    from scipy import stats
    rng = np.random.default_rng(3)
    z = rng.integers(0, 5, 80).astype(float)
    x, y = z + rng.normal(size=80), z ** 2 + rng.normal(size=80)
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    A = np.c_[np.ones_like(rz), rz]
    res = [r - A @ np.linalg.lstsq(A, r, rcond=None)[0] for r in (rx, ry)]
    assert partial_rank_corr(x, y, z) == pytest.approx(np.corrcoef(*res)[0, 1], abs=1e-10)


def test_partial_with_constant_covariate_is_the_plain_rho():
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=30), rng.normal(size=30)
    assert partial_rank_corr(x, y, np.zeros(30)) == pytest.approx(spearman_ci(x, y, 10)[0])
    assert partial_rho_diff_ci(x, y, y, np.zeros(30), n_boot=50)[0] == pytest.approx(
        rho_diff_ci(x, y, y, 50)[0])


def test_flip_driven_gap_fools_the_preregistered_statistic_but_every_separated_view_is_null():
    s = flip_summary(flip_driven_rows(), n_boot=500)
    allr = s["all"]["row"]
    assert allr[0] > 0.5 and allr[1] > 0              # spurious: Bellman "wins" only through the flip rate
    assert s["all"]["clustered"][1] > 0
    for view in ("unflipped", "covariate", "strat_none"):
        for ci in ("row", "clustered"):
            assert _covers_zero(s[view][ci]), (view, ci, s[view][ci])
            assert abs(s[view][ci][0]) < 0.2, (view, ci, s[view][ci])
    assert s["strat_none"]["filtered"] > 0 and s["strat_none"]["n"] + s["strat_none"]["filtered"] == 120


def test_a_real_bellman_signal_survives_every_separated_view():
    s = flip_summary(synthetic_rows(n_runs=6, per_run=20), n_boot=500)
    assert s["all"]["row"][0] < 0                       # the flip-driven gap hides it in the pooled statistic
    for view in ("unflipped", "covariate", "strat_none"):
        for ci in ("row", "clustered"):
            assert s[view][ci][1] > 0, (view, ci, s[view][ci])


def test_flip_summary_all_view_is_exactly_the_preregistered_statistic():
    rows = flip_driven_rows()
    assert flip_summary(rows, 100)["all"] == rho_diff_stats(rows, "gap", 100)


def test_report_has_the_views_table():
    text = build_flip_report(flip_driven_rows(), n_boot=100)
    post = text[text.index("POST-HOC"):]
    for label, *_ in VIEWS.values():
        assert f"| {_md_cell(label)} |" in post
    assert "| oracle_bellman_err_unflipped |" in post
    assert "n/a" not in text and "insufficient" not in text


def test_covariate_row_cell_count_matches_header():
    """A label containing a markdown pipe must not add a cell (flip_report.py:59 -> :189)."""
    md = build_flip_report(synthetic_rows())
    lines = [l for l in md.splitlines() if l.startswith("|")]
    header = next(l for l in lines if "metric" in l or "view" in l)
    n = _cell_seps(header)
    for row in lines:
        if "covariate" in row:
            assert _cell_seps(row) == n, f"covariate row has {_cell_seps(row)} cells, header has {n}"
            assert r"\|" in row          # and the pipe survives as escaped literal text, not stripped


def test_corr_row_cell_count_matches_header_when_the_reason_has_a_pipe(monkeypatch):
    """A clustered_why containing a markdown pipe must not add a cell to the rho-vs-flip_rate table
    (`_corr_cell`). Not reachable today (no ValueError message carries a pipe), so the clustered CI is made to
    fail with one: the reason then travels the real `corr_stats` -> `_safe` -> `_corr_cell` path."""
    def fail(*_a, **_k):
        raise ValueError("fake reason | with a pipe")
    monkeypatch.setattr(flip_report, "spearman_ci_clustered", fail)
    lines = build_flip_report(synthetic_rows(), n_boot=50).splitlines()
    h = next(i for i, l in enumerate(lines) if l.startswith("| metric |"))
    n = _cell_seps(lines[h])
    rows = []
    for l in lines[h + 2:]:                                  # the table body: up to the first non-table line
        if not l.startswith("|"):
            break
        rows.append(l)
    assert len(rows) == len(KEYS) + 3                        # KEYS, the two unflipped keys, gap
    for row in rows:
        assert "fake reason" in row                          # the reason did reach this row
        assert _cell_seps(row) == n, f"corr row has {_cell_seps(row)} separators, header has {n}: {row}"
        assert r"\|" in row          # and the pipe survives as escaped literal text, not stripped


def _episode(kind: str, n=200) -> dict:
    """upright (zz ~0.95), on its back (zz -1 after step 50), or reared near-vertical stuck (zz ~0.07)."""
    zz = np.full(n, 0.95, np.float32)
    if kind == "back":
        zz[50:] = -1.0
    elif kind == "rear":
        zz[50:] = 0.07
    reward = np.where(zz > 0.3, 1.0, 0.01).astype(np.float32)
    return {"reward": reward, TORSO_KEY: zz}


def _rows_from_episodes(seed=5, n_runs=6, per_run=20):
    """Checkpoint rows built from synthetic episodes through `flip_columns`: a flipped episode's gap is 40
    (half the flips are the reared-vertical stuck pose), an unflipped one's is N(2, 1) noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_runs):
        for c in range(per_run):
            n_flip = 0 if rng.random() < 0.4 else int(rng.integers(1, 7))
            kinds = ["back" if i % 2 else "rear" for i in range(n_flip)] + ["up"] * (10 - n_flip)
            eps = [_episode(k) for k in kinds]
            gaps = [40.0 if k != "up" else float(rng.normal(2, 1)) for k in kinds]
            row = flip_columns(eps, gaps)
            row.update(arm=f"a{g % 2}", seed=g // 2, step=c, gap=float(np.mean(gaps)),
                       oracle_bellman_err=float(np.exp(3 * row["flip_rate"]) + 0.05 * rng.normal()),
                       oracle_latent_err=float(rng.normal()),
                       oracle_bellman_err_unflipped=float(rng.normal()),
                       oracle_latent_err_unflipped=float(rng.normal()))
            rows.append(row)
    return rows


def test_from_episodes_the_detector_catches_the_stuck_pose_and_the_unflipped_view_is_null():
    rows = _rows_from_episodes()
    assert all(r["gap_unflipped"] < 10 for r in rows)          # no 40-gap episode leaked into gap_unflipped
    s = flip_summary(rows, n_boot=500)
    assert s["all"]["row"][1] > 0
    assert _covers_zero(s["unflipped"]["row"]) and _covers_zero(s["unflipped"]["clustered"])


def test_a_zz_below_zero_rule_would_miss_the_stuck_pose(monkeypatch):
    monkeypatch.setattr(flips, "ZZ_MAX", 0.0)
    rows = _rows_from_episodes()
    assert any(r["gap_unflipped"] > 10 for r in rows)          # reared-vertical flips leak into gap_unflipped
