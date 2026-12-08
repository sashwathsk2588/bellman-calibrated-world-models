"""scripts/mechanism_check.py: at matched rollout length, does the calibrated Bellman stop signal keep imagined steps
with lower realised Bellman-target error than ensemble disagreement? Read against ruling R16.

Fast tests use placeholder artifacts (`--dry-run` loads but never uses them) and hand-written summary JSONs. Slow
tests use a real tiny `ours` run (as `test_check_coverage.run`) plus a tiny dynamics ensemble cached at the `ours`
ensemble key, since `run_arm` caches one only for the `ensemble` arm."""
import csv
import importlib.util
import json
import math
import pickle
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from conftest import write_synthetic_dataset
from test_check_coverage import DATASET, FAKE_FLIPS, SEED, TASK, LongFakeEnv

from bcwm.agent import recalib
from bcwm.config import Config
from bcwm.data.vd4rl import load_episodes, resolve_dir, split_episodes
from bcwm.pipeline.artifacts import ArtifactCache
from bcwm.pipeline.run import METRICS_FILE, cache_keys, run_arm, run_stamp
from bcwm.stopping import StopSignal, train_dyn_ensemble


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "mechanism_check.py"
    spec = importlib.util.spec_from_file_location("mechanism_check_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sweep(cfg: Config) -> list[float]:
    """The report-only L sweep (spec §4.1), de-duplicated after adding H_max / 2."""
    return sorted({1, 2, 3, 4, cfg.H_max / 2})


def _err(capsys, tmp_path) -> str:
    """stderr with the tmp path removed: pytest names tmp_path after the test, so it can hold any word or digit."""
    return capsys.readouterr().err.replace(str(tmp_path), "<tmp>")


# --------------------------------------------------------------------------- fast: placeholder artifacts
def _fake_run(root: Path, mean_len_steps=(10, 20), ensemble=True) -> list[str]:
    """A run directory with checkpoints at steps 10 and 20 and `mean_len` rows only for `mean_len_steps`, stamped
    with Config.tiny()'s stamp, plus placeholder world-model / support / (ensemble) pickles at the `ours` cache keys.
    Returns the `--dry-run` argv."""
    cfg = Config.tiny()
    write_synthetic_dataset(root / "main" / TASK / DATASET / "64px")
    cache = ArtifactCache(root / "cache")
    keys = cache_keys(cfg, "ours", TASK, DATASET, SEED)
    for group in ("world_model", "support") + (("ensemble",) if ensemble else ()):
        path = cache.path(group, keys[group])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps({"placeholder": group}))
    out = root / "out"
    out.mkdir()
    stamp = run_stamp(cfg)
    with open(out / METRICS_FILE, "w") as f:
        for step in mean_len_steps:
            f.write(json.dumps({"task": TASK, "dataset": DATASET, "seed": SEED, "arm": "ours", "step": step,
                                "config_stamp": stamp, "mean_len": 1.5}) + "\n")
    for step in (10, 20):
        (out / f"ckpt_{step:07d}.pkl").write_bytes(pickle.dumps(
            {"step": step, "agent": "placeholder", "head": "placeholder", "calib": "placeholder", "threshold": 0.0}))
    return ["--task", TASK, "--dataset", DATASET, "--seed", str(SEED), "--data-root", str(root),
            "--cache-root", str(root / "cache"), "--run-dir", str(out), "--tiny", "--dry-run"]


def test_logged_mean_len_reads_the_step(tmp_path):
    (tmp_path / METRICS_FILE).write_text(
        '{"step": 10, "mean_len": 1.5}\n{"step": 20, "mean_len": 2.25}\n{"step": 30, "mean_len": 3.0}\n')
    mod = _script()
    assert mod.logged_mean_len(tmp_path, 20) == 2.25
    assert mod.logged_mean_len(tmp_path, 10) == 1.5


def test_missing_mean_len_is_exit_2(tmp_path, capsys):
    """Review focus: a checkpoint with no `mean_len` row is exit 2 naming the step, never a default L."""
    mod = _script()
    (tmp_path / METRICS_FILE).write_text('{"step": 10, "mean_len": 1.5}\n')
    with pytest.raises(ValueError, match="40"):
        mod.logged_mean_len(tmp_path, 40)
    ok = tmp_path / "ok"
    assert mod.main(_fake_run(ok)) == 0, _err(capsys, tmp_path)        # control: the placeholder run is complete
    capsys.readouterr()
    gap = tmp_path / "gap"
    assert mod.main(_fake_run(gap, mean_len_steps=(10,))) == 2         # ckpt_0000020 has no mean_len row
    assert re.search(r"\b20\b", _err(capsys, tmp_path))


def test_dry_run_missing_ensemble_is_exit_2(tmp_path, capsys):
    mod = _script()
    assert mod.main(_fake_run(tmp_path / "ok")) == 0, _err(capsys, tmp_path)   # control: everything cached
    capsys.readouterr()
    assert mod.main(_fake_run(tmp_path / "noens", ensemble=False)) == 2
    assert "ensemble" in _err(capsys, tmp_path)


def _summary(path: Path, passes: bool, overlap: float = 0.5, source: str = "policy") -> str:
    """A `--summary-json` file with every field the plan names."""
    path.write_text(json.dumps({
        "run_dir": str(path.parent / path.stem), "arm": "ours", "threshold_source": source,
        "d": 0.2 if passes else -0.1, "lo": 0.05 if passes else -0.3, "hi": 0.4 if passes else 0.1,
        "insufficient": False, "overlap": overlap, "n_usable": 4, "excluded_steps": [], "capped_steps": [],
        "passes": passes, "horizon_d": 0.1, "horizon_lo": -0.1, "horizon_hi": 0.3}))
    return str(path)


def test_combine_two_runs_mixed(tmp_path, capsys):
    a, b = _summary(tmp_path / "g2.json", True), _summary(tmp_path / "g3a.json", False)
    assert _script().main(["--combine", a, b]) == 0
    out = capsys.readouterr().out
    assert "runs: 2" in out and "fallback" not in out
    assert "VERDICT: mixed" in out


def test_combine_single_run_requires_fallback_flag(tmp_path, capsys):
    """Review focus: the g2-only fallback is never inferred from a missing JSON; it must be asked for."""
    a = _summary(tmp_path / "g2.json", True)
    mod = _script()
    assert mod.main(["--combine", a]) == 2
    assert "VERDICT" not in capsys.readouterr().out
    assert mod.main(["--combine", a, "--fallback"]) == 0
    out = capsys.readouterr().out
    assert "runs: 1 (fallback)" in out
    assert "VERDICT: pass" in out


def test_combine_refuses_heldout_json(tmp_path, capsys):
    """Thresholds fitted on held-out windows (`--no-policy`) answer a different question: never combined."""
    a = _summary(tmp_path / "g2.json", True)
    b = _summary(tmp_path / "g3a.json", True, source="heldout")
    assert _script().main(["--combine", a, b]) == 2
    assert "VERDICT" not in capsys.readouterr().out


def test_combine_refuses_duplicate_run_dirs(tmp_path, capsys):
    """One run's summary given twice (or two summaries of the same run directory) would count that run twice in
    the verdict: refused, exit 2."""
    a, b = _summary(tmp_path / "g2.json", True), _summary(tmp_path / "g2-again.json", True)
    same = json.loads(Path(a).read_text())["run_dir"]
    Path(b).write_text(json.dumps(json.loads(Path(b).read_text()) | {"run_dir": same}))
    assert _script().main(["--combine", a, b]) == 2
    assert "VERDICT" not in capsys.readouterr().out


# --------------------------------------------------------------------------- slow: a real tiny run + ensemble
@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A real tiny `ours` run (cached world model + support, checkpoints with a fitted head / calibrator), plus a tiny
    dynamics ensemble trained with `train_dyn_ensemble` and cached at `cache_keys(cfg, "ours", ...)["ensemble"]`."""
    tmp = tmp_path_factory.mktemp("mech")
    write_synthetic_dataset(tmp / "main" / TASK / DATASET / "64px")
    cfg = Config.tiny()
    mp = pytest.MonkeyPatch()
    mp.setattr(recalib, "N_SEGMENTS_TRAIN", 128)
    mp.setattr(recalib, "N_SEGMENTS_HELDOUT", 128)
    mp.setattr(recalib, "MATCH_BATCH", 64)
    try:
        run_arm(cfg, "ours", TASK, DATASET, SEED, tmp, tmp / "cache", tmp / "out",
                env_factory=LongFakeEnv, expected_len=None)
    finally:
        mp.undo()
    cache = ArtifactCache(tmp / "cache")
    keys = cache_keys(cfg, "ours", TASK, DATASET, SEED)

    def not_cached():
        raise AssertionError("run_arm should have cached the world model")
    wm = cache.get_or_build("world_model", keys["world_model"], not_cached)
    train_eps, _ = split_episodes(load_episodes(resolve_dir(tmp, TASK, DATASET), cfg.action_repeat, expected_len=None),
                                  cfg.heldout_frac, SEED)
    cache.get_or_build("ensemble", keys["ensemble"],
                       lambda: train_dyn_ensemble(cfg, wm, train_eps, jax.random.PRNGKey(SEED)))
    assert cache.path("ensemble", keys["ensemble"]).is_file()
    # The tiny run logs mean_len 0 (its gate keeps nothing), which would make L = 0 and every slow test vacuous:
    # nothing kept, jaccard NaN. Raise it so capped_target binds at 0.8 x the support-only length instead; every
    # other field (config_stamp, identity, ...) is left as run_arm wrote it.
    metrics = tmp / "out" / METRICS_FILE
    rows = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
    assert rows
    metrics.write_text("".join(json.dumps(r | {"mean_len": BIG_MEAN_LEN}) + "\n" for r in rows))
    return tmp


BIG_MEAN_LEN = 10.0     # > H_max: the logged L never binds, the 0.8 x support-only cap does


def _assert_not_vacuous(rows: list[dict]) -> None:
    """Some primary row keeps steps for ours and for the ensemble, at L > 0: otherwise a slow test passes on
    nothing kept (L = 0 makes every mask empty and jaccard NaN)."""
    primary = _primary(rows)
    assert any(float(r["L"]) > 0 for r in primary), sorted({r["L"] for r in primary})
    for sig in ("calibrated_bellman", "ensemble"):
        assert any(int(r["n_kept"]) > 0 for r in primary if r["signal"] == sig), (sig, "kept nothing")


def _argv(root, *extra):
    return ["--task", TASK, "--dataset", DATASET, "--seed", str(SEED), "--data-root", str(root),
            "--cache-root", str(root / "cache"), "--run-dir", str(root / "out"), "--tiny", "--no-policy",
            "--windows-per-episode", "8", "--n-boot", "50", *extra]


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:                       # csv module: match_warning may hold commas
        return list(csv.DictReader(f))


def _primary(rows: list[dict]) -> list[dict]:
    return [r for r in rows if int(r["sweep"]) == 0]       # sweep=1 rows are report-only


def _ckpt_steps(root: Path) -> list[int]:
    return sorted(int(p.name[5:12]) for p in (root / "out").glob("ckpt_*.pkl"))


@pytest.fixture
def fresh_jit(request):
    """Monkeypatching `StopSignal.score` must reach traced code: clear JAX's caches before the test runs the
    script, and again before the patch is undone, so no trace made under the patch leaks into another test."""
    jax.clear_caches()
    request.addfinalizer(jax.clear_caches)


@pytest.mark.slow
def test_writes_rows_per_step_set_signal(run, capsys, tmp_path):
    mod = _script()
    out = tmp_path / "mech.csv"
    assert mod.main(_argv(run, "--csv", str(out))) == 0, capsys.readouterr().err
    rows = _rows(out)
    _assert_not_vacuous(rows)
    for col in ("step", "set", "signal", "sweep", "L", "capped", "threshold", "threshold_source", "match_warning",
                "kept_err", "n_kept", "jaccard_vs_ours", "spearman_score_err"):
        assert col in rows[0], col
    primary = _primary(rows)
    assert tuple(mod.SIGNALS) == ("calibrated_bellman", "ensemble", "raw_bellman", "horizon")
    got = [(int(r["step"]), r["set"], r["signal"]) for r in primary]
    want = {(s, "heldout", sig) for s in _ckpt_steps(run) for sig in mod.SIGNALS}
    assert sorted(got) == sorted(want)                       # exactly one primary row per (step, set, signal)
    assert {r["threshold_source"] for r in primary} == {"heldout"}   # --no-policy: matched on held-out windows


@pytest.mark.slow
def test_ours_vs_ours_overlap_is_one(run, capsys, tmp_path, monkeypatch, fresh_jit):
    """The ensemble signal made to score exactly like ours (both kinds routed to one deterministic score): the two
    keep identical steps, so jaccard_vs_ours is 1 and the run cannot pass (overlap >= 0.9)."""
    orig = StopSignal.score

    def same(self, f, a, k):
        if self.kind in ("calibrated_bellman", "ensemble"):
            return (jnp.mean(jnp.asarray(f, jnp.float32) ** 2, axis=-1) + 0.1 * jnp.asarray(k, jnp.float32))
        return orig(self, f, a, k)
    monkeypatch.setattr(StopSignal, "score", same)
    mod = _script()
    out, js = tmp_path / "mech.csv", tmp_path / "summary.json"
    assert mod.main(_argv(run, "--csv", str(out), "--summary-json", str(js))) == 0, capsys.readouterr().err
    rows = _rows(out)
    _assert_not_vacuous(rows)
    ens = [r for r in _primary(rows) if r["signal"] == "ensemble"]
    assert ens and all(float(r["jaccard_vs_ours"]) == 1.0 for r in ens)
    assert json.loads(js.read_text())["passes"] is False


@pytest.mark.slow
def test_one_match_per_signal_per_checkpoint(run, capsys, tmp_path, monkeypatch):
    """Review focus 4: `matched_threshold` runs once per signal at the primary L, on the threshold-source windows,
    and that threshold is reused for every set and every bootstrap draw; the report-only sweep adds exactly one match
    per signal per sweep L. One checkpoint, so every call belongs to it. Calls are tagged by ORDER, not by target
    (the primary L can equal a sweep value): the checkpoint's 4 primary matches come first, the sweep's after."""
    calls = []
    orig = recalib.matched_threshold

    def counted(len_fn, target_mean_len, scores):
        calls.append(float(target_mean_len))
        return orig(len_fn, target_mean_len, scores)
    monkeypatch.setattr(recalib, "matched_threshold", counted)
    mod = _script()                                          # loaded after the patch, whatever its import style
    out = tmp_path / "mech.csv"
    step = _ckpt_steps(run)[-1]
    assert mod.main(_argv(run, "--steps", str(step), "--csv", str(out))) == 0, capsys.readouterr().err
    n_sig, sweep = len(mod.SIGNALS), _sweep(Config.tiny())
    assert len(calls) == n_sig + n_sig * len(sweep), calls
    primary, swept = calls[:n_sig], calls[n_sig:]
    assert len(set(primary)) == 1, primary                   # one L per checkpoint, shared by every signal
    assert len(swept) == n_sig * len(sweep)
    _assert_not_vacuous(_rows(out))
    rows = _primary(_rows(out))
    assert all(float(r["L"]) == pytest.approx(primary[0], abs=1e-6) for r in rows)   # the CSV's L is the matched one


@pytest.mark.slow
def test_infinite_scores_still_match(run, capsys, tmp_path, monkeypatch, fresh_jit):
    """Review focus 2: the conformal upper can be +inf. With ours' score +inf on every even step, matching must still
    end (finite threshold, or an endpoint fallback with a warning); a checkpoint whose match fell back is excluded."""
    orig = StopSignal.score

    def half_inf(self, f, a, k):
        s = orig(self, f, a, k)
        if self.kind == "calibrated_bellman":
            return jnp.where(jnp.asarray(k) % 2 == 0, jnp.inf, s).astype(s.dtype)
        return s
    monkeypatch.setattr(StopSignal, "score", half_inf)
    mod = _script()
    out, js = tmp_path / "mech.csv", tmp_path / "summary.json"
    assert mod.main(_argv(run, "--csv", str(out), "--summary-json", str(js))) == 0, capsys.readouterr().err
    rows = _rows(out)
    _assert_not_vacuous(rows)
    ours = [r for r in _primary(rows) if r["signal"] == "calibrated_bellman"]
    assert ours
    for r in ours:
        assert math.isfinite(float(r["threshold"])) or r["match_warning"] != "", r
    warned = {int(r["step"]) for r in ours if r["match_warning"] != ""}
    assert warned <= set(json.loads(js.read_text())["excluded_steps"])


# --------------------------------------------------------------------------- slow: the policy path (decides B)
def _policy_run(run, tmp_path, *extra):
    """main() WITHOUT --no-policy: 2 evaluation episodes per checkpoint in `LongFakeEnv` (16 steps, enough for
    burn_in + H_max + 1), split by `FAKE_FLIPS` (alternate episodes flipped: one in each half)."""
    argv = [a for a in _argv(run, "--eval-episodes", "2", *extra) if a != "--no-policy"]
    return _script().main(argv, env_factory=LongFakeEnv, flip_fns=FAKE_FLIPS)


@pytest.mark.slow
def test_policy_path_rows_and_summary(run, capsys, tmp_path):
    out, js = tmp_path / "mech.csv", tmp_path / "summary.json"
    assert _policy_run(run, tmp_path, "--csv", str(out), "--summary-json", str(js)) == 0, capsys.readouterr().err
    _assert_not_vacuous(_rows(out))
    primary = _primary(_rows(out))
    signals = _script().SIGNALS
    got = {(int(r["step"]), r["set"], r["signal"]) for r in primary}
    for step in _ckpt_steps(run):
        for name in ("heldout", "policy", "policy_flipped", "policy_unflipped"):
            for sig in signals:
                assert (step, name, sig) in got, (step, name, sig)
    assert len(got) == len(primary)                          # one primary row per (step, set, signal)
    assert {r["threshold_source"] for r in primary} == {"policy"}   # thresholds fitted on the policy windows
    summary = json.loads(js.read_text())
    assert summary["threshold_source"] == "policy"
    capsys.readouterr()
    assert _script().main(["--combine", str(js), "--fallback"]) == 0    # the real summary is a valid combine input
    out_text = capsys.readouterr().out
    assert "runs: 1 (fallback)" in out_text and "VERDICT: " in out_text


@pytest.mark.slow
def test_policy_flip_split_partitions(run, capsys, tmp_path):
    """The split subsets the policy windows under the policy thresholds, so flipped + unflipped kept steps add up to
    the policy set's, for every (step, signal), the sweep rows included."""
    out = tmp_path / "mech.csv"
    assert _policy_run(run, tmp_path, "--csv", str(out)) == 0, capsys.readouterr().err
    rows = _rows(out)
    _assert_not_vacuous(rows)
    by = {(r["step"], r["sweep"], r["L"], r["signal"], r["set"]): int(r["n_kept"]) for r in rows}
    keys = {k[:4] for k in by if k[4] == "policy"}
    assert keys
    for k in keys:
        assert by[(*k, "policy_flipped")] + by[(*k, "policy_unflipped")] == by[(*k, "policy")], k
