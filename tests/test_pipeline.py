import importlib.util
import json
import math
import os
import pickle
import time
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

from conftest import write_synthetic_dataset
from test_eval import fake_env_factory

import bcwm.agent.recalib as recalib
import bcwm.pipeline.run as run_mod
from bcwm.config import Config
from bcwm.pipeline.artifacts import ArtifactCache
from bcwm.pipeline.costlog import BudgetExceeded, CostLedger
from bcwm.pipeline.run import RunSummary, run_arm
from bcwm.support.knn import KnnSupport
from bcwm.world_model.rssm import WMParams, wm_init

KEY = jax.random.PRNGKey
TASK, DATASET = "fake_task", "medium"


# --------------------------------------------------------------------------- artifact cache
def test_cache_builds_once_and_then_loads(tmp_path):
    cache, calls = ArtifactCache(tmp_path), []

    def build():
        calls.append(1)
        return {"w": np.arange(3), "b": 1.5}

    a = cache.get_or_build("teacher", "k1", build)
    b = cache.get_or_build("teacher", "k1", build)
    assert len(calls) == 1 and (tmp_path / "teacher" / "k1.pkl").is_file()
    np.testing.assert_array_equal(a["w"], b["w"])
    cache.get_or_build("teacher", "k2", build)  # a different key builds again
    cache.get_or_build("support", "k1", build)  # a different group builds again
    assert len(calls) == 3


def test_cache_stores_numpy_not_device_arrays(tmp_path):
    ArtifactCache(tmp_path).get_or_build("g", "k", lambda: {"x": jax.numpy.ones(3)})
    with open(tmp_path / "g" / "k.pkl", "rb") as f:
        assert type(pickle.load(f)["x"]) is np.ndarray


def test_cache_round_trips_flax_structs_with_static_cfg(tmp_path):
    cfg = Config.tiny()
    wm = wm_init(cfg, KEY(0), 2)
    keys = np.random.default_rng(0).normal(size=(40, 6)).astype(np.float32)
    sup = KnnSupport.fit(keys, keys[:10], 4, 3, 0.9)
    cache = ArtifactCache(tmp_path)
    cache.get_or_build("world_model", "k", lambda: wm)
    cache.get_or_build("support", "k", lambda: sup)
    wm2 = ArtifactCache(tmp_path).get_or_build("world_model", "k", lambda: pytest.fail("rebuilt"))
    sup2 = ArtifactCache(tmp_path).get_or_build("support", "k", lambda: pytest.fail("rebuilt"))
    assert isinstance(wm2, WMParams) and wm2.cfg == cfg
    for x, y in zip(jax.tree_util.tree_leaves(wm), jax.tree_util.tree_leaves(wm2)):
        np.testing.assert_array_equal(x, y)
    assert isinstance(sup2, KnnSupport) and (sup2.k, sup2.chunk) == (sup.k, sup.chunk)
    np.testing.assert_array_equal(sup2.distance(keys), sup.distance(keys))


def test_failed_replace_leaves_no_file_at_the_final_path(tmp_path, monkeypatch):
    def boom(src, dst):
        raise OSError("disk on fire")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk on fire"):
        ArtifactCache(tmp_path).get_or_build("teacher", "k", lambda: {"x": np.zeros(2)})
    assert not (tmp_path / "teacher" / "k.pkl").exists()
    assert list((tmp_path / "teacher").glob("*")) == []  # and no stray temp file either


def test_failed_build_caches_nothing(tmp_path):
    def bad():
        raise RuntimeError("diverged")

    with pytest.raises(RuntimeError):
        ArtifactCache(tmp_path).get_or_build("teacher", "k", bad)
    assert not (tmp_path / "teacher" / "k.pkl").exists()


# --------------------------------------------------------------------------- cost ledger
def test_ledger_records_rows_and_totals(tmp_path):
    ledger = CostLedger(tmp_path / "sub" / "ledger.csv")
    assert ledger.total_usd() == 0.0  # no file yet
    ledger.record("run1", "teacher", 2.0, 0.5)
    ledger.record("run1", "agent", 1.5, 0.4)
    assert ledger.total_usd() == pytest.approx(1.6)
    assert CostLedger(tmp_path / "sub" / "ledger.csv").total_usd() == pytest.approx(1.6)  # persisted
    header, *rows = (tmp_path / "sub" / "ledger.csv").read_text().splitlines()
    assert header == "timestamp,run_id,phase,gpu_hours,usd_per_hour,usd" and len(rows) == 2
    assert rows[0].split(",")[1:3] == ["run1", "teacher"]


def test_ledger_blocks_a_launch_that_would_dip_into_the_reserve(tmp_path):
    cfg = replace(Config.tiny(), budget_usd=100.0, reserve_usd=30.0, gpu_usd_per_hour=2.0)  # spendable: 70
    ledger = CostLedger(tmp_path / "ledger.csv")
    ledger.record("r", "agent", 30.0, 2.0)  # $60 spent
    ledger.check_can_launch(5.0, cfg)  # 60 + 10 == 70: exactly at the line is allowed
    with pytest.raises(BudgetExceeded):
        ledger.check_can_launch(5.5, cfg)
    ledger.check_can_launch(5.5, cfg, allow_reserve=True)  # the reserve is released
    with pytest.raises(BudgetExceeded):
        ledger.check_can_launch(20.5, cfg, allow_reserve=True)  # but never past the whole budget


# --------------------------------------------------------------------------- run_arm
def test_run_arm_rejects_an_unknown_arm(tmp_path):
    with pytest.raises(ValueError, match="arm"):
        run_arm(Config.tiny(), "nope", TASK, DATASET, 0, tmp_path, tmp_path / "c", tmp_path / "o",
                env_factory=fake_env_factory, expected_len=None)


# One shared set of runs: ours -> ensemble -> base -> (ablation 2) ours with w_rank = 0.
@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pipe")
    write_synthetic_dataset(tmp / "main" / TASK / DATASET / "64px")
    cfg = replace(Config.tiny(), agent_steps=20, warmup_steps=15, refit_every=10, ckpt_every=10)
    counts = {k: 0 for k in ("teacher", "world_model", "support", "ensemble")}
    mp = pytest.MonkeyPatch()
    mp.setattr(recalib, "N_SEGMENTS_TRAIN", 128)
    mp.setattr(recalib, "N_SEGMENTS_HELDOUT", 128)
    mp.setattr(recalib, "MATCH_BATCH", 64)

    def spy(name, fn):
        def wrapped(*a, **k):
            counts[name] += 1
            return fn(*a, **k)
        return wrapped

    mp.setattr(run_mod, "train_teacher", spy("teacher", run_mod.train_teacher))
    mp.setattr(run_mod, "train_world_model", spy("world_model", run_mod.train_world_model))
    mp.setattr(run_mod, "train_dyn_ensemble", spy("ensemble", run_mod.train_dyn_ensemble))
    orig_fit = KnnSupport.fit.__func__
    mp.setattr(KnnSupport, "fit", classmethod(lambda cls, *a, **k: (counts.__setitem__("support", counts["support"] + 1),
                                                                  orig_fit(cls, *a, **k))[1]))
    ledger = CostLedger(tmp / "ledger.csv")
    out = {}

    def go(name, cfg_, arm):
        before = dict(counts)
        t0 = time.perf_counter()
        summary = run_arm(cfg_, arm, TASK, DATASET, 3, tmp, tmp / "cache", tmp / "out" / name,
                          env_factory=fake_env_factory, expected_len=None, ledger=ledger)
        out[name] = (summary, {k: counts[k] - before[k] for k in counts}, time.perf_counter() - t0)

    go("ours", cfg, "ours")
    go("ensemble", cfg, "ensemble")
    go("base", cfg, "base")
    go("ablation2", replace(cfg, w_rank=0.0), "ours")
    mp.undo()
    return out, tmp, ledger, cfg



@pytest.mark.slow
def test_ours_runs_all_phases_fast_and_logs_checkpoints(runs):
    out, tmp, _, cfg = runs
    summary, built, seconds = out["ours"]
    assert isinstance(summary, RunSummary)
    assert seconds < 180, f"{seconds:.0f} s"
    # teacher + its support (ranking), world model, the Phase-2 support; no ensemble for `ours`
    assert built == {"teacher": 1, "world_model": 1, "support": 2, "ensemble": 0}
    lines = (summary.out_dir / "metrics.jsonl").read_text().splitlines()
    assert len(lines) >= 2 and summary.n_checkpoints == len(lines) == 2
    rows = [json.loads(l, parse_constant=lambda c: pytest.fail(f"bare {c} in JSON")) for l in lines]
    from bcwm.eval.diagnostic import KEYS
    for row, step in zip(rows, (10, 20)):
        assert {"arm", "task", "dataset", "seed", "step", "score", "gap", "mean_len", "zero_len_frac",
                "threshold", "warnings", "nonfinite", *KEYS} <= set(row)
        assert (row["arm"], row["task"], row["dataset"], row["seed"], row["step"]) == ("ours", TASK, DATASET, 3, step)
        assert all(row[k] is None or isinstance(row[k], (int, float)) for k in KEYS)
    assert rows[0]["threshold"] is None and rows[1]["threshold"] is not None  # first refit at step 15
    assert summary.final_score == rows[-1]["score"] and summary.final_gap == rows[-1]["gap"]
    assert set(summary.gpu_hours_by_phase) == {"phase0_teacher", "phase1_world_model", "phase2_support",
                                               "phase3_agent"}
    assert all(h >= 0 for h in summary.gpu_hours_by_phase.values())

@pytest.mark.slow
def test_ensemble_after_ours_rebuilds_neither_teacher_nor_world_model(runs):
    _, built, _ = runs[0]["ensemble"]
    assert built == {"teacher": 0, "world_model": 0, "support": 0, "ensemble": 1}

@pytest.mark.slow
def test_base_builds_its_own_world_model_without_a_teacher(runs):
    summary, built, _ = runs[0]["base"]
    assert built["world_model"] == 1 and built["teacher"] == 0
    assert built["support"] == 1 and built["ensemble"] == 0  # a different WM needs its own support
    rows = [json.loads(l) for l in (summary.out_dir / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["threshold"] is None and "threshold" in rows[-1]["nonfinite"]  # fixed gate: +inf

@pytest.mark.slow
def test_ablation_2_reuses_the_base_world_model(runs):
    _, built, _ = runs[0]["ablation2"]
    assert built == {"teacher": 0, "world_model": 0, "support": 0, "ensemble": 0}

@pytest.mark.slow
def test_cache_layout_and_keys(runs):
    _, tmp, _, cfg = runs
    key = f"{TASK}-{DATASET}-s3-{cfg.hash('teacher')}"
    assert (tmp / "cache" / "teacher" / f"{key}.pkl").is_file()
    wm_key = f"{TASK}-{DATASET}-s3-{cfg.hash('world_model')}"
    assert (tmp / "cache" / "world_model" / f"{wm_key}.pkl").is_file()
    assert (tmp / "cache" / "support" / f"{TASK}-{DATASET}-s3-{cfg.hash('world_model')}-{cfg.hash('support')}.pkl").is_file()
    assert len(list((tmp / "cache" / "world_model").glob("*.pkl"))) == 2  # ours + base
    assert len(list((tmp / "cache" / "ensemble").glob("*.pkl"))) == 1

@pytest.mark.slow
def test_ledger_has_every_phase_of_every_run(runs):
    _, tmp, ledger, cfg = runs
    rows = (tmp / "ledger.csv").read_text().splitlines()[1:]
    assert len(rows) == 4 * 4 and ledger.total_usd() >= 0.0
    assert {r.split(",")[2] for r in rows} == {"phase0_teacher", "phase1_world_model", "phase2_support",
                                               "phase3_agent"}




def test_phase_clock_attributes_nested_time_to_the_inner_phase_only():
    clock = run_mod._PhaseClock()
    with clock.phase("outer"):
        time.sleep(0.02)
        with clock.phase("inner"):
            time.sleep(0.05)
        time.sleep(0.02)
    assert clock.seconds["inner"] >= 0.05
    assert 0.04 <= clock.seconds["outer"] < clock.seconds["outer"] + clock.seconds["inner"]
    assert clock.seconds["outer"] < 0.05 + 0.04  # does not include the inner 0.05 s


def test_jsonable_row_nulls_non_finite_numbers_and_lists_them():
    row = run_mod._jsonable_row({"a": 1.0, "b": float("nan"), "c": math.inf, "d": -math.inf, "e": None,
                                 "f": np.float32(2.5), "g": np.int64(3), "h": "x"})
    assert row["b"] is row["c"] is row["d"] is row["e"] is None
    assert row["nonfinite"] == ["b", "c", "d"] and row["f"] == 2.5 and row["g"] == 3
    assert json.dumps(row, allow_nan=False)


# --------------------------------------------------------------------------- CLI
def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_arm.py"
    spec = importlib.util.spec_from_file_location("run_arm_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_forwards_flags_and_prints_the_summary_as_json(tmp_path, monkeypatch, capsys):
    script = _load_script()
    seen = {}

    def fake_run_arm(cfg, arm, task, dataset, seed, data_root, cache_root, out_dir, **kw):
        seen.update(cfg=cfg, arm=arm, task=task, dataset=dataset, seed=seed, data_root=data_root,
                    cache_root=cache_root, out_dir=out_dir, **kw)
        return RunSummary(Path(out_dir), 12.5, 3.0, 2, {"phase0_teacher": 0.1})

    monkeypatch.setattr(script, "run_arm", fake_run_arm)
    argv = ["--arm", "ours", "--task", "walker_walk", "--dataset", "medium", "--seed", "4", "--data-root", "D",
            "--cache-root", "C", "--out", str(tmp_path / "o"), "--tiny", "--ledger", str(tmp_path / "l.csv")]
    script.main(argv)
    assert seen["cfg"] == Config.tiny() and seen["expected_len"] is None
    assert (seen["arm"], seen["task"], seen["dataset"], seen["seed"]) == ("ours", "walker_walk", "medium", 4)
    assert (seen["data_root"], seen["cache_root"]) == (Path("D"), Path("C"))
    assert isinstance(seen["ledger"], CostLedger)
    printed = json.loads(capsys.readouterr().out)
    assert printed["final_score"] == 12.5 and printed["n_checkpoints"] == 2
    assert printed["out_dir"] == str(tmp_path / "o")

    script.main(argv[:-3] + ["--ledger", str(tmp_path / "l.csv")])  # no --tiny: default config, auto length check
    assert seen["cfg"] == Config.default() and seen["expected_len"] is run_mod._AUTO
