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
from bcwm.pipeline.run import RunSummary, cache_keys, run_arm, run_id, run_stamp
from bcwm.stopping.ensemble import EnsParams, ens_predict, init_ensemble
from bcwm.support.knn import KnnSupport
from bcwm.teacher.iql import init_teacher, teacher_feat, teacher_q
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


def test_corrupt_pickle_is_deleted_and_rebuilt_with_a_warning(tmp_path, caplog):
    cache, calls = ArtifactCache(tmp_path), []

    def build():
        calls.append(1)
        return {"x": np.arange(2)}

    path = cache.path("world_model", "k")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\x80\x05not a pickle")  # e.g. a truncated copy from another machine
    with caplog.at_level("WARNING", logger="bcwm.pipeline.artifacts"):
        out = cache.get_or_build("world_model", "k", build)
    assert calls == [1] and list(out["x"]) == [0, 1]
    assert any("world_model" in r.getMessage() and "rebuilding" in r.getMessage() for r in caplog.records)
    with open(path, "rb") as f:  # the rebuilt artifact replaced the bad file
        assert list(pickle.load(f)["x"]) == [0, 1]
    cache.get_or_build("world_model", "k", build)
    assert calls == [1]


def test_empty_pickle_is_rebuilt_too(tmp_path):
    path = ArtifactCache(tmp_path).path("teacher", "k")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")
    assert ArtifactCache(tmp_path).get_or_build("teacher", "k", lambda: 7) == 7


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


def test_ledger_total_skips_a_repeated_header_row(tmp_path):
    a, b = CostLedger(tmp_path / "a.csv"), CostLedger(tmp_path / "b.csv")
    a.record("r", "agent", 1.0, 2.0)
    b.record("r", "agent", 3.0, 2.0)
    merged = tmp_path / "m.csv"
    merged.write_text((tmp_path / "a.csv").read_text() + (tmp_path / "b.csv").read_text())  # header appears twice
    assert CostLedger(merged).total_usd() == pytest.approx(8.0)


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


# --------------------------------------------------------------------------- cache keys
def _keys(cfg, arm="ours"):
    return cache_keys(cfg, arm, TASK, DATASET, 0)


def test_ranked_world_model_key_depends_on_the_ranking_support_settings():
    cfg = Config.tiny()
    for change in ({"knn_k": 2}, {"pca_dim": 4}, {"quantile": 0.9}):
        other = replace(cfg, **change)
        assert _keys(cfg)["world_model"] != _keys(other)["world_model"], change
        assert _keys(cfg)["ensemble"] != _keys(other, "ensemble")["ensemble"], change  # built on that model


def test_unranked_world_model_key_ignores_the_support_settings_and_is_shared():
    cfg = replace(Config.tiny(), w_rank=0.0)
    other = replace(cfg, knn_k=2)
    assert _keys(cfg)["world_model"] == _keys(other)["world_model"]
    assert _keys(cfg, "base")["world_model"] == _keys(cfg)["world_model"]  # base == ablation 2
    assert _keys(cfg)["support"] != _keys(other)["support"]  # the Phase-2 support itself still rebuilds
    ranked = replace(Config.tiny(), w_rank=1.0)
    assert _keys(ranked, "base")["world_model"] == _keys(replace(ranked, knn_k=2), "base")["world_model"]
    assert _keys(ranked, "base")["world_model"] != _keys(ranked)["world_model"]


def test_no_rank_shares_base_world_model():
    cfg = replace(Config.tiny(), w_rank=1.0)
    base, no_rank, ours = _keys(cfg, "base"), _keys(cfg, "no_rank"), _keys(cfg, "ours")
    assert no_rank["world_model"] == base["world_model"] and no_rank["support"] == base["support"]
    assert no_rank["world_model"] != ours["world_model"] and no_rank["support"] != ours["support"]
    assert no_rank["teacher"] == base["teacher"]
    # the ablation is the same arm as `ours` on an unranked config
    unranked = replace(cfg, w_rank=0.0)
    assert no_rank["world_model"] == _keys(unranked, "ours")["world_model"]


def test_existing_arms_keep_their_cache_keys():
    """Choosing the world-model config from `ARMS[arm].ranked` must not move any existing arm's keys."""
    from bcwm.agent.td3bc import ARMS
    cfg = replace(Config.tiny(), w_rank=1.0)
    for arm in ARMS:
        if arm == "no_rank":
            continue
        wm_cfg = replace(cfg, w_rank=0.0) if arm == "base" else cfg
        ranked = wm_cfg.w_rank > 0
        wm_id = (wm_cfg.hash("world_model") + (f"-{wm_cfg.hash('support')}" if ranked else "") + "-"
                 + run_mod._version_tag("world_model", *(("teacher", "support") if ranked else ())))
        expect = {"teacher": f"{TASK}-{DATASET}-s0-{wm_cfg.hash('teacher')}-{run_mod._version_tag('teacher')}",
                  "world_model": f"{TASK}-{DATASET}-s0-{wm_id}",
                  "support": f"{TASK}-{DATASET}-s0-{wm_id}-{cfg.hash('support')}"
                             f"-{run_mod._version_tag('support', 'agent_feat')}",
                  "ensemble": f"{TASK}-{DATASET}-s0-{wm_id}-{cfg.hash('ensemble')}-{cfg.hash('calibration')}"
                              f"-{run_mod._version_tag('ensemble', 'agent_feat')}"}
        assert _keys(cfg, arm) == expect, arm


# Default-config cache keys for cheetah_run/medium seed 0, computed with the code at commit 9773b5f (before
# `actor_feat_noise` existed). Pinning them shows that adding the field moved no cached artifact.
_PRE_NOISE_WM = {True: "cheetah_run-medium-s0-28acc9e2d3-0688a586ef-v35913f", False: "cheetah_run-medium-s0-1a98d727c3-v9d7bcc"}
_PRE_NOISE_KEYS = {ranked: {"teacher": "cheetah_run-medium-s0-b676a7c472-v5d1f14", "world_model": wm,
                            "support": f"{wm}-0688a586ef-va5613b", "ensemble": f"{wm}-d9eb3fc7b1-d3350a35bd-v040c42"}
                   for ranked, wm in _PRE_NOISE_WM.items()}
_PRE_NOISE_AGENT_HASH = "2048a49e5e"


@pytest.mark.parametrize("sigma", [0.0, 0.1, 0.3])
def test_actor_feat_noise_leaves_every_cache_key_unchanged(sigma):
    from bcwm.agent.td3bc import ARMS
    cfg = replace(Config.default(), actor_feat_noise=sigma)
    for arm in ARMS:
        assert cache_keys(cfg, arm, "cheetah_run", "medium", 0) == _PRE_NOISE_KEYS[ARMS[arm].ranked], arm


def test_actor_feat_noise_changes_only_the_agent_hash_stamp_and_run_id():
    from bcwm.config import GROUPS
    d = Config.default()
    assert d.actor_feat_noise == 0.0 and Config.tiny().actor_feat_noise == d.actor_feat_noise
    assert "actor_feat_noise" in GROUPS["agent"]
    # Adding the field changes the agent hash even at its 0.0 default (the hash covers field names), so
    # config_stamp / run_id of default-config runs written before it are stale; no cache key moves (above).
    assert d.hash("agent") != _PRE_NOISE_AGENT_HASH
    n = replace(d, actor_feat_noise=0.1)
    for g in GROUPS:
        assert (n.hash(g) != d.hash(g)) == (g == "agent"), g
    assert run_stamp(n) != run_stamp(d)
    assert run_stamp(n).split("-")[1:] == run_stamp(d).split("-")[1:]  # only the agent part moves
    assert run_id(n, "ours", TASK, DATASET, 0) != run_id(d, "ours", TASK, DATASET, 0)
    assert run_id(d, "ours", TASK, DATASET, 0) == f"{TASK}-{DATASET}-s0-ours-{d.hash('agent')}"


# Default-config agent hash at commit a94ff35, before `actor_es_every` / `actor_es_patience` existed (R15).
_PRE_ES_AGENT_HASH = "1d3390989d"


@pytest.mark.parametrize("es", [{}, {"actor_es_patience": 4}, {"actor_es_every": 1_000, "actor_es_patience": 2}])
def test_actor_early_stop_leaves_every_cache_key_unchanged(es):
    """R15: `cache_keys()` never uses the agent hash, so the early-stop fields move no cached artifact."""
    from bcwm.agent.td3bc import ARMS
    cfg = replace(Config.default(), **es)
    for arm in ARMS:
        assert cache_keys(cfg, arm, "cheetah_run", "medium", 0) == _PRE_NOISE_KEYS[ARMS[arm].ranked], arm


def test_actor_early_stop_restamps_every_agent_run():
    """R15: adding the fields changes the agent hash even at patience 0 (off), so `config_stamp` and `run_id` of
    every run written before them are stale; patience changes only the agent part of the stamp."""
    d = Config.default()
    assert d.hash("agent") != _PRE_ES_AGENT_HASH
    n = replace(d, actor_es_patience=4)
    assert run_stamp(n).split("-")[1:] == run_stamp(d).split("-")[1:] and run_stamp(n) != run_stamp(d)
    assert run_id(n, "ours", TASK, DATASET, 0) != run_id(d, "ours", TASK, DATASET, 0)


def test_run_stamp_covers_the_agent_and_eval_settings_and_the_artifact_versions(monkeypatch):
    cfg = Config.tiny()
    stamp = run_stamp(cfg)
    assert stamp == f"{cfg.hash('agent')}-{cfg.hash('eval')}-{run_mod._version_tag(*run_mod.ARTIFACT_VERSION)}"
    for change in ({"agent_steps": cfg.agent_steps + 1}, {"ckpt_every": cfg.ckpt_every + 1},
                   {"eval_episodes": cfg.eval_episodes + 1}, {"knn_k": cfg.knn_k + 1}):   # agent / eval / dependencies
        assert run_stamp(replace(cfg, **change)) != stamp, change
    monkeypatch.setitem(run_mod.ARTIFACT_VERSION, "ensemble", run_mod.ARTIFACT_VERSION["ensemble"] + 1)
    assert run_stamp(cfg) != stamp
    # the stamp is written into rows only: no cache key depends on it
    assert all(stamp not in k for k in _keys(cfg).values())


def test_ensemble_key_depends_on_head_hidden_and_the_ensemble_fields():
    cfg = Config.tiny()
    for change in ({"head_hidden": cfg.head_hidden + 1}, {"n_heads": cfg.n_heads + 1}, {"ens_steps": cfg.ens_steps + 1}):
        assert _keys(cfg, "ensemble")["ensemble"] != _keys(replace(cfg, **change), "ensemble")["ensemble"], change
    assert _keys(cfg)["world_model"] == _keys(replace(cfg, head_hidden=cfg.head_hidden + 1))["world_model"]


# Which cache groups each group's version feeds, per arm (ranked `ours` / unranked `base`).
_VERSION_REBUILDS = {
    "teacher": {"ours": {"teacher", "world_model", "support", "ensemble"}, "base": {"teacher"}},
    "world_model": {"ours": {"world_model", "support", "ensemble"}, "base": {"world_model", "support", "ensemble"}},
    "support": {"ours": {"world_model", "support", "ensemble"}, "base": {"support"}},  # ranking uses a support
    "ensemble": {"ours": {"ensemble"}, "base": {"ensemble"}},
    # the agent's feature definition (rssm.agent_feat): what the latent support and the ensemble are fit on, but
    # not the world model, whose ranking support is on teacher features
    "agent_feat": {"ours": {"support", "ensemble"}, "base": {"support", "ensemble"}},
}


@pytest.mark.parametrize("group", sorted(_VERSION_REBUILDS))
def test_bumping_an_artifact_version_rebuilds_that_group_and_its_dependents(group, monkeypatch):
    cfg = Config.tiny()
    before = {arm: _keys(cfg, arm) for arm in ("ours", "base")}
    monkeypatch.setitem(run_mod.ARTIFACT_VERSION, group, run_mod.ARTIFACT_VERSION[group] + 1)
    for arm, expected in _VERSION_REBUILDS[group].items():
        after = _keys(cfg, arm)
        changed = {g for g in after if after[g] != before[arm][g]}
        assert changed == expected, (group, arm)


def test_artifact_versions_cover_every_cached_group():
    assert set(run_mod.ARTIFACT_VERSION) == {"teacher", "world_model", "support", "ensemble", "agent_feat"}
    assert run_mod.ARTIFACT_VERSION["support"] >= 2  # C2 changed what a support key means


def test_cache_round_trips_teacher_and_ensemble_params_under_jit(tmp_path):
    cfg = Config.tiny()
    teacher = init_teacher(cfg, KEY(0), 2).params
    ens = init_ensemble(cfg, 12, 2, KEY(1))
    cache = ArtifactCache(tmp_path)
    cache.get_or_build("teacher", "k", lambda: teacher)
    cache.get_or_build("ensemble", "k", lambda: ens)
    t2 = ArtifactCache(tmp_path).get_or_build("teacher", "k", lambda: pytest.fail("rebuilt"))
    e2 = ArtifactCache(tmp_path).get_or_build("ensemble", "k", lambda: pytest.fail("rebuilt"))
    image = np.random.default_rng(0).integers(0, 256, (3, 64, 64, 3 * cfg.frame_stack), dtype=np.uint8)
    action = np.zeros((3, 2), np.float32)
    np.testing.assert_array_equal(teacher_q(t2, image, action), teacher_q(teacher, image, action))
    np.testing.assert_array_equal(teacher_feat(t2, image), teacher_feat(teacher, image))
    f = np.ones((3, 12), np.float32)
    assert isinstance(e2, EnsParams) and (e2.out_dim, e2.cfg) == (ens.out_dim, cfg)
    np.testing.assert_array_equal(jax.jit(ens_predict)(e2, f, action), jax.jit(ens_predict)(ens, f, action))


# --------------------------------------------------------------------------- run_arm
def test_run_arm_rejects_an_unknown_arm(tmp_path):
    with pytest.raises(ValueError, match="arm"):
        run_arm(Config.tiny(), "nope", TASK, DATASET, 0, tmp_path, tmp_path / "c", tmp_path / "o",
                env_factory=fake_env_factory, expected_len=None)


# One shared set of runs: ours -> ensemble -> base -> no_rank -> (ablation 2) ours with w_rank = 0.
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
    go("no_rank", cfg, "no_rank")
    go("ablation2", replace(cfg, w_rank=0.0), "ours")
    mp.undo()
    return out, tmp, ledger, cfg



@pytest.mark.slow
def test_checkpoint_rows_carry_td_residual(runs):
    """The critic's own TD residual (Fujimoto comparison) is logged, finite and non-negative, on every row."""
    from bcwm.eval.diagnostic import KEYS
    assert {"oracle_td_residual", "deploy_td_residual"} <= set(KEYS)
    out, _, _, cfg = runs
    summary = out["ours"][0]
    rows = [json.loads(l) for l in (summary.out_dir / "metrics.jsonl").read_text().splitlines()]
    assert rows
    for name in ("ours", "ensemble", "base"):      # every arm's rows carry the run's stamp (final review I3)
        arm_rows = [json.loads(l) for l in (out[name][0].out_dir / "metrics.jsonl").read_text().splitlines()]
        assert {r["config_stamp"] for r in arm_rows} == {run_stamp(cfg)}
    for row in rows:
        for k in ("oracle_td_residual", "deploy_td_residual"):
            assert isinstance(row[k], float) and math.isfinite(row[k]) and row[k] >= 0, (k, row[k])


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
    from bcwm.eval.diagnostic import COVERAGE_KEYS, KEYS
    for row, step in zip(rows, (10, 20)):
        assert {"arm", "task", "dataset", "seed", "step", "score", "gap", "mean_len", "zero_len_frac",
                "threshold", "warnings", "nonfinite", "v_scale", "start_q", *KEYS} <= set(row)
        assert isinstance(row["v_scale"], float) and row["v_scale"] > 0 and isinstance(row["start_q"], float)
        assert (row["arm"], row["task"], row["dataset"], row["seed"], row["step"]) == ("ours", TASK, DATASET, 3, step)
        assert all(row[k] is None or isinstance(row[k], (int, float)) for k in KEYS)
        assert set(COVERAGE_KEYS) <= set(row)
        assert all(row[k] is None or 0.0 <= row[k] <= 1.0 for k in COVERAGE_KEYS)
        # C1: every scalar of ctx.metrics is logged as agent_*
        assert {"agent_critic_loss", "agent_actor_loss", "agent_real_td", "agent_img_td",
                "agent_td_target_mean"} <= set(row)
        assert not any(k.startswith("agent_warnings") for k in row)
        # R15: the actor early-stop columns, agent_-prefixed by _agent_columns; patience 0 (tiny) never freezes
        assert row["agent_actor_frozen_at"] == -1.0
        assert isinstance(row["agent_actor_held_bc_mse"], float) and row["agent_actor_held_bc_mse"] >= 0.0
        assert isinstance(row["agent_actor_es_best"], float) and row["agent_actor_es_best"] >= 0.0
        assert not any(k.startswith("agent_") and "held_bc" in k and k != "agent_actor_held_bc_mse" for k in row)
    assert "agent_err_threshold" not in rows[0] and isinstance(rows[1]["agent_err_threshold"], float)
    assert rows[0]["threshold"] is None and rows[1]["threshold"] is not None  # first refit at step 15
    ckpts = sorted(p.name for p in summary.out_dir.glob("ckpt_*.pkl"))
    assert ckpts == ["ckpt_0000010.pkl", "ckpt_0000020.pkl"]  # I3: one pickle per checkpoint
    with open(summary.out_dir / ckpts[-1], "rb") as f:
        ck = pickle.load(f)
    assert ck["head"] is not None and ck["threshold"] == rows[1]["threshold"]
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
def test_no_rank_reuses_the_base_world_model_and_support(runs):
    _, built, _ = runs[0]["no_rank"]
    assert built == {"teacher": 0, "world_model": 0, "support": 0, "ensemble": 0}

@pytest.mark.slow
def test_no_rank_gates_like_ours(runs):
    summary = runs[0]["no_rank"][0]
    rows = [json.loads(l) for l in (summary.out_dir / "metrics.jsonl").read_text().splitlines()]
    assert rows[0]["arm"] == "no_rank" and rows[0]["threshold"] is None  # warmup: no gate yet
    row = rows[1]  # first post-warmup checkpoint (refit at step 15)
    assert isinstance(row["threshold"], float) and math.isfinite(row["threshold"])
    assert row["agent_err_threshold"] == row["threshold"]

@pytest.mark.slow
def test_cache_layout_and_keys(runs):
    _, tmp, _, cfg = runs
    keys = cache_keys(cfg, "ours", TASK, DATASET, 3)
    for group in ("teacher", "world_model", "support"):
        assert (tmp / "cache" / group / f"{keys[group]}.pkl").is_file()
    assert keys["teacher"].startswith(f"{TASK}-{DATASET}-s3-{cfg.hash('teacher')}-v")
    base_keys = cache_keys(cfg, "base", TASK, DATASET, 3)
    assert (tmp / "cache" / "world_model" / f"{base_keys['world_model']}.pkl").is_file()
    assert cache_keys(replace(cfg, w_rank=0.0), "ours", TASK, DATASET, 3)["world_model"] == base_keys["world_model"]
    assert len(list((tmp / "cache" / "world_model").glob("*.pkl"))) == 2  # ours + base
    with open(tmp / "cache" / "support" / f"{keys['support']}.pkl", "rb") as f:
        sup = pickle.load(f)
    d_state = cfg.deter + cfg.stoch * cfg.classes
    np.testing.assert_allclose(sup.scale[-2:], np.sqrt(d_state / 2), rtol=1e-6)  # C2: balanced weighting
    assert len(list((tmp / "cache" / "ensemble").glob("*.pkl"))) == 1

@pytest.mark.slow
def test_training_logs_sit_next_to_the_cached_artifacts(runs):
    _, tmp, _, cfg = runs
    ours, ens = cache_keys(cfg, "ours", TASK, DATASET, 3), cache_keys(cfg, "ensemble", TASK, DATASET, 3)
    for group, key, phase, last in (("teacher", ours["teacher"], "teacher", cfg.teacher_steps),
                                    ("world_model", ours["world_model"], "world_model", cfg.wm_steps),
                                    ("ensemble", ens["ensemble"], "ensemble", cfg.ens_steps)):
        log = ArtifactCache(tmp / "cache").log_path(group, key)
        assert log.parent == (tmp / "cache" / group) and log.name == f"{key}.log.jsonl"
        rows = [json.loads(l) for l in log.read_text().splitlines()]
        assert [r["step"] for r in rows] == [last] and rows[0]["phase"] == phase  # tiny: logs at the last step


@pytest.mark.slow
def test_ledger_has_every_phase_of_every_run(runs):
    _, tmp, ledger, cfg = runs
    rows = (tmp / "ledger.csv").read_text().splitlines()[1:]
    assert len(rows) == 5 * 4 and ledger.total_usd() >= 0.0
    assert {r.split(",")[2] for r in rows} == {"phase0_teacher", "phase1_world_model", "phase2_support",
                                               "phase3_agent"}




def test_phase_clock_attributes_nested_time_to_the_inner_phase_only(monkeypatch):
    ticks = iter([0.0, 2.0, 7.0, 9.0])  # enter outer, enter inner, exit inner, exit outer
    monkeypatch.setattr(run_mod.time, "perf_counter", lambda: next(ticks))
    clock = run_mod._PhaseClock()
    with clock.phase("outer"):
        with clock.phase("inner"):
            pass
    assert clock.seconds == {"outer": 4.0, "inner": 5.0}  # outer excludes the inner 5 s


def test_agent_columns_prefix_every_scalar_metric_and_skip_the_rest():
    cols = run_mod._agent_columns({"critic_loss": 1.0, "err_threshold": np.float32(0.25), "n": 3,
                                   "img_td": float("nan"), "warnings": ["w"], "note": "x"})
    assert cols == {"agent_critic_loss": 1.0, "agent_err_threshold": 0.25, "agent_n": 3.0,
                    "agent_img_td": cols["agent_img_td"]} and math.isnan(cols["agent_img_td"])
    row = run_mod._jsonable_row(cols)
    assert row["agent_img_td"] is None and row["nonfinite"] == ["agent_img_td"]


def test_phase2_support_weights_the_latent_action_columns():
    from types import SimpleNamespace
    rng = np.random.default_rng(0)
    lat = lambda n: SimpleNamespace(feat=rng.normal(size=(n, 12)).astype(np.float32),
                                    action=rng.uniform(-1, 1, (n, 3)).astype(np.float32))
    cfg = Config.tiny()
    sup = run_mod.fit_latent_support(cfg, lat(60), lat(30))
    np.testing.assert_allclose(np.asarray(sup.scale), [1.0] * 12 + [2.0] * 3, rtol=1e-6)  # sqrt(12 / 3)
    sup = run_mod.fit_latent_support(replace(cfg, support_action_weight=0.5), lat(60), lat(30))
    np.testing.assert_allclose(np.asarray(sup.scale), [1.0] * 12 + [0.5] * 3)


def test_checkpoint_pickle_holds_host_agent_params_and_the_estimator_context(tmp_path):
    from bcwm.agent.td3bc import AgentContext, AgentParams, init_train_state
    agent = init_train_state(Config.tiny(), KEY(0), 5, 2).params
    ctx = AgentContext(head={"w": jax.numpy.ones(2)}, calib=None, threshold=0.25, mean_len=1.0,
                       zero_len_frac=0.0, metrics={"critic_loss": 1.0})
    path = run_mod._save_checkpoint(tmp_path, 1234, agent, ctx)
    assert path == tmp_path / "ckpt_0001234.pkl"
    with open(path, "rb") as f:
        ck = pickle.load(f)
    assert ck["step"] == 1234 and ck["threshold"] == 0.25 and ck["calib"] is None
    assert isinstance(ck["agent"], AgentParams) and ck["agent"].action_dim == 2
    assert all(type(x) is np.ndarray for x in jax.tree_util.tree_leaves((ck["agent"], ck["head"])))
    for x, y in zip(jax.tree_util.tree_leaves(agent), jax.tree_util.tree_leaves(ck["agent"])):
        np.testing.assert_array_equal(x, y)
    assert [p.name for p in tmp_path.iterdir()] == ["ckpt_0001234.pkl"]  # no temp file left behind


def test_cache_log_path_is_next_to_the_artifact(tmp_path):
    cache = ArtifactCache(tmp_path)
    assert cache.log_path("teacher", "k1") == tmp_path / "teacher" / "k1.log.jsonl"
    assert cache.log_path("teacher", "k1").parent == cache.path("teacher", "k1").parent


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
