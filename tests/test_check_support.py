"""scripts/check_support.py (final review C2): in-support rates of logged / perturbed / uniform actions on
held-out latents, from the cached Phase 0-2 artifacts."""
import importlib.util
from pathlib import Path

import jax
import pytest

from conftest import write_synthetic_dataset

from bcwm.agent.latents import encode_episodes
from bcwm.config import Config
from bcwm.data.vd4rl import load_episodes, resolve_dir, split_episodes
from bcwm.pipeline.artifacts import ArtifactCache
from bcwm.pipeline.run import cache_keys, fit_latent_support, latent_keys
from bcwm.world_model.rssm import wm_init

TASK, DATASET, SEED = "fake_task", "medium", 1


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_support.py"
    spec = importlib.util.spec_from_file_location("check_support_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_verdict_fails_when_random_is_within_ten_points_of_logged():
    v = _script().verdict
    assert v({"logged": 0.95, "perturbed": 0.9, "uniform": 0.30}).startswith("PASS")
    assert v({"logged": 0.95, "perturbed": 0.9, "uniform": 0.86}).startswith("FAIL")
    assert v({"logged": 0.95, "perturbed": 0.9, "uniform": 0.85}).startswith("FAIL")  # exactly 10 points: FAIL


@pytest.fixture
def cached(tmp_path):
    """A synthetic dataset plus a world model and support index cached under run_arm's keys."""
    write_synthetic_dataset(tmp_path / "main" / TASK / DATASET / "64px")
    cfg = Config.tiny()
    eps = load_episodes(resolve_dir(tmp_path, TASK, DATASET), cfg.action_repeat, expected_len=None)
    train_eps, held_eps = split_episodes(eps, cfg.heldout_frac, SEED)
    wm = wm_init(cfg, jax.random.PRNGKey(0), 2)
    k_tr, k_ho = latent_keys(SEED)
    sup = fit_latent_support(cfg, encode_episodes(wm, train_eps, k_tr), encode_episodes(wm, held_eps, k_ho))
    keys, cache = cache_keys(cfg, "ours", TASK, DATASET, SEED), ArtifactCache(tmp_path / "cache")
    cache.get_or_build("world_model", keys["world_model"], lambda: wm)
    cache.get_or_build("support", keys["support"], lambda: sup)
    return tmp_path


def _argv(root):
    return ["--task", TASK, "--dataset", DATASET, "--seed", str(SEED), "--data-root", str(root),
            "--cache-root", str(root / "cache"), "--tiny"]


def test_prints_three_rates_and_a_verdict_from_the_cached_artifacts(cached, capsys):
    code = _script().main(_argv(cached))
    out = capsys.readouterr().out.strip().splitlines()
    rates = {l.split()[0]: l for l in out if l.split() and l.split()[0] in ("logged", "perturbed", "uniform")}
    assert set(rates) == {"logged", "perturbed", "uniform"}
    assert out[-1].startswith(("PASS", "FAIL")) and code == (0 if out[-1].startswith("PASS") else 1)


def test_refuses_to_build_missing_artifacts(tmp_path, capsys):
    write_synthetic_dataset(tmp_path / "main" / TASK / DATASET / "64px")
    assert _script().main(_argv(tmp_path)) == 2
    err = capsys.readouterr().err
    assert "world_model" in err and "not cached" in err
    assert not (tmp_path / "cache" / "world_model").exists()
