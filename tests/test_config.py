from dataclasses import replace
from bcwm.config import Config
from bcwm.published import PUBLISHED

def test_tiny_changes_sizes_not_algorithm():
    d, t = Config.default(), Config.tiny()
    assert t.wm_steps < d.wm_steps and t.deter < d.deter
    for f in ["gamma", "alpha", "quantile", "H_max", "expectile", "bc_alpha", "action_repeat", "actor_feat_noise"]:
        assert getattr(t, f) == getattr(d, f)

def test_group_hash_isolated():
    d = Config.default()
    assert d.hash("world_model") == replace(d, bc_alpha=9.9).hash("world_model")
    assert d.hash("world_model") != replace(d, w_rank=0.0).hash("world_model")
    assert d.hash("world_model") != replace(d, expectile=0.9).hash("world_model")  # depends on teacher

def test_published_best():
    assert PUBLISHED[("cheetah_run", "medium")]["best"] == 53.0
    assert len(PUBLISHED) == 6

def test_hash_canonical_over_numeric_types():
    import numpy as np
    d = Config.default()
    assert replace(d, gamma=1).hash("common") == replace(d, gamma=1.0).hash("common")
    assert replace(d, gamma=np.float32(0.5)).hash("common") == replace(d, gamma=0.5).hash("common")
    assert replace(d, wm_steps=np.int64(100_000)).hash("world_model") == d.hash("world_model")
    assert replace(d, wm_steps=100_000.0).hash("world_model") == d.hash("world_model")

def test_burn_in_is_in_the_calibration_hash_group():
    d = Config.default()
    assert d.burn_in == 10
    assert d.hash("calibration") != replace(d, burn_in=4).hash("calibration")
    assert d.hash("agent") != replace(d, burn_in=4).hash("agent")        # agent depends on calibration
    assert d.hash("world_model") == replace(d, burn_in=4).hash("world_model")
    assert Config.tiny().burn_in + Config.tiny().H_max + 1 <= 21         # fits the synthetic episodes

def test_actor_early_stop_fields_are_agent_group_and_tiny_keeps_the_patience():
    """R15: both fields are `agent`-group only; tiny shrinks the check interval (a step count) and keeps the
    patience (a decision rule), with the interval small enough that tiny's run reaches several checks."""
    from bcwm.config import GROUPS
    d, t = Config.default(), Config.tiny()
    assert (d.actor_es_every, d.actor_es_patience) == (2_500, 0)  # 0 = off
    for f in ("actor_es_every", "actor_es_patience"):
        assert [g for g, names in GROUPS.items() if f in names] == ["agent"], f
    for n in (replace(d, actor_es_every=1_000), replace(d, actor_es_patience=4)):
        for g in GROUPS:
            assert (n.hash(g) != d.hash(g)) == (g == "agent"), g
    assert t.actor_es_patience == d.actor_es_patience
    assert 0 < t.actor_es_every < d.actor_es_every
    assert t.ckpt_every % t.actor_es_every == 0 and t.agent_steps // t.actor_es_every >= 5
