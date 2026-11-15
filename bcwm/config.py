"""The one global hyperparameter set. No per-dataset overrides.

`Config` is a frozen dataclass with flat fields (works with `dataclasses.replace`).
`Config.tiny()` shrinks sizes and step counts only, never algorithmic choices.
`cfg.hash(group)` keys cached phase artifacts: it covers only the fields a phase
depends on, so arms that differ only in later phases reuse earlier artifacts.
"""
from __future__ import annotations

import hashlib
import json
import numbers
from dataclasses import dataclass, fields, replace

# hash group -> field names (flat fields on Config)
GROUPS: dict[str, tuple[str, ...]] = {
    "common": ("image", "action_repeat", "gamma", "heldout_frac"),
    "teacher": ("expectile", "iql_temperature", "teacher_steps", "teacher_batch",
                "teacher_lr", "shift_pad", "teacher_tau", "frame_stack"),
    "world_model": ("deter", "stoch", "classes", "hidden", "wm_batch", "seq_len",
                    "wm_steps", "wm_lr", "kl_balance", "kl_free", "w_image", "w_reward",
                    "w_rank", "n_candidates", "perturb_sigma", "rank_margin", "rank_temp"),
    "support": ("pca_dim", "knn_k", "quantile", "support_action_weight"),
    "calibration": ("H_max", "burn_in", "alpha", "err_threshold_rel", "refit_every", "rematch_every",
                    "warmup_steps", "head_hidden", "head_steps"),
    "ensemble": ("n_heads", "ens_steps"),
    "agent": ("agent_steps", "batch_real", "batch_img", "agent_lr", "agent_tau",
              "bc_alpha", "policy_noise", "noise_clip", "policy_delay", "actor_feat_noise",
              "actor_es_every", "actor_es_patience"),
    "eval": ("eval_episodes", "ckpt_every"),
    "budget": ("budget_usd", "reserve_usd", "gpu_usd_per_hour", "max_gpu_hours_per_run"),
}

# Groups whose hashes are folded into a group's hash (phase dependencies).
DEPENDS_ON: dict[str, tuple[str, ...]] = {
    "world_model": ("teacher",),  # ranking needs the teacher
    # heads are fitted on the frozen world model's posterior latents, and
    # train_dyn_ensemble samples with cfg.wm_batch / cfg.seq_len. Defence in depth:
    # the composed key in pipeline.run.cache_keys already embeds wm_id, so this entry
    # protects a direct cfg.hash("ensemble") caller, not the current pipeline path.
    "ensemble": ("world_model",),
    "agent": ("world_model", "support", "calibration", "ensemble"),
}


@dataclass(frozen=True)
class Config:
    # common
    image: int = 64
    action_repeat: int = 2
    gamma: float = 0.99
    heldout_frac: float = 0.1
    # teacher
    expectile: float = 0.7
    iql_temperature: float = 3.0
    teacher_steps: int = 100_000
    teacher_batch: int = 256
    teacher_lr: float = 3e-4
    shift_pad: int = 4
    teacher_tau: float = 0.005
    frame_stack: int = 3  # frames per teacher input; one frame carries no velocity
    # world_model
    deter: int = 512
    stoch: int = 32
    classes: int = 32
    hidden: int = 512
    wm_batch: int = 16
    seq_len: int = 50
    wm_steps: int = 100_000
    wm_lr: float = 3e-4
    kl_balance: float = 0.8
    kl_free: float = 1.0
    w_image: float = 0.5
    w_reward: float = 1.0
    w_rank: float = 1.0
    n_candidates: int = 8
    perturb_sigma: float = 0.3
    rank_margin: float = 0.0
    rank_temp: float = 1.0
    # support
    pca_dim: int = 64
    knn_k: int = 10
    quantile: float = 0.95
    # weight of the standardized action columns in support keys: "balanced" = sqrt(D_state / D_action),
    # or a positive float (see bcwm.support.knn)
    support_action_weight: float | str = "balanced"
    # calibration
    H_max: int = 5
    burn_in: int = 10  # warm-up frames filtered before an open-loop window's start state
    alpha: float = 0.1
    err_threshold_rel: float = 0.5  # pilot retune from 0.1 (gate shut); see plan2-rulings R13
    refit_every: int = 50_000
    rematch_every: int = 10_000  # matched arms re-match their threshold this often between refits
    warmup_steps: int = 10_000
    head_hidden: int = 256
    head_steps: int = 5_000
    # ensemble
    n_heads: int = 5
    ens_steps: int = 20_000
    # agent
    agent_steps: int = 250_000
    batch_real: int = 256
    batch_img: int = 256
    agent_lr: float = 3e-4
    agent_tau: float = 0.005
    bc_alpha: float = 2.5
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2
    # std of the N(0, sigma^2) noise added to agent_feat at the actor's input in the actor loss only (never the
    # critic, the TD target or the rollout); 0.0 = off. Fix 1 of docs/superpowers/findings/2026-11-12-cheetah-flips.md
    actor_feat_noise: float = 0.0
    # actor early stopping (R15): every `actor_es_every` agent steps, check the actor's BC mse on the held-out
    # latents; after `actor_es_patience` consecutive checks without a >= 1% relative gain, restore the best actor
    # and freeze it (and its target). Patience 0 = off: the checks still run as a diagnostic, nothing freezes.
    actor_es_every: int = 2_500
    actor_es_patience: int = 0
    # eval
    eval_episodes: int = 10
    ckpt_every: int = 25_000
    # budget
    budget_usd: float = 500.0
    reserve_usd: float = 150.0
    gpu_usd_per_hour: float = 0.55
    max_gpu_hours_per_run: float = 8.0

    @classmethod
    def default(cls) -> "Config":
        return cls()

    @classmethod
    def tiny(cls) -> "Config":
        """CPU-test config: shrinks sizes and step counts only, never algorithm choices."""
        return replace(
            cls(),
            teacher_steps=20, teacher_batch=8,
            deter=32, stoch=4, classes=4, hidden=32,
            wm_batch=4, seq_len=10, wm_steps=20,
            pca_dim=8, knn_k=3, burn_in=4,
            refit_every=10, rematch_every=5, warmup_steps=5, head_hidden=16, head_steps=20,
            ens_steps=20,
            agent_steps=20, batch_real=8, batch_img=8, actor_es_every=2,
            eval_episodes=1, ckpt_every=10,
        )

    def hash(self, group: str) -> str:
        """10-hex SHA-1 of the sorted field dict of `common` + `group`.

        Dependency hashes (see DEPENDS_ON) are folded in, so changing an upstream
        phase's fields changes every downstream hash.
        """
        if group not in GROUPS:
            raise KeyError(f"unknown hash group {group!r}; known: {sorted(GROUPS)}")
        names = set(GROUPS["common"]) | set(GROUPS[group])
        payload = {n: _canonical(getattr(self, n)) for n in names}
        for dep in DEPENDS_ON.get(group, ()):
            payload[f"_dep_{dep}"] = self.hash(dep)
        blob = json.dumps(payload, sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:10]


#: Fields a recovery tool may lower to fit a run into less GPU memory. Every one of them is in a hash
#: group, so overriding any of them changes the affected phase hashes: an overridden run is a *different*
#: artifact, not a resumption of the original (see `apply_overrides`).
BATCH_FIELDS: tuple[str, ...] = ("teacher_batch", "wm_batch", "batch_real", "batch_img", "seq_len")


def _coerce(name: str, ann: str, raw: str):
    """Coerce the string `raw` to the type named by the annotation `ann` of field `name`."""
    if "bool" in ann:
        if raw.lower() not in ("true", "false"):
            raise ValueError(f"override {name}={raw!r} must be true or false")
        return raw.lower() == "true"
    if "int" in ann and "float" not in ann:
        return int(raw)
    if "float" in ann:
        try:
            return float(raw)
        except ValueError:
            if "str" in ann:  # e.g. support_action_weight: float | str ("balanced")
                return raw
            raise
    return raw


def parse_overrides(items) -> dict:
    """Parse `["wm_batch=8", "batch_real=64"]` into `{"wm_batch": 8, "batch_real": 64}`.

    Each value is coerced with the annotated type of the `Config` field, so ints stay ints and a hash
    payload does not drift between a CLI override and a literal `replace`. Raises `KeyError` for an
    unknown field and `ValueError` for a malformed item or an uncoercible value.
    """
    types = {f.name: f.type for f in fields(Config)}
    out: dict = {}
    for item in items:
        name, sep, raw = str(item).partition("=")
        name, raw = name.strip(), raw.strip()
        if not sep or not name or not raw:
            raise ValueError(f"malformed override {item!r}; expected FIELD=VALUE")
        if name not in types:
            raise KeyError(f"unknown Config field {name!r}; known: {sorted(types)}")
        ann = types[name]
        out[name] = _coerce(name, ann if isinstance(ann, str) else getattr(ann, "__name__", str(ann)), raw)
    return out


def apply_overrides(cfg: Config, overrides: dict) -> Config:
    """`replace(cfg, **overrides)` with a positivity check on the sizing fields.

    This lets an operator or a recovery tool lower batch sizes without editing source. It is
    deliberately *not* a resume: the overridden fields are hashed, so the run writes to new cache keys
    and its results are not comparable with runs at the original sizes.
    """
    for name, value in overrides.items():
        if name in BATCH_FIELDS and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
            raise ValueError(f"{name} must be a positive int, got {value!r}")
    return replace(cfg, **overrides)


def _canonical(value):
    """Numerically equal values (1, 1.0, np.int64(1)) hash identically."""
    if isinstance(value, numbers.Real):
        return float(value)
    return value


# Guard: every Config field belongs to exactly one group.
_grouped = [n for names in GROUPS.values() for n in names]
if sorted(_grouped) != sorted(f.name for f in fields(Config)):
    raise RuntimeError("GROUPS out of sync with Config fields")
