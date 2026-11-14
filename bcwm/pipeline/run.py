"""`run_arm`: Phases 0-3 for one (arm, task, dataset, seed), with every phase artifact cached.

    Phase 0  IQL teacher                     cache group `teacher`     (only when the world model is ranked)
    Phase 1  world model (+ ranking loss)    cache group `world_model`
    Phase 2  kNN support on frozen latents   cache group `support`
             dynamics ensemble (`ensemble`)  cache group `ensemble`
    Phase 3  TD3+BC agent, logging one metrics row per checkpoint

Cache keys are `{task}-{dataset}-s{seed}-{cfg.hash(group)}-v{tag}` (see `cache_keys`); the support and
ensemble keys also carry the world-model id, since they are built on its latents. The `v{tag}` part is a
digest of the `ARTIFACT_VERSION` entries the artifact depends on: bump a group's version when its code
changes what it builds, and that group and everything built on it are rebuilt. `agent_feat` is a version with
no cache group of its own: the definition of the agent's latent features, salted into the support and ensemble
keys only. The train / held-out split
depends on the run seed only, so the seed in the key pins the split. The arms with
`ARMS[arm].ranked == False` (`base` and the no-ranking ablation `no_rank`) train their world model with
`replace(cfg, w_rank=0.0)`, which hashes differently from the ranked one and therefore gets its own
entry, shared by those two arms (`run_arm(replace(cfg, w_rank=0.0), "ours", ...)` reuses it too).
Each trained artifact (teacher, world model, ensemble) gets a training log `{key}.log.jsonl` next to its
pickle (see `bcwm.train_log`). Latents are re-encoded on every run (never cached). All arms of one seed
share the same RNG keys, so they see the same real-batch stream.

Run stamp. Every metrics row carries `config_stamp = run_stamp(cfg)`: the `agent` and `eval` hashes (the
`agent` hash folds in the world-model, support, calibration and ensemble ones) plus the digest of all
`ARTIFACT_VERSION` entries. It identifies which config and code produced a run, so the launchers can refuse
to reuse (and the reports can flag) runs that another config or code version wrote. It is written into
rows only: it is not part of any cache key. Adding or changing any `Config` field in the `agent` group changes
`cfg.hash('agent')`, which restamps `config_stamp` and `run_id`, so `bcwm.pipeline.pilot`'s stale check flags every
complete run in the plan.

Flip columns. Each row also carries `bcwm.eval.flips.FLIP_COLUMNS` (flip_rate, n_flipped, n_eval_episodes,
gap_unflipped, flip_source, flip_rule) and `bcwm.eval.diagnostic.UNFLIPPED_KEYS` (the oracle Bellman / latent
errors on unflipped episodes only, from the same checkpoint key and windows as the oracle `KEYS`): additive,
post-hoc columns for re-testing the diagnostic with flipped episodes separated. After every checkpoint `run_arm`
also rewrites `flips.json` / `flips.md` in the run directory (`write_flip_report`: the `flip_report` views over
the rows so far), so a new run yields the flip-separated statistic inline, with no checkpoint replay. They change no Config field, hash, cache key or `config_stamp`; `flip_rule` records the
detector's definition in the row instead.

Checkpoint rows also carry the exploratory `diagnostic.COVERAGE_KEYS` columns (`coverage_metrics`, under its own
`_key(seed, "coverage")`, so the `KEYS` values and every RNG stream before it are unchanged). They add no config
field and no artifact version, so neither the run stamp nor any cache key moves. Each of these post-hoc groups
(flip columns, `UNFLIPPED_KEYS`, `COVERAGE_KEYS`) is computed under a guard: an exception is logged and the group's
keys are written as null, with a "<group> failed at step <n>: <ExcType>" entry in the row's `warnings`, so an
exploratory column cannot kill a GPU run and the failure shows in `metrics.jsonl`.
"""
import hashlib
import json
import logging
import numbers
import time
import zlib
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import jax
import numpy as np

from bcwm.agent import recalib
from bcwm.agent.latents import encode_episodes
from bcwm.agent.td3bc import ARMS, AgentContext, target_value, train_agent
from bcwm.config import Config
from bcwm.data.vd4rl import _AUTO, load_episodes, resolve_dir, split_episodes
from bcwm.envs.dmc import make_env
from bcwm.eval.diagnostic import COVERAGE_KEYS, UNFLIPPED_KEYS, checkpoint_metrics, coverage_metrics, unflipped_oracle_metrics
from bcwm.eval.evaluate import evaluate
from bcwm.eval.flips import FLIP_COLUMNS, flip_columns, flip_labels
from bcwm.pipeline.flip_report import build_flip_report, flip_summary, summary_to_json
from bcwm.pipeline.artifacts import ArtifactCache, atomic_pickle
from bcwm.pipeline.costlog import CostLedger
from bcwm.stopping import train_dyn_ensemble
from bcwm.support.knn import KnnSupport, support_key
from bcwm.teacher.iql import train_teacher
from bcwm.train_log import jsonable_row as _jsonable_row
from bcwm.world_model.ranking import fit_teacher_support, make_rank_fn
from bcwm.world_model.train import train_world_model

log = logging.getLogger(__name__)

PHASES = ("phase0_teacher", "phase1_world_model", "phase2_support", "phase3_agent")
METRICS_FILE = "metrics.jsonl"
FLIP_SUMMARY_FILE = "flips.json"   # rewritten after every checkpoint by `write_flip_report` (post-hoc views)
FLIP_REPORT_FILE = "flips.md"

# Code version of each cached artifact group, salted into the cache keys (see `cache_keys`). Bump an
# entry when a code change alters what that group builds; Config fields are covered by `cfg.hash`.
ARTIFACT_VERSION: dict[str, int] = {
    "teacher": 1,
    "world_model": 1,
    "support": 2,   # 2: action columns weighted by `support_action_weight` (final review C2)
    "ensemble": 1,
    # Not a cached group: the definition of the agent's latent features (`rssm.agent_feat`). Folded into the
    # support and ensemble keys, which are fit on those features, but not into the world-model key (its ranking
    # support is on teacher features). 1: deter + class probabilities instead of the sampled code (R14).
    "agent_feat": 1,
}


@dataclass(frozen=True)
class RunSummary:
    out_dir: Path
    final_score: float
    final_gap: float
    n_checkpoints: int
    gpu_hours_by_phase: dict[str, float]


class _PhaseClock:
    """Wall-clock seconds per phase. A phase entered inside another one (the teacher, built lazily
    inside the world-model build) takes its time away from the outer phase."""

    def __init__(self):
        self.seconds: dict[str, float] = {}
        self._stack: list[list] = []  # [name, time of last (re)start]

    @contextmanager
    def phase(self, name: str):
        now = time.perf_counter()
        if self._stack:
            outer, started = self._stack[-1]
            self.seconds[outer] += now - started
        self._stack.append([name, now])
        self.seconds.setdefault(name, 0.0)
        try:
            yield
        finally:
            now = time.perf_counter()
            name, started = self._stack.pop()
            self.seconds[name] += now - started
            if self._stack:
                self._stack[-1][1] = now


def _key(seed: int, name: str):
    """Deterministic PRNG key for (seed, purpose); the same for every arm."""
    return jax.random.fold_in(jax.random.PRNGKey(seed), zlib.crc32(name.encode()))


def _version_tag(*groups: str) -> str:
    """`v` + a short digest of the ARTIFACT_VERSION entries of `groups`."""
    blob = json.dumps({g: ARTIFACT_VERSION[g] for g in groups}, sort_keys=True)
    return "v" + hashlib.sha1(blob.encode()).hexdigest()[:6]


def run_stamp(cfg: Config) -> str:
    """`{agent hash}-{eval hash}-{version tag of every artifact group}`: the identity of the config and code a
    run's rows came from. Taken from the run's `cfg`, not an arm's derived world-model config, so every arm of
    one config shares it (the arm is a column of its own). Written to rows as `config_stamp`; no cache key
    uses it."""
    return f"{cfg.hash('agent')}-{cfg.hash('eval')}-{_version_tag(*ARTIFACT_VERSION)}"


def run_id(cfg: Config, arm: str, task: str, dataset: str, seed: int) -> str:
    """`{task}-{dataset}-s{seed}-{arm}-{agent hash}`: the run's name in the cost ledger. The agent hash folds in
    every upstream group, so any agent-side change (e.g. `actor_feat_noise`) gives a new id."""
    return f"{task}-{dataset}-s{seed}-{arm}-{cfg.hash('agent')}"


def latent_keys(seed: int):
    """(train, held-out) keys with which `run_arm` encodes the Phase-2/3 latents of seed `seed`."""
    return tuple(jax.random.split(_key(seed, "latents")))


def fit_latent_support(cfg: Config, train_lat, held_lat) -> KnnSupport:
    """The Phase-2 support index on world-model latents: keys `support_key(feat, action)` of the train
    latents (index) and held-out latents (threshold), action columns weighted by
    `cfg.support_action_weight`."""
    return KnnSupport.fit(support_key(train_lat.feat, train_lat.action), support_key(held_lat.feat, held_lat.action),
                          cfg.pca_dim, cfg.knn_k, cfg.quantile, action_dim=train_lat.action.shape[-1],
                          action_weight=cfg.support_action_weight)


def cache_keys(cfg: Config, arm: str, task: str, dataset: str, seed: int) -> dict[str, str]:
    """Cache key of each artifact group for this run (see the module docstring).

    The world-model key also carries the `support` hash (and the teacher and support versions) when the
    model is ranked, because the ranking mask comes from a teacher-feature kNN support fit with the
    support fields; an unranked model ignores them, so `base` and `no_rank` (the `ARMS[arm].ranked ==
    False` arms) keep sharing one entry. The support and ensemble keys carry that same world-model id, and the
    ensemble key also carries the `calibration` hash because its MLPs are sized by `head_hidden`. Both also carry
    the `agent_feat` version, because both are fit on the agent's latent features."""
    wm_cfg = cfg if ARMS[arm].ranked else replace(cfg, w_rank=0.0)
    base = f"{task}-{dataset}-s{seed}"
    ranked = wm_cfg.w_rank > 0
    wm_id = (wm_cfg.hash("world_model") + (f"-{wm_cfg.hash('support')}" if ranked else "")
             + "-" + _version_tag("world_model", *(("teacher", "support") if ranked else ())))
    return {"teacher": f"{base}-{wm_cfg.hash('teacher')}-{_version_tag('teacher')}",
            "world_model": f"{base}-{wm_id}",
            "support": f"{base}-{wm_id}-{cfg.hash('support')}-{_version_tag('support', 'agent_feat')}",
            "ensemble": f"{base}-{wm_id}-{cfg.hash('ensemble')}-{cfg.hash('calibration')}"
                        f"-{_version_tag('ensemble', 'agent_feat')}"}


def _agent_columns(metrics: dict) -> dict:
    """`agent_<name>: float` for every scalar number in the agent's `ctx.metrics` (losses, err_threshold,
    matching targets); lists and strings (`warnings`) are skipped. Non-finite values stay NaN / inf here
    and become null (listed under `nonfinite`) in `_jsonable_row`."""
    out = {}
    for k, v in metrics.items():
        if isinstance(v, (np.ndarray, jax.Array)) and v.ndim == 0:
            v = v.item()
        if isinstance(v, (numbers.Real, np.number)) and not isinstance(v, bool):
            out[f"agent_{k}"] = float(v)
    return out


def _save_checkpoint(out_dir: Path, step: int, agent, ctx: AgentContext) -> Path:
    """Pickle the agent params and the estimator context (head, calib, threshold), as host arrays, to
    `out_dir/ckpt_{step:07d}.pkl` (atomically)."""
    path = Path(out_dir) / f"ckpt_{step:07d}.pkl"
    atomic_pickle(path, jax.device_get({"step": step, "agent": agent, "head": ctx.head, "calib": ctx.calib,
                                        "threshold": ctx.threshold}))
    return path


def checkpoint_row(cfg: Config, arm: str, task: str, dataset: str, seed: int, step: int, wm, agent,
                   ctx: AgentContext, ens, held_eps: list[dict], held_lat, env_factory: Callable, stamp: str) -> dict:
    """The strict-JSON metrics row of one checkpoint: evaluate the policy (eval seed
    `seed * 1000 + step // ckpt_every`), the diagnostic `KEYS`, the flip columns (`bcwm.eval.flips`), the exploratory
    `COVERAGE_KEYS` (own key `_key(seed, "coverage")`), and the run's bookkeeping. `run_arm` writes it per checkpoint; `scripts/diag_flips.py` rebuilds it from a saved
    checkpoint with the same keys, so the two agree. The three post-hoc groups (flip columns, `UNFLIPPED_KEYS`,
    `COVERAGE_KEYS`) go through `_secondary`: a failure in one is logged, appended to the row's `warnings` (after the
    agent's own) as "<group> failed at step <n>: <ExcType>", and fills that group with NaN (null in the row), so an
    exploratory column cannot kill a GPU run and the failure is visible from `metrics.jsonl` alone."""
    result = evaluate(cfg, task, wm, agent, seed * 1000 + step // cfg.ckpt_every, cfg.eval_episodes, env_factory)
    ck_key = jax.random.fold_in(_key(seed, "checkpoint"), step)
    diag = checkpoint_metrics(cfg, wm, agent, ctx, ens, result, held_eps, ck_key, held_lat=held_lat)
    warnings = list(ctx.metrics.get("warnings", []))
    flips = _secondary("flip columns", step, FLIP_COLUMNS, warnings, lambda: flip_columns(result.episodes, result.episode_gaps))
    # same key: the unflipped errors use the same windows as the oracle KEYS (bit-identical with no flips)
    unflipped = _secondary("unflipped oracle errors", step, UNFLIPPED_KEYS, warnings, lambda: unflipped_oracle_metrics(
        cfg, wm, agent, ctx, result.episodes, flip_labels(result.episodes), ck_key))
    coverage = _secondary("coverage", step, COVERAGE_KEYS, warnings, lambda: coverage_metrics(
        cfg, wm, agent, ctx, result, held_eps, jax.random.fold_in(_key(seed, "coverage"), step)))
    row = {"arm": arm, "task": task, "dataset": dataset, "seed": seed, "step": step,
           "score": result.score, "gap": result.gap, "start_q": result.start_q,
           "v_scale": recalib.value_scale(cfg, target_value, agent, held_lat), "mean_len": ctx.mean_len,
           "zero_len_frac": ctx.zero_len_frac,
           "threshold": None if ctx.threshold is None else float(ctx.threshold), **diag,
           **flips, **unflipped, **coverage, "config_stamp": stamp,
           **_agent_columns(ctx.metrics), "warnings": warnings}
    return _jsonable_row(row)


def _secondary(name: str, step: int, keys: tuple, warnings: list, fn: Callable[[], dict]) -> dict:
    """`fn()` for a post-hoc column group of `checkpoint_row`; on any exception, log it, append
    "<name> failed at step <step>: <ExcType>" to `warnings` (the row's list) and return `keys` all NaN."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - an exploratory column must not cost a GPU run
        log.warning("%s failed at step %d: %r; logging NaN", name, step, e)
        warnings.append(f"{name} failed at step {step}: {type(e).__name__}")
        return dict.fromkeys(keys, float("nan"))


def write_flip_report(out_dir: Path, rows: list[dict], title: str, n_boot: int = 2000) -> None:
    """Rewrite `out_dir/FLIP_SUMMARY_FILE` (`flip_summary` as JSON) and `FLIP_REPORT_FILE` (markdown) from the
    run's rows so far; `run_arm` calls it after every checkpoint, so the flip-separated diagnostic of a run needs
    no replay and a crashed run keeps a partial one. CPU only (a few seconds per call). Secondary output: any
    failure is logged and written into the report, never raised, so it cannot kill the run."""
    try:
        summary = flip_summary(rows, n_boot)
        payload = json.dumps({"views": summary_to_json(summary), "excluded_steps": []}, indent=1, allow_nan=False)
        text = build_flip_report(rows, n_boot=n_boot, title=title, summary=summary)
    except Exception as e:  # noqa: BLE001 - a post-hoc report must not cost a GPU run
        log.warning("flip report failed after %d rows: %r", len(rows), e)
        payload, text = None, f"## {title}\n\nflip report failed after {len(rows)} rows: {e!r}\n"
    for name, content in ((FLIP_SUMMARY_FILE, payload), (FLIP_REPORT_FILE, text)):
        if content is None:
            continue
        try:  # disk full, permissions, a vanished out_dir: log, never kill the run
            tmp = out_dir / f".{name}.tmp"
            tmp.write_text(content if content.endswith("\n") else content + "\n")
            tmp.replace(out_dir / name)
        except OSError as e:
            log.warning("could not write %s after %d rows: %r", name, len(rows), e)


def _fresh_log(cache: ArtifactCache, group: str, key: str) -> Path:
    """The training-log path next to the artifact, emptied: only a build writes it, and a rebuild
    (after a crash or a corrupt pickle) starts a new log rather than appending to the old one."""
    path = cache.log_path(group, key)
    path.unlink(missing_ok=True)
    return path


def run_arm(cfg: Config, arm: str, task: str, dataset: str, seed: int, data_root, cache_root, out_dir,
            env_factory: Callable = make_env, expected_len=_AUTO,
            ledger: CostLedger | None = None) -> RunSummary:
    """Run Phases 0-3 for `arm` and write one JSON line per agent checkpoint to `out_dir/metrics.jsonl`
    (truncated at the start of the run); each line also carries every scalar of the agent's
    `ctx.metrics` as `agent_<name>`. Each checkpoint's agent params and estimator context are pickled
    to `out_dir/ckpt_{step:07d}.pkl`. Each phase's wall-clock time is returned as GPU-hours and, with a
    `ledger`, recorded there (even if the run fails part-way). `expected_len` goes to `load_episodes`."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; known: {sorted(ARMS)}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / METRICS_FILE
    metrics_path.write_text("")

    eps = load_episodes(resolve_dir(Path(data_root), task, dataset), cfg.action_repeat, expected_len=expected_len)
    train_eps, held_eps = split_episodes(eps, cfg.heldout_frac, seed)

    cache = ArtifactCache(Path(cache_root))
    wm_cfg = cfg if ARMS[arm].ranked else replace(cfg, w_rank=0.0)  # `base`, `no_rank`: an unranked world model
    keys = cache_keys(cfg, arm, task, dataset, seed)
    clock = _PhaseClock()
    rid = run_id(cfg, arm, task, dataset, seed)
    stamp = run_stamp(cfg)
    rows: list[dict] = []
    try:
        def build_world_model():
            rank_fn = None
            if wm_cfg.w_rank > 0:
                with clock.phase("phase0_teacher"):
                    teacher = cache.get_or_build("teacher", keys["teacher"], lambda: train_teacher(
                        wm_cfg, train_eps, _key(seed, "teacher"), log_path=_fresh_log(cache, "teacher", keys["teacher"])))
                    teacher_support = fit_teacher_support(teacher, train_eps, held_eps, wm_cfg)
                rank_fn = make_rank_fn(teacher, teacher_support, wm_cfg)
            return train_world_model(wm_cfg, train_eps, _key(seed, "world_model"), rank_fn,
                                     log_path=_fresh_log(cache, "world_model", keys["world_model"]))

        with clock.phase("phase1_world_model"):
            wm = cache.get_or_build("world_model", keys["world_model"], build_world_model)

        with clock.phase("phase2_support"):
            k_lat_tr, k_lat_ho = latent_keys(seed)
            latents = (encode_episodes(wm, train_eps, k_lat_tr), encode_episodes(wm, held_eps, k_lat_ho))
            train_lat, held_lat = latents
            support = cache.get_or_build("support", keys["support"],
                                         lambda: fit_latent_support(cfg, train_lat, held_lat))
            ens = None
            if arm == "ensemble":
                ens = cache.get_or_build("ensemble", keys["ensemble"], lambda: train_dyn_ensemble(
                    cfg, wm, train_eps, _key(seed, "ensemble"), log_path=_fresh_log(cache, "ensemble", keys["ensemble"])))

        def on_checkpoint(step: int, agent, ctx: AgentContext) -> None:
            _save_checkpoint(out_dir, step, agent, ctx)
            row = checkpoint_row(cfg, arm, task, dataset, seed, step, wm, agent, ctx, ens, held_eps, held_lat,
                                 env_factory, stamp)
            rows.append(row)
            with open(metrics_path, "a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            write_flip_report(out_dir, rows, f"Diagnostic with flips separated: {task} / {dataset}, {arm} s{seed}")

        with clock.phase("phase3_agent"):
            train_agent(cfg, ARMS[arm], wm, train_eps, held_eps, support, ens, _key(seed, "agent"),
                        on_checkpoint, latents=latents)
    finally:
        hours = {p: clock.seconds.get(p, 0.0) / 3600.0 for p in PHASES}
        if ledger is not None:
            for phase, h in hours.items():
                ledger.record(rid, phase, h, cfg.gpu_usd_per_hour)

    if not rows:
        raise ValueError(f"no checkpoint was logged (agent_steps={cfg.agent_steps}); nothing to summarise")
    log.info("%s: score %.2f, gap %.2f after %d checkpoints", rid, rows[-1]["score"], rows[-1]["gap"], len(rows))
    return RunSummary(out_dir, rows[-1]["score"], rows[-1]["gap"], len(rows), hours)


def summary_dict(summary: RunSummary) -> dict:
    """JSON-ready form of a RunSummary."""
    d = asdict(summary)
    d["out_dir"] = str(summary.out_dir)
    return d
