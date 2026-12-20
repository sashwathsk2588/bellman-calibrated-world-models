"""Mechanism check (Phase B): at matched rollout length, does the calibrated Bellman stop signal keep imagined steps
with lower realised Bellman-target error than ensemble disagreement?

Post-hoc, and read against ruling R16 (`docs/superpowers/plans/2026-10-23-bcwm-plan2-rulings.md`; spec
`docs/superpowers/specs/2026-12-07-mechanism-check-then-mixed-pilot-design.md` §4), which fixes the rule before any
data exists. The statistics are the `MECH_*` constants and the functions at the end of `bcwm.eval.diagnostic`; this
script feeds them windows from a finished run's checkpoints.

Author commands (run from the repo root on a GPU Pod with EGL rendering; the inputs must first be regenerated as
docs/cloud.md's "Regeneration prerequisite" section says, then the read-only preflight there; each `--dry-run` first,
which checks every input and measures nothing). The overrides are the runs' own, from `runs/g2/g2.log:22` and
`runs/g3/g3.log:24`. Outputs go to `/workspace/mech/`, outside
`/workspace/runs`: the volume mounts read-write, and docs/cloud.md keeps outputs out of the run records.

    python scripts/mechanism_check.py --data-root /data/vd4rl --cache-root /cache --run-dir /workspace/runs/g2/ours-s0 --override actor_es_patience=4 --override agent_steps=100000 --override eval_episodes=30 --dry-run
    python scripts/mechanism_check.py --data-root /data/vd4rl --cache-root /cache --run-dir /workspace/runs/g2/ours-s0 --override actor_es_patience=4 --override agent_steps=100000 --override eval_episodes=30 --csv /workspace/mech/g2.csv --summary-json /workspace/mech/g2.json
    python scripts/mechanism_check.py --data-root /data/vd4rl --cache-root /cache --run-dir /workspace/runs/g3/g3a-ours-es0 --override actor_es_patience=0 --override agent_steps=100000 --override eval_episodes=30 --dry-run
    python scripts/mechanism_check.py --data-root /data/vd4rl --cache-root /cache --run-dir /workspace/runs/g3/g3a-ours-es0 --override actor_es_patience=0 --override agent_steps=100000 --override eval_episodes=30 --csv /workspace/mech/g3a.csv --summary-json /workspace/mech/g3a.json
    python scripts/mechanism_check.py --combine /workspace/mech/g2.json /workspace/mech/g3a.json

If the preflight shows g3a's checkpoints missing, R16's fallback applies, and it must be asked for explicitly:

    python scripts/mechanism_check.py --combine /workspace/mech/g2.json --fallback

What it measures (spec §4.1). On real episodes it rolls the world model open-loop under the episode's real actions
for H_max steps from a burn-in-filtered start (`recalib.sample_segments` + `recalib.segment_errors`, kind
`bellman`, value `target_value` with the checkpoint's `ck["agent"]`, the `coverage_samples` window). So the
realised k-step Bellman-target error is known for every step. Each step is scored by every signal in `SIGNALS` on
the same `(f_{k-1}, a_{k-1}, k)` a rollout scores (`StopSignal.score(inputs.feat_prev[:, k-1], inputs.action[:,
k-1], k)`, `bcwm/agent/rollout.py:56`), except `horizon`, whose scores are `diagnostic.horizon_scores` (`k - u_i`,
equivalent to `recalib.horizon_thresholds`). One support mask, `support.in_support(support_key(f, a))` from the
cached kNN support, gates every signal identically. A window is cut at its first failing step.

Matched length. Per checkpoint, L = min(logged `mean_len` of that checkpoint's `metrics.jsonl` row, 0.8 x the
support-only length) (`diagnostic.capped_target`; capped checkpoints are flagged). `recalib.matched_threshold` is
called ONCE per signal per checkpoint, on the threshold-source windows (`policy`; `heldout` under `--no-policy`,
flagged `threshold_source=heldout`), and that threshold is reused for every set and every bootstrap draw. A
report-only sweep L in {1, 2, 3, 4, H_max/2} (de-duplicated) matches each signal once more per L; its rows carry
`sweep=1` and never enter the summary JSON or the verdict. Primary rows carry `sweep=0`.

Sets: `heldout` (held-out dataset episodes at the logged actions; control), `policy` (the checkpoint's own
evaluation episodes, eval seed `seed * 1000 + step // ckpt_every` as `run_arm`; needs rendering), and
`policy_flipped` / `policy_unflipped` (the `policy` windows split by `bcwm.eval.flips`). Windows are drawn per
episode (`--windows-per-episode`), as in `check_coverage.episode_coverage`; episodes shorter than one window are
dropped.

Usable checkpoints (R16): one with no Bellman head / calibrator yet, or whose match falls back (a warning) for ours
or ensemble, is excluded from the run's statistic (`excluded_steps`). A match-fallback exclusion still writes its
rows (with `match_warning`); a checkpoint with no head / calibrator writes none, since it has no signal to score. The summary uses
the threshold-source set at the primary L: d = ensemble - ours kept-step mean realised error, pooled as the mean
over usable checkpoints, with `diagnostic.paired_diff_ci` (episodes resampled within each checkpoint, paired across
signals, `--n-boot` draws). Overlap is the ours-vs-ensemble Jaccard of kept (window, k) steps pooled over the usable
checkpoints. `passes` is `diagnostic.run_passes`. `horizon_d` / `horizon_lo` / `horizon_hi` is the same CI with
a = horizon, b = ours: report-only (spec §4.4), never in `passes`. A NaN number is written to the JSON as null, and
`--combine` reads null as NaN.

`--combine JSON [JSON ...]` prints each run's d / CI / overlap / passes and its horizon - ours CI, then
`VERDICT: pass|mixed|fail` (`diagnostic.overall_verdict`). It refuses (exit 2) a JSON whose `threshold_source` is
not `policy`. Two or more JSONs print `runs: N`; exactly one needs `--fallback` (else exit 2) and prints
`runs: 1 (fallback)`. The fallback is never inferred from a missing file. Two JSONs with the same `run_dir` are
refused (exit 2): one run would be counted twice.

`--dry-run`: run identity, config-stamp check, loads (does not use) the world model / support / ensemble cache
entries, checks that every selected checkpoint has a `mean_len` row, that the V-D4RL directory resolves and holds a
`*.npz` (a glob: no episode is loaded), and that every checkpoint pickle reads (exit 2 naming the file if not). Its
`dry run OK:` line reports the dataset directory and how many checkpoints have both head and calibrator ("usable",
the rest are excluded when measuring); fewer than 2 usable prints a warning to stderr (R16: such a run does not
pass) but still exits 0. No windows, no environment.

Limitations (spec §8). The windows are open-loop: the real action sequence replayed in the model, not the
closed-loop imagined rollout whose actions come from imagined latents, so this measures the signals on the states
the data (or the policy) visits, not on the rollout's own drift. The `policy` sets need rendering: a GPU Pod with
EGL is the project's tested route; CPU/OSMesa rendering has never been exercised here.

Exit codes: 0 done (whatever the verdict); 2 missing artifacts, checkpoints or `mean_len`, stamp / identity errors,
a refused `--combine`, or (dry run) a missing or empty dataset directory or an unreadable checkpoint pickle. Nothing is trained and nothing in the cache is written.
"""
import argparse
import csv
import json
import math
import pickle
import sys
import warnings
from pathlib import Path

import jax
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_coverage  # noqa: E402  (sibling script: identity, stamps, checkpoints, cache loading)
from check_coverage import (METRICS_FILE, _load, checkpoint_paths, checkpoint_usability, dataset_problem,  # noqa: E402
                            resolve_identity, run_dir_stamps)

from bcwm.agent import recalib  # noqa: E402
from bcwm.agent.td3bc import target_value  # noqa: E402
from bcwm.config import Config, apply_overrides, parse_overrides  # noqa: E402
from bcwm.data.vd4rl import _AUTO, load_episodes, resolve_dir, split_episodes  # noqa: E402
from bcwm.envs.dmc import make_env  # noqa: E402
from bcwm.eval import diagnostic as dg  # noqa: E402
from bcwm.eval.evaluate import evaluate  # noqa: E402
from bcwm.pipeline.artifacts import ArtifactCache  # noqa: E402
from bcwm.pipeline.run import cache_keys, run_stamp  # noqa: E402
from bcwm.stopping import StopSignal  # noqa: E402
from bcwm.support.knn import support_key  # noqa: E402

SIGNALS = ("calibrated_bellman", "ensemble", "raw_bellman", "horizon")
OURS, ENS, HORIZON = "calibrated_bellman", "ensemble", "horizon"
SETS = ("heldout", "policy", "policy_flipped", "policy_unflipped")
CSV_FIELDS = ("arm", "task", "dataset", "seed", "step", "set", "signal", "sweep", "L", "capped", "threshold",
              "threshold_source", "match_warning", "kept_err", "n_kept", "jaccard_vs_ours", "spearman_score_err")


def logged_mean_len(run_dir: Path, step: int) -> float:
    """The `mean_len` of the run's `metrics.jsonl` row at `step` (the last such row if repeated); ValueError naming
    the step when there is none. Torn lines are skipped."""
    path = Path(run_dir) / METRICS_FILE
    found = None
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line) if line.strip() else None
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("step") == step and row.get("mean_len") is not None:
                found = float(row["mean_len"])
    if found is None:
        raise ValueError(f"no mean_len row for step {step} in {path}")
    return found


def sweep_targets(cfg: Config) -> list[float]:
    """The report-only L sweep (spec §4.1): {1, 2, 3, 4, H_max / 2}, de-duplicated and sorted."""
    return sorted({1.0, 2.0, 3.0, 4.0, cfg.H_max / 2})


class Windows:
    """One set's windows: realised error [M, K], scores {signal: [M, K]}, support [M, K], and the episode of each
    window (0..n_episodes-1)."""

    def __init__(self, err, scores, support, episode_of_window, n_episodes):
        self.err, self.scores, self.support = err, scores, support
        self.episode_of_window, self.n_episodes = episode_of_window, n_episodes

    def subset(self, episode_mask):
        """The windows of the episodes where `episode_mask` is True, episodes re-indexed from 0."""
        episode_mask = np.asarray(episode_mask, bool)
        new_index = np.cumsum(episode_mask) - 1
        keep = episode_mask[self.episode_of_window]
        return Windows(self.err[keep], {s: v[keep] for s, v in self.scores.items()}, self.support[keep],
                       new_index[self.episode_of_window[keep]], int(episode_mask.sum()))


def build_windows(cfg: Config, wm, agent, support, signals: dict, eps: list[dict], n_per: int, seed: int,
                  key) -> tuple[Windows, np.ndarray]:
    """(windows, kept): `n_per` windows per usable episode of `eps` (those with at least burn_in + H_max + 1
    entries), scored by every signal, with one support mask; `kept` indexes the usable episodes in `eps`."""
    K = cfg.H_max
    length = cfg.burn_in + K + 1
    kept = np.asarray([i for i, e in enumerate(eps) if len(e["action"]) >= length], np.int64)
    if kept.size == 0:
        raise ValueError(f"no episode has at least {length} entries (burn_in + H_max + 1)")
    feats, acts, errs = [], [], []
    for i, ep_idx in enumerate(kept):
        segs = recalib.sample_segments([eps[ep_idx]], n_per, K, np.random.default_rng([seed, i]), cfg.burn_in)
        inputs, err = recalib.segment_errors(wm, target_value, agent, segs, K, "bellman",
                                             jax.random.fold_in(key, i), cfg.burn_in)
        feats.append(np.asarray(inputs.feat_prev))
        acts.append(np.asarray(inputs.action))
        errs.append(np.asarray(err, np.float64))
    f, a, err = np.concatenate(feats), np.concatenate(acts), np.concatenate(errs)
    episode_of_window = np.repeat(np.arange(kept.size), n_per)
    assert episode_of_window.max() < kept.size, "episode index out of range"
    M = err.shape[0]
    sup = np.stack([np.asarray(support.in_support(support_key(f[:, k - 1], a[:, k - 1]))) for k in range(1, K + 1)],
                   axis=1).astype(bool)
    scores = {}
    for name in SIGNALS:
        if name == HORIZON:
            scores[name] = dg.horizon_scores(M, K, seed)
        else:
            scores[name] = np.stack([np.asarray(signals[name].score(f[:, k - 1], a[:, k - 1], k), np.float64)
                                     for k in range(1, K + 1)], axis=1)
    return Windows(err, scores, sup, episode_of_window, int(kept.size)), kept


def match(win: Windows, signal: str, target: float) -> tuple[float, str]:
    """One `recalib.matched_threshold` call: the threshold giving mean kept length `target` on `win`."""
    s, sup = win.scores[signal], win.support
    thr, warn = recalib.matched_threshold(lambda t: dg.kept_lengths(s, sup, t), target, s)
    return float(thr), warn or ""


def masks(win: Windows, thresholds: dict) -> dict:
    K = win.err.shape[1]
    return {s: dg.kept_mask(dg.kept_lengths(win.scores[s], win.support, thresholds[s]), K) for s in SIGNALS}


def _spearman(score, err) -> float:
    score, err = np.ravel(score), np.ravel(err)
    ok = np.isfinite(err) & ~np.isnan(score)
    if ok.sum() < 3:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(stats.spearmanr(score[ok], err[ok]).statistic)


def _fmt(x) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.6g}"


def _json_num(x):
    """A finite float, else None (JSON null): `json.dumps` must never emit a bare NaN / Infinity."""
    return float(x) if x is not None and math.isfinite(float(x)) else None


def _num(x) -> float:
    return float("nan") if x is None else float(x)


def combine(paths: list[Path], fallback: bool) -> int:
    runs = []
    for p in paths:
        try:
            runs.append(json.loads(Path(p).read_text()))
        except (OSError, json.JSONDecodeError) as e:
            print(f"error: cannot read summary {p}: {e}", file=sys.stderr)
            return 2
    bad = [str(p) for p, r in zip(paths, runs) if r.get("threshold_source") != "policy"]
    if bad:
        print(f"error: thresholds not fitted on policy windows in {', '.join(bad)} (--no-policy answers a "
              f"different question); refusing to combine", file=sys.stderr)
        return 2
    seen: dict = {}
    for p, r in zip(paths, runs):
        if r.get("run_dir") in seen:
            print(f"error: {p} and {seen[r.get('run_dir')]} are both run_dir {r.get('run_dir')}; one run would be "
                  f"counted twice, refusing to combine", file=sys.stderr)
            return 2
        seen[r.get("run_dir")] = p
    if len(runs) == 1 and not fallback:
        print("error: one summary given; R16's g2-only fallback must be asked for with --fallback", file=sys.stderr)
        return 2
    print(f"runs: {len(runs)}" + (" (fallback)" if len(runs) == 1 else ""))
    for r in runs:
        print(f"  {r.get('run_dir')}: d {_num(r.get('d')):.4g} [{_num(r.get('lo')):.4g}, {_num(r.get('hi')):.4g}]"
              f"{' insufficient data' if r.get('insufficient') else ''}, overlap {_num(r.get('overlap')):.3f}, "
              f"usable {r.get('n_usable')}, passes {r.get('passes')}; horizon - ours "
              f"{_num(r.get('horizon_d')):.4g} [{_num(r.get('horizon_lo')):.4g}, {_num(r.get('horizon_hi')):.4g}]")
    verdict = dg.overall_verdict([bool(r.get("passes")) for r in runs], [_num(r.get("overlap")) for r in runs])
    print(f"VERDICT: {verdict}")
    return 0


def main(argv=None, env_factory=make_env, flip_fns=None) -> int:
    """`flip_fns` = (flip_labels, flip_source) for the flipped / unflipped split; default `bcwm.eval.flips`."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", help="default: from the run's metrics.jsonl")
    ap.add_argument("--dataset", help="default: from the run's metrics.jsonl")
    ap.add_argument("--seed", type=int, help="default: from the run's metrics.jsonl")
    ap.add_argument("--arm", help="whose world model (default: from the run's metrics.jsonl)")
    ap.add_argument("--data-root", type=Path, help="required unless --combine")
    ap.add_argument("--cache-root", type=Path, help="required unless --combine")
    ap.add_argument("--run-dir", type=Path, help="the run's out_dir, holding ckpt_*.pkl (required unless --combine)")
    ap.add_argument("--steps", type=int, nargs="+", help="checkpoint steps (default: all in --run-dir)")
    ap.add_argument("--eval-episodes", type=int, default=30, help="policy episodes per checkpoint")
    ap.add_argument("--windows-per-episode", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=dg.MECH_N_BOOT)
    ap.add_argument("--no-policy", action="store_true", help="held-out windows only (no environment)")
    ap.add_argument("--override", action="append", default=[], metavar="FIELD=VALUE",
                    help="the run's run_arm.py --override items (repeatable)")
    ap.add_argument("--csv", type=Path, help="write the rows here")
    ap.add_argument("--summary-json", type=Path, help="write the run's summary here (input to --combine)")
    ap.add_argument("--dry-run", action="store_true", help="check every input, measure nothing")
    ap.add_argument("--tiny", action="store_true", help="Config.tiny() and no episode-length check")
    ap.add_argument("--combine", type=Path, nargs="+", metavar="JSON", help="combine runs' summaries into the verdict")
    ap.add_argument("--fallback", action="store_true", help="with --combine and one JSON: R16's g2-only fallback")
    args = ap.parse_args(argv)
    if args.combine:
        return combine(args.combine, args.fallback)
    missing = [f"--{n.replace('_', '-')}" for n in ("data_root", "cache_root", "run_dir") if getattr(args, n) is None]
    if missing:
        print(f"error: {', '.join(missing)} required (unless --combine)", file=sys.stderr)
        return 2

    cfg = Config.tiny() if args.tiny else Config.default()
    if args.override:
        cfg = apply_overrides(cfg, parse_overrides(args.override))
    if not args.run_dir.is_dir():
        print(f"error: run directory {args.run_dir} does not exist", file=sys.stderr)
        return 2
    why = resolve_identity(args)
    if why is not None:
        print(f"error: {why}", file=sys.stderr)
        return 2
    stamps = run_dir_stamps(args.run_dir)
    if not stamps:
        print(f"warning: no config_stamp in {args.run_dir / METRICS_FILE}; cannot confirm the run's config",
              file=sys.stderr)
    elif len(stamps) > 1:
        print(f"error: {args.run_dir / METRICS_FILE} mixes config_stamps {sorted(stamps)}", file=sys.stderr)
        return 2
    elif next(iter(stamps)) != run_stamp(cfg):
        print(f"error: run {args.run_dir} has config_stamp {next(iter(stamps))}, this config is {run_stamp(cfg)}; "
              f"pass the run's --override items (or check out the commit that produced it)", file=sys.stderr)
        return 2
    keys = cache_keys(cfg, args.arm, args.task, args.dataset, args.seed)
    cache = ArtifactCache(args.cache_root)
    try:
        wm = _load(cache, "world_model", keys["world_model"])
        support = _load(cache, "support", keys["support"])
        ens = _load(cache, "ensemble", keys["ensemble"])
        ckpts = checkpoint_paths(args.run_dir, args.steps)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not ckpts:
        print(f"error: no ckpt_*.pkl in {args.run_dir}", file=sys.stderr)
        return 2
    try:
        logged = {p: logged_mean_len(args.run_dir, int(p.name[5:12])) for p in ckpts}
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.dry_run:
        why = dataset_problem(args.data_root, args.task, args.dataset)
        if why is not None:
            print(f"error: {why}", file=sys.stderr)
            return 2
        try:
            usable_ck, unusable_ck = checkpoint_usability(ckpts)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(f"dry run OK: {args.task}/{args.dataset} seed {args.seed} {args.arm}, {len(ckpts)} checkpoint(s) "
              f"{', '.join(p.name for p in ckpts)}; world model, support and ensemble cached; every mean_len present"
              f"; dataset {resolve_dir(args.data_root, args.task, args.dataset)}; usable checkpoints (head and "
              f"calibrator present): {len(usable_ck)} of {len(ckpts)}"
              + (f"; without: {', '.join(p.name for p in unusable_ck)}" if unusable_ck else ""))
        if len(usable_ck) < 2:
            print("warning: fewer than 2 usable checkpoints; R16 says this run does not pass", file=sys.stderr)
        return 0

    flip_labels, flip_source = (None, None) if args.no_policy else (flip_fns or check_coverage._default_flip_fns())
    if not args.no_policy and flip_labels is None:
        print("warning: bcwm.eval.flips not available; flipped / unflipped split skipped", file=sys.stderr)
    source = "heldout" if args.no_policy else "policy"
    eps = load_episodes(resolve_dir(args.data_root, args.task, args.dataset), cfg.action_repeat,
                        expected_len=None if args.tiny else _AUTO)
    _, held_eps = split_episodes(eps, cfg.heldout_frac, args.seed)
    sweep = sweep_targets(cfg)

    rows, excluded, capped_steps, usable = [], [], [], []
    print(f"{args.task}/{args.dataset} seed {args.seed}, {args.arm}: mechanism check, thresholds matched on "
          f"{source} windows, {args.windows_per_episode} windows/episode")
    for path in ckpts:
        with open(path, "rb") as f:
            ck = pickle.load(f)
        step = int(ck["step"])
        if ck["head"] is None or ck["calib"] is None:
            print(f"step {step}: no Bellman head / calibrator yet; excluded")
            excluded.append(step)
            continue
        signals = {OURS: StopSignal(kind="calibrated_bellman", head=ck["head"], calib=ck["calib"]),
                   ENS: StopSignal(kind="ensemble", ens=ens),
                   "raw_bellman": StopSignal(kind="raw_bellman", head=ck["head"])}
        key = jax.random.fold_in(jax.random.PRNGKey(args.seed), step)
        sets = {"heldout": build_windows(cfg, wm, ck["agent"], support, signals, held_eps, args.windows_per_episode,
                                         args.seed * 7919 + step, jax.random.fold_in(key, 0))[0]}
        if not args.no_policy:
            res = evaluate(cfg, args.task, wm, ck["agent"], args.seed * 1000 + step // cfg.ckpt_every,
                           args.eval_episodes, env_factory)
            win, kept = build_windows(cfg, wm, ck["agent"], support, signals, res.episodes,
                                      args.windows_per_episode, args.seed * 7919 + step + 1,
                                      jax.random.fold_in(key, 1))
            sets["policy"] = win
            if flip_labels is not None:
                flipped = np.asarray(flip_labels(res.episodes), bool)[kept]
                sources = sorted({flip_source(res.episodes[i]) for i in kept})
                print(f"step {step}: policy score {res.score:.1f}, {int(flipped.sum())} of {kept.size} flipped "
                      f"[{'/'.join(sources)}]")
                sets["policy_flipped"] = win.subset(flipped)
                sets["policy_unflipped"] = win.subset(~flipped)
        src = sets[source]

        L_support = dg.support_only_length(src.support)
        L, capped = dg.capped_target(logged[path], L_support)
        primary = {s: match(src, s, L) for s in SIGNALS}            # one match per signal per checkpoint
        swept = {Ls: {s: match(src, s, Ls) for s in SIGNALS} for Ls in sweep}   # report-only
        if capped:
            capped_steps.append(step)
        is_usable = not primary[OURS][1] and not primary[ENS][1]
        print(f"step {step}: logged mean_len {logged[path]:.3f}, support-only {L_support:.3f}, L {L:.3f}"
              f"{' (capped)' if capped else ''}" + ("" if is_usable else "; excluded (match fell back)"))
        if not is_usable:
            excluded.append(step)

        for sweep_flag, target, matched in [(0, L, primary)] + [(1, Ls, swept[Ls]) for Ls in sweep]:
            thresholds = {s: matched[s][0] for s in SIGNALS}
            for name, win in sets.items():
                if win.n_episodes == 0:
                    continue
                mk = masks(win, thresholds)
                for s in SIGNALS:
                    n_kept = int(mk[s].sum())
                    rows.append({"arm": args.arm, "task": args.task, "dataset": args.dataset, "seed": args.seed,
                                 "step": step, "set": name, "signal": s, "sweep": sweep_flag, "L": f"{target:.6g}",
                                 "capped": int(capped) if sweep_flag == 0 else "",
                                 "threshold": f"{thresholds[s]:.6g}", "threshold_source": source,
                                 "match_warning": matched[s][1],
                                 "kept_err": _fmt(float(win.err[mk[s]].mean()) if n_kept else float("nan")),
                                 "n_kept": n_kept, "jaccard_vs_ours": _fmt(dg.jaccard(mk[s], mk[OURS])),
                                 "spearman_score_err": _fmt(_spearman(win.scores[s], win.err))})
            if sweep_flag == 0 and is_usable:
                mk = masks(src, thresholds)
                usable.append({s: dg.episode_kept_sums(src.err, mk[s], src.episode_of_window, src.n_episodes)
                               for s in (OURS, ENS, HORIZON)} | {"mask_ours": mk[OURS], "mask_ens": mk[ENS]})

    if usable:
        d, lo, hi, insufficient = dg.paired_diff_ci([(*u[ENS], *u[OURS]) for u in usable], args.n_boot, args.seed)
        hd, hlo, hhi, _ = dg.paired_diff_ci([(*u[HORIZON], *u[OURS]) for u in usable], args.n_boot, args.seed + 1)
        overlap = dg.jaccard(np.concatenate([u["mask_ours"].ravel() for u in usable]),
                             np.concatenate([u["mask_ens"].ravel() for u in usable]))
    else:
        d = lo = hi = hd = hlo = hhi = overlap = float("nan")
        insufficient = True
    passes = dg.run_passes(lo, overlap, len(usable), insufficient)
    summary = {"run_dir": str(args.run_dir), "arm": args.arm, "threshold_source": source, "d": _json_num(d),
               "lo": _json_num(lo), "hi": _json_num(hi), "insufficient": bool(insufficient),
               "overlap": _json_num(overlap), "n_usable": len(usable), "excluded_steps": excluded,
               "capped_steps": capped_steps, "passes": bool(passes), "horizon_d": _json_num(hd),
               "horizon_lo": _json_num(hlo), "horizon_hi": _json_num(hhi)}
    print(f"SUMMARY ({source}): d = ensemble - ours {d:.4g} [{lo:.4g}, {hi:.4g}]"
          f"{' insufficient data' if insufficient else ''}, overlap {overlap:.3f}, usable {len(usable)}, "
          f"passes {passes}; horizon - ours {hd:.4g} [{hlo:.4g}, {hhi:.4g}] (report-only)")
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
