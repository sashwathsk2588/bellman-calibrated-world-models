# Bellman-Calibrated World Models

Offline reinforcement learning from pixels, where a learned world model decides how far to trust its own imagination.

Model-based offline RL trains a policy partly on rollouts imagined by a learned world model. Where the policy
drifts away from the dataset, those rollouts produce bad Bellman targets, and Q-learning exploits them. This is the
objective-mismatch problem of Lambert et al. This project asks whether we can **estimate, per imagined transition,
how wrong its Bellman target is**, and stop the rollout before it goes wrong.

## The method

1. **A value-aware world model.** A latent RSSM is trained to keep rewards and the *ranking of actions by value*,
   not just to reconstruct pixels. An IQL teacher supplies the rankings.
2. **A calibrated Bellman-error estimator.** A small head predicts each imagined step's Bellman-target error, and
   split-conformal calibration on held-out data turns that prediction into an upper bound.
3. **A dataset-support check.** A kNN distance in latent space flags states far from the data.
4. **Truncation.** Each imagined rollout stops at the first step that fails either check, so the TD3+BC agent
   trains only on imagined targets that pass both.

The supporting research question: *does Bellman-target error predict policy failure under distribution shift
better than ordinary next-state or pixel error?*

The full design, with baselines, ablations, the pre-registered diagnostic and a kill point, is in
[`docs/superpowers/specs/`](docs/superpowers/specs/2026-10-20-bellman-calibrated-world-models-design.md).

## Status (November 2026)

This is work in progress, and nothing here is a published result yet.

- **Implementation:** the full pipeline runs end to end on V-D4RL. That covers the teacher, the world model,
  support, the calibrated estimator, truncated rollouts, TD3+BC with every ablation arm, evaluation and reporting.
  The test suite has ~540 tests and runs on CPU through `Config.tiny()`.
- **Pilot** (cheetah_run / medium, 3 seeds): the method did **not** beat the ensemble-disagreement truncation
  baseline on returns, and the diagnostic preview failed. Latent error tracked the value gap better than Bellman
  error did ([`docs/cloud.md`](docs/cloud.md), "Flip-separated diagnostic").
- **Failure analysis:** a late score drop in *both* arms turned out to be the cheetah flipping onto its back, an
  absorbing state the dataset never shows recovering from. The investigation, follow-up GPU runs and pre-registered
  readings are in [`docs/superpowers/findings/`](docs/superpowers/findings/). Raw rows from those runs are in
  [`runs/`](runs/).
- **Next:** a better-powered diagnostic run (both arms × 3 seeds), specified before launch in
  [`docs/superpowers/plans/2026-11-27-powered-run-spec.md`](docs/superpowers/plans/2026-11-27-powered-run-spec.md).

The win bar, fixed in advance in [`bcwm/published.py`](bcwm/published.py), is to beat the best published V-D4RL
baseline in at least 4 of 6 (task, dataset) settings. The design also accepts a clean negative answer to the
diagnostic question as a result.

## Repository layout

| Path | What it is |
|---|---|
| `bcwm/teacher/` | IQL teacher used for action rankings |
| `bcwm/world_model/` | RSSM, ranking loss, world-model training |
| `bcwm/calib/` | Bellman-error head and split-conformal calibrator |
| `bcwm/support/` | kNN dataset-support index |
| `bcwm/stopping/` | stop signals: calibrated Bellman, ensemble, pixel, fixed horizon |
| `bcwm/agent/` | latents, truncated imagined rollouts, TD3+BC with periodic recalibration |
| `bcwm/eval/`, `bcwm/envs/` | evaluation in dm_control, flip detection, coverage diagnostic |
| `bcwm/pipeline/` | artifact cache, per-arm runs, pilot verdict, reports, cost ledger |
| `bcwm/config.py` | one frozen config; hash groups key the artifact cache |
| `scripts/` | launchers (`run_arm.py`, `pilot.py`, `sweep.py`) and diagnostics |
| `tests/` | CPU test suite (`sim` marks tests that need MuJoCo rendering) |
| `docs/cloud.md` | GPU runbook, known limitations and recorded runs |
| `docs/superpowers/` | spec, implementation plans, decision ledgers (`*-rulings.md`), findings, memos |
| `runs/` | small result files (CSV, JSONL, logs) copied down from GPU runs |

Training code never imports the simulator: `data`, `teacher`, `world_model`, `support`, `calib`, `stopping` and
`agent` cannot see `bcwm.envs` or `bcwm.eval`, and `tests/test_import_boundaries.py` enforces this.

## Running it

Python 3.11 or later, with JAX, Flax and Optax. Exact versions are pinned in `constraints.txt`.

```bash
pip install -c constraints.txt -e '.[dev]'
python -m pytest tests/ -q                 # full suite (slow: JAX compilation)
python -m pytest tests/ -q -m "not sim"    # skip tests that need MuJoCo rendering
```

Real runs need a GPU and the V-D4RL data (`scripts/fetch_vd4rl.sh`). [`docs/cloud.md`](docs/cloud.md) is the
step-by-step runbook (Docker image, data fetch, camera check, timing, pilot). A single arm looks like:

```bash
python scripts/run_arm.py --arm ours --task cheetah_run --dataset medium --seed 0 \
    --data-root /data/vd4rl --cache-root /cache --out runs/ours-s0
```

## How this was built

I'm the author and I made the research decisions. Most of the code was written with AI coding agents
(Claude Code), using a spec → plan → test-driven implementation → review loop, as a 3x2 cmux workflow with a lead-agent, two implementer agents, one tester, reviewer, and an auditor respectively. The plans and the decision ledgers in
`docs/superpowers/plans/` record each choice made along the way, with the reason and its cost if wrong. In the spec,
choices proposed by the agent are marked **(my call)**.

## Looking for

I'd like to develop this with a mentor in RL, ideally a postdoc or PhD student. The open questions where outside
judgement would help most:

- Is the calibrated Bellman-error bound meaningful for rollouts under the learned policy, not just the data
  distribution? A coverage diagnostic is implemented (`bcwm/eval/diagnostic.py`) but not yet run at scale.
- How to separate "the estimator is wrong" from "the task has absorbing failure states" when reading the
  diagnostic.
- Whether a simulation-lemma-style bound can justify the truncation rule.
