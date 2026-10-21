# Bellman-Calibrated World Models — Plan 1: Codebase Through the Pilot

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the JAX codebase for Phases 0–3, evaluation, and the diagnostic, then run
the week-5 pilot that decides CONTINUE / MIXED / PIVOT.

**Architecture:** A Python package `bcwm` with one module per spec component. Phases run
in order (teacher → world model → estimators → Q-learning). Each phase writes a cached
artifact keyed by (task, dataset, seed, phase-config hash), so arms that differ only in
Phases 2–3 reuse Phases 0–1. Everything is unit-tested on CPU with tiny synthetic
data. Real runs happen in a CUDA Docker image on rented GPUs.

**Tech Stack:** Python 3.11, JAX, Flax (linen), Optax, NumPy/SciPy, dm_control + MuJoCo,
pytest, gdown (cloud-only data fetch), Docker with CUDA 12.

**Spec:** `docs/superpowers/specs/2026-10-20-bellman-calibrated-world-models-design.md`

**Scope (my call):** This is **Plan 1 of 2**. It ends at the kill point (spec §5.5),
because everything after that depends on the pilot's verdict.

Plan 2 gets written after the pilot. It covers:
- the full 18 + 18 main runs
- ablations 2–4
- the full diagnostic population
- the Fujimoto analysis
- figures

Plan 1 builds every code path those need, so Plan 2 is mostly launching runs and analysis.

## Global Constraints

- **One global hyperparameter set** lives in `bcwm/config.py`. **No per-dataset
  overrides.** Tests use `Config.tiny()`, which shrinks sizes and step counts only, never
  the algorithmic choices.
- **Simulator isolation.** The simulator is used **only** in `bcwm/envs/` and
  `bcwm/eval/`. No training-path module may import from either. A test enforces this
  (Task 1).
- **Data format.** V-D4RL 64px data uses the Offline-DV2 npz layout:
  - Files are named `{timestamp}-{uuid}-{length}.npz`.
  - Arrays are keyed `image`, `action`, `reward`, `discount`, `is_first`, `is_last`,
    `is_terminal`.
  - `is_terminal` may be missing; derive it as `discount == 0`.
  - Episode length is `len(action) - 1`.
- **Time-index convention (Dreamer).** `image[t]` results from `action[t]`, `action[0]`
  is zeros, and `reward[t]` is received on arriving at `image[t]`. A real transition is
  therefore `(image[t], action[t+1], reward[t+1], discount[t+1], image[t+1])`.
- **Dataset names** follow the spec: `mixed`, `medium`, `medium_expert`. On disk, `mixed`
  may be named `medium_replay`; the loader resolves both.
- **Environment.** Tasks `walker_walk` and `cheetah_run`, action repeat 2, images
  64×64×3 uint8.
- **Score** = normalized return = raw DMC episode return / 10, on a 0–100 scale (the
  V-D4RL protocol).
- **γ = 0.99** per agent step (one agent step = 2 env steps).
- **Budget.** $500 all-in, with $150 held back until the pilot verdict. The ~8 GPU-hour
  cap covers Phases 0–3 combined for one (setting, seed).
- **Laptop limits.** Never download V-D4RL onto the laptop (8 GB RAM, tight disk); real
  data lives only on cloud machines. Local development uses JAX on CPU and must not
  depend on jax-metal.
- **Commits** end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

**Published V-D4RL targets** (normalized, mean of 6 seeds; the win bar is beating the
best in ≥4 of 6 settings). These go in `bcwm/published.py`:

| setting | BC | DrQ+BC | CQL | LOMPO | Offline DV2 | best |
|---|---|---|---|---|---|---|
| walker_walk / mixed | 16.5 | 28.7 | 11.4 | 34.7 | 56.5 | 56.5 |
| walker_walk / medium | 40.9 | 46.8 | 14.8 | 43.4 | 34.1 | 46.8 |
| walker_walk / medium_expert | 47.7 | 86.4 | 56.4 | 39.2 | 43.9 | 86.4 |
| cheetah_run / mixed | 25.0 | 44.8 | 10.7 | 36.3 | 61.6 | 61.6 |
| cheetah_run / medium | 51.6 | 53.0 | 40.9 | 16.4 | 17.2 | 53.0 |
| cheetah_run / medium_expert | 57.5 | 50.6 | 20.9 | 11.9 | 10.4 | 57.5 |

**Pilot setting (my call): `cheetah_run / medium`.** The model-based baseline
(Offline DV2) collapses there (17.2) while model-free reaches 53.0. That leaves the most
room for gating to matter, and it's a setting where the base clearly fails.

## Review Focus

1. **Data layout drift.** The `mixed` folder may be named `medium_replay`, a key may be
   missing, or the action repeat may not match the eval env. Expected behavior: the
   loader resolves the alias, raises an error that names the missing key, and checks
   that episode length equals 1000 / action_repeat. Owned by Task 2.
2. **Sequences crossing episode boundaries.** Calibration segments and training
   sequences must never cross `is_last`. Every sampled window must lie within one
   episode. Owned by Task 2.
3. **Train/held-out leakage.** The split must be by episode, not by transition.
   Otherwise kNN thresholds and conformal quantiles come out too tight. No episode file
   may appear in both splits. Owned by Task 2.
4. **Every rollout truncated at step 1.** Expected behavior: the imagined batch has
   weight 0, the loss stays finite, and the agent falls back to real data only. Owned by
   Tasks 10 and 11.
5. **Threshold matching on a degenerate signal** (a constant score, or the `fixed` arm).
   Expected behavior: it returns within tolerance or raises `ValueError` after
   `max_iter`, and never loops forever. Owned by Task 9.

---

## File Structure

```
pyproject.toml                  deps, pytest config (markers: sim, slow)
bcwm/
  config.py                     Config dataclass: the one global hyperparameter set + tiny()
  published.py                  V-D4RL published table above
  types.py                      SeqBatch, TransBatch, RSSMState NamedTuples
  data/vd4rl.py                 load, alias, split, sample_sequences, sample_transitions
  envs/dmc.py                   PixelDMC eval env (sim only)
  nets.py                       ConvEncoder, ConvDecoder, MLP, random_shift
  teacher/iql.py                Phase 0: IQL teacher on pixels
  world_model/rssm.py           RSSM + heads; observe / img_step
  world_model/train.py          Phase 1 losses and loop
  world_model/ranking.py        candidate sampling + pairwise rank loss
  support/knn.py                PCA + kNN support index
  calib/errors.py               k-step targets, open-loop errors (bellman | pixel)
  calib/estimator.py            error head + split-conformal calibrator
  stopping/ensemble.py          dynamics-head ensemble on frozen latents
  stopping/signals.py           stop signals + threshold matching
  agent/rollout.py              truncated imagination → L-step targets
  agent/td3bc.py                Phase 3 actor-critic on latents, arms, recalibration
  eval/evaluate.py              returns + overestimation gap (sim only)
  eval/diagnostic.py            per-checkpoint metrics, Spearman + bootstrap
  pipeline/artifacts.py         cache keyed by config hash
  pipeline/run.py               run_arm(): Phases 0–3 for one arm/setting/seed
  pipeline/costlog.py           GPU-hour + $ ledger, budget guard
  pipeline/pilot.py             decide_pilot() + report
scripts/
  run_arm.py                    CLI wrapper for run_arm
  pilot.py                      launch/report the 3-arm × 3-seed pilot
  fetch_vd4rl.sh                cloud-only data download
  bench_timing.py               measure GPU-hours per phase on real data
docker/Dockerfile               CUDA 12 + jax[cuda12] + MuJoCo EGL
docs/cloud.md                   GPU type, $/hr, measured timings, any global config changes
tests/                          one test file per module + conftest.py fixtures
```

---

### Task 1: Repository bootstrap and global config

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `bcwm/__init__.py`, `bcwm/config.py`, `bcwm/published.py`, `bcwm/types.py`
- Test: `tests/test_config.py`, `tests/test_import_boundaries.py`

**Interfaces:**
- Produces:
  - `Config` (frozen dataclass, flat fields) with `Config.default()`, `Config.tiny()`, and `cfg.hash(group: str) -> str`.
  - `PUBLISHED: dict[tuple[str, str], dict[str, float]]`.
  - `NamedTuple`s of arrays: `SeqBatch(image, action, reward, discount, is_first, is_last)`, `TransBatch(image, action, reward, discount, next_image)`, `RSSMState(deter, logits, stoch)`.

Config defaults are **my calls**: the single global set. Plan 2 may retune them **once,
globally** after the pilot. The flat field names below are grouped for hashing:

| hash group | fields = defaults |
|---|---|
| common | `image=64, action_repeat=2, gamma=0.99, heldout_frac=0.1` |
| teacher | `expectile=0.7, iql_temperature=3.0, teacher_steps=100_000, teacher_batch=256, teacher_lr=3e-4, shift_pad=4, teacher_tau=0.005` |
| world_model | `deter=512, stoch=32, classes=32, hidden=512, wm_batch=16, seq_len=50, wm_steps=100_000, wm_lr=3e-4, kl_balance=0.8, kl_free=1.0, w_image=0.5, w_reward=1.0, w_rank=1.0, n_candidates=8, perturb_sigma=0.3, rank_margin=0.0, rank_temp=1.0` |
| support | `pca_dim=64, knn_k=10, quantile=0.95` |
| calibration | `H_max=5, alpha=0.1, err_threshold_rel=0.1, refit_every=50_000, warmup_steps=10_000, head_hidden=256, head_steps=5_000` |
| ensemble | `n_heads=5, ens_steps=20_000` |
| agent | `agent_steps=250_000, batch_real=256, batch_img=256, agent_lr=3e-4, agent_tau=0.005, bc_alpha=2.5, policy_noise=0.2, noise_clip=0.5, policy_delay=2` |
| eval | `eval_episodes=10, ckpt_every=25_000` |
| budget | `budget_usd=500.0, reserve_usd=150.0, gpu_usd_per_hour=0.55, max_gpu_hours_per_run=8.0` |

- [ ] **Step 1: Run `git init` in `QRLWorld`, then add `.gitignore`** with `.venv/`, `artifacts/`, `data/`, `results/raw/`, `__pycache__/`, and `*.npz`.

- [ ] **Step 2: Write `pyproject.toml`.**
  - `requires-python = ">=3.11"`.
  - Dependencies: `jax>=0.4.30`, `flax>=0.8.5`, `optax>=0.2.3`, `numpy`, `scipy`, `dm_control>=1.0.20`, `mujoco>=3.1`.
  - Optional `dev` extra: `pytest`.
  - Pytest markers: `sim` (needs MuJoCo rendering) and `slow`.

  Then create the venv and install: `python3.11 -m venv .venv && .venv/bin/pip install -e '.[dev]'`.

- [ ] **Step 3: Write the failing tests**

```python
# tests/test_config.py
from dataclasses import replace
from bcwm.config import Config
from bcwm.published import PUBLISHED

def test_tiny_changes_sizes_not_algorithm():
    d, t = Config.default(), Config.tiny()
    assert t.wm_steps < d.wm_steps and t.deter < d.deter
    for f in ["gamma", "alpha", "quantile", "H_max", "expectile", "bc_alpha", "action_repeat"]:
        assert getattr(t, f) == getattr(d, f)

def test_group_hash_isolated():
    d = Config.default()
    assert d.hash("world_model") == replace(d, bc_alpha=9.9).hash("world_model")
    assert d.hash("world_model") != replace(d, w_rank=0.0).hash("world_model")
    assert d.hash("world_model") != replace(d, expectile=0.9).hash("world_model")  # depends on teacher

def test_published_best():
    assert PUBLISHED[("cheetah_run", "medium")]["best"] == 53.0
    assert len(PUBLISHED) == 6

# tests/test_import_boundaries.py
import pathlib
TRAIN_PKGS = ["data", "teacher", "world_model", "support", "calib", "stopping", "agent"]
def test_training_never_imports_simulator():
    for pkg in TRAIN_PKGS:
        for f in pathlib.Path("bcwm", pkg).rglob("*.py"):
            src = f.read_text()
            for bad in ("bcwm.envs", "bcwm.eval", "dm_control", "mujoco"):
                assert bad not in src, f"{f} imports {bad}"
```

- [ ] **Step 4: Run `.venv/bin/pytest tests/test_config.py tests/test_import_boundaries.py -v`.** Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 5: Implement `Config`, `PUBLISHED`, and the types.**
  - `hash(group)` is the SHA-1 of the sorted field dict of `common` plus that group, truncated to 10 hex characters.
  - `world_model` also folds in `hash("teacher")`, because ranking needs the teacher.
  - `agent` folds in the `world_model`, `support`, `calibration`, and `ensemble` hashes.

- [ ] **Step 6: Run the tests.** Expected: PASS.

- [ ] **Step 7: Commit** with the message `chore: bootstrap bcwm package and global config`.

---

### Task 2: V-D4RL loader, episode split, samplers

**Files:**
- Create: `bcwm/data/__init__.py`, `bcwm/data/vd4rl.py`, `tests/conftest.py`
- Test: `tests/test_vd4rl.py`

**Interfaces:**
- Consumes: `SeqBatch`, `TransBatch` (Task 1).
- Produces:
  - `resolve_dir(root: Path, task: str, dataset: str) -> Path`
  - `load_episodes(path: Path, action_repeat: int, expected_len: int | None = 1000 // action_repeat) -> list[dict[str, np.ndarray]]`. Each episode also carries `_file: str`.
  - `split_episodes(eps, heldout_frac: float, seed: int) -> tuple[list, list]`
  - `sample_sequences(eps, batch: int, length: int, rng: np.random.Generator) -> SeqBatch`
  - `sample_transitions(eps, batch: int, rng) -> TransBatch`
  - `all_transitions(eps) -> TransBatch` (deterministic order, for kNN and calibration)
  - Fixtures in `conftest.py`:
    - `synthetic_dataset(tmp_path) -> Path` writes 6 episodes of length 20 in the exact npz format. Images are random uint8, actions lie in [-1, 1]², and `reward[t] = -‖action[t] − 0.5‖²`.
    - `synthetic_dataset_missing_reward` is the same data without the `reward` key.

`resolve_dir` looks in `root/main/{task}/{dataset}/64px`; for `mixed` it falls back to
`medium_replay`. If neither exists, it raises `FileNotFoundError` naming every path it
tried.

When `expected_len` is set, `load_episodes` requires every episode's length to be in
`{expected_len, expected_len + 1}`. Otherwise it raises `ValueError` with a message that
mentions `action_repeat`.

- [ ] **Step 1: Write the failing tests**

```python
def test_alias_mixed_to_medium_replay(tmp_path):
    p = tmp_path / "main/cheetah_run/medium_replay/64px"; p.mkdir(parents=True)
    assert resolve_dir(tmp_path, "cheetah_run", "mixed") == p

def test_missing_key_raises(synthetic_dataset_missing_reward):
    with pytest.raises(KeyError, match="reward"):
        load_episodes(synthetic_dataset_missing_reward, 2, expected_len=None)

def test_is_terminal_derived(synthetic_dataset):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    assert all((e["is_terminal"] == (e["discount"] == 0)).all() for e in eps)

def test_episode_length_check(synthetic_dataset):
    with pytest.raises(ValueError, match="action_repeat"):
        load_episodes(synthetic_dataset, 2, expected_len=500)

def test_split_is_by_episode(synthetic_dataset):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    tr, ho = split_episodes(eps, 0.34, seed=0)
    assert {e["_file"] for e in tr}.isdisjoint({e["_file"] for e in ho}) and len(ho) == 2

def test_sequences_never_cross_episodes(synthetic_dataset):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    b = sample_sequences(eps, batch=64, length=8, rng=np.random.default_rng(0))
    assert b.image.shape == (64, 8, 64, 64, 3)
    assert not b.is_last[:, :-1].any()
    assert not b.is_first[:, 1:].any()

def test_transition_alignment(synthetic_dataset):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    t, e = all_transitions(eps), eps[0]
    np.testing.assert_array_equal(t.action[0], e["action"][1])
    np.testing.assert_allclose(t.reward[0], e["reward"][1])
    np.testing.assert_array_equal(t.next_image[0], e["image"][1])
```

- [ ] **Step 2: Run `.venv/bin/pytest tests/test_vd4rl.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement `bcwm/data/vd4rl.py`.** Draw each sequence's start index uniformly from `[0, len(ep) + 1 − length]` within one episode.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat(data): V-D4RL loader, episode split, samplers`.

---

### Task 3: Pixel DMC evaluation env

**Files:**
- Create: `bcwm/envs/__init__.py`, `bcwm/envs/dmc.py`
- Test: `tests/test_dmc.py` (all marked `@pytest.mark.sim`)

**Interfaces:**
- Produces:
  - `make_env(task: str, seed: int, action_repeat: int = 2) -> PixelDMC`
  - `PixelDMC.reset() -> np.uint8[64, 64, 3]`
  - `PixelDMC.step(a) -> tuple[np.uint8[64, 64, 3], float, bool]`, with the reward summed over repeats
  - `PixelDMC.action_dim: int`
  - `normalized_score(raw_return: float) -> float`, which divides by 10

The env wraps `dm_control.suite.load(domain, task, task_kwargs={"random": seed})` and
renders `camera_id=0` at 64×64. The camera choice is **my call**. Task 14 Step 3 checks
it against the dataset frames.

- [ ] **Step 1: Write the failing tests.** They check that:
  - `reset` returns a (64, 64, 3) uint8 array.
  - An episode of zero actions ends after exactly 500 `step` calls, with `done=True` on the last one.
  - The same seed and the same actions give an identical return.
  - `normalized_score(734.0) == 73.4`.
- [ ] **Step 2: Run `MUJOCO_GL=glfw .venv/bin/pytest tests/test_dmc.py -v -m sim`** (on Linux, use `MUJOCO_GL=egl`). Expected: FAIL.
- [ ] **Step 3: Implement `PixelDMC`.**
- [ ] **Step 4: Run the tests.** Expected: PASS. If the Mac can't render, write that in `docs/cloud.md` and run the tests in Task 14 Step 1 instead. Never skip them silently.
- [ ] **Step 5: Commit** with the message `feat(envs): pixel DMC eval env with action repeat`.

---

### Task 4: Networks and Phase 0 IQL teacher

**Files:**
- Create: `bcwm/nets.py`, `bcwm/teacher/__init__.py`, `bcwm/teacher/iql.py`
- Test: `tests/test_nets.py`, `tests/test_teacher.py`

**Interfaces:**
- Consumes: `TransBatch`, `sample_transitions`, `Config`.
- Produces:
  - `ConvEncoder(depth: int)`: uint8 [..., 64, 64, 3] → f32 [..., E]. It normalizes with `x / 255 − 0.5`, then applies four stride-2 convs.
  - `ConvDecoder(depth: int)`: f32 [..., D] → f32 [..., 64, 64, 3].
  - `MLP(hidden: int, layers: int, out: int)`.
  - `random_shift(key, images, pad: int) -> images`.
  - `TeacherParams` (pytree).
  - `train_teacher(cfg, train_eps, key) -> TeacherParams`.
  - `teacher_q(p, image, action) -> f32[B]`, the min over the twin Q heads.
  - `teacher_feat(p, image) -> f32[B, F]`, the encoder output.

**IQL is my call for the teacher**: unlike CQL, it never queries out-of-data actions during
training. Use an expectile value loss and twin Q networks. Skip policy extraction, since
nothing downstream uses a teacher policy.

- [ ] **Step 1: Write the failing tests**

```python
def test_encoder_decoder_shapes():
    # encoder on uint8 (2,3,64,64,3) -> (2,3,E); decoder maps back to (2,3,64,64,3)

def test_random_shift_preserves_shape_and_changes_pixels(): ...

@pytest.mark.slow
def test_teacher_ranks_by_synthetic_reward(synthetic_dataset):
    eps = load_episodes(synthetic_dataset, 2, expected_len=None)
    p = train_teacher(Config.tiny(), eps, jax.random.PRNGKey(0))
    img = all_transitions(eps).image[:64]
    q_near = teacher_q(p, img, jnp.full((64, 2), 0.5))
    q_far = teacher_q(p, img, jnp.full((64, 2), -0.9))
    assert (q_near > q_far).mean() > 0.8
```

- [ ] **Step 2: Run `.venv/bin/pytest tests/test_nets.py tests/test_teacher.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement the networks and the teacher** with a jitted update `teacher_update(state, batch, key) -> (state, metrics)`. Apply `random_shift` to both `image` and `next_image`. Use Polyak averaging with `teacher_tau` for the target Q.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat(teacher): IQL pixel teacher critic for Phase 0`.

---

### Task 5: RSSM world model and base Phase 1 training

**Files:**
- Create: `bcwm/world_model/__init__.py`, `bcwm/world_model/rssm.py`, `bcwm/world_model/train.py`
- Test: `tests/test_rssm.py`

**Interfaces:**
- Consumes: `ConvEncoder`, `ConvDecoder`, `MLP`, `SeqBatch`, `sample_sequences`, `Config`.
- Produces:
  - `WMParams` (pytree) and `wm_init(cfg, key, action_dim) -> WMParams`.
  - `observe(p, batch: SeqBatch, key) -> tuple[RSSMState, RSSMState]`: the posterior and prior, each [B, T]. The state resets to zeros wherever `is_first`.
  - `img_step(p, state: RSSMState, action, key) -> RSSMState`: one prior step.
  - `feat(state) -> f32[..., deter + stoch*classes]`.
  - Heads: `reward_head(p, f) -> f32`, `decode(p, f) -> f32 image`, and `q_head(p, f, a) -> f32` (this is `Q_wm`, auxiliary only).
  - `wm_loss(p, batch, key, rank_fn=None) -> (loss, metrics)`.
  - `train_world_model(cfg, train_eps, key, rank_fn=None) -> WMParams`.

Use DreamerV2 discrete latents with straight-through sampling. The loss is

`w_image·MSE + w_reward·MSE + kl_balance·KL(sg(post)‖prior) + (1−kl_balance)·KL(post‖sg(prior))`

with each KL term clipped below at `kl_free`.

- [ ] **Step 1: Write the failing tests.** They check that:
  - `observe` returns [B, T] states, and `feat` has dimension `deter + stoch·classes` under `tiny()`.
  - With `is_first[:, 3] = True`, the posteriors at t ≥ 3 equal those from observing the sequence starting at t = 3.
  - `img_step` is deterministic for a fixed key.
  - Under `tiny()`, 200 steps on `synthetic_dataset` reduce the reward MSE by at least 50%.
- [ ] **Step 2: Run `.venv/bin/pytest tests/test_rssm.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement `rssm.py` and `train.py`.** Scan over time with `jax.lax.scan`.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat(world_model): RSSM and base Phase 1 training`.

---

### Task 6: kNN support index

**Files:**
- Create: `bcwm/support/__init__.py`, `bcwm/support/knn.py`
- Test: `tests/test_knn.py`

**Interfaces:**
- Produces:
  - `KnnSupport.fit(train_keys: f32[N, D], heldout_keys: f32[M, D], pca_dim: int, k: int, quantile: float) -> KnnSupport`.
  - `.distance(x: f32[B, D]) -> f32[B]`: the mean distance to the k nearest train keys, measured after standardizing and applying PCA.
  - `.in_support(x) -> bool[B]`: `distance ≤ threshold`, where the threshold is the `quantile` of the held-out distances.
  - `support_key(f, action) -> f32[B, D+A]`: the only place keys get built. It's used with teacher features in Phase 1 and with world-model features in Phase 2.

Search by brute force in chunks of 4,096 queries using `jnp`. PCA comes from
`jnp.linalg.svd` on the standardized train keys.

- [ ] **Step 1: Write the failing tests.** They check that:
  - With `quantile=0.95`, a fresh sample from the held-out distribution (Gaussian data) passes `in_support` at a rate of 95% ± 3%.
  - Points shifted by 10σ never pass.
  - With `k=1`, a train point's distance to itself is 0.
  - Chunked and unchunked distances agree.
- [ ] **Step 2: Run `.venv/bin/pytest tests/test_knn.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat(support): latent kNN support index`.

---

### Task 7: Pairwise ranking loss with support-restricted candidates

**Files:**
- Create: `bcwm/world_model/ranking.py`
- Modify: `bcwm/world_model/train.py`, so that `wm_loss` adds `cfg.w_rank * rank_fn(...)` when `rank_fn` is given
- Test: `tests/test_ranking.py`

**Interfaces:**
- Consumes: `teacher_q`, `teacher_feat`, `KnnSupport`, `support_key`, `q_head`.
- Produces:
  - `sample_candidates(action: f32[B, A], n: int, sigma: float, key) -> f32[B, n+1, A]`. Index 0 is the logged action. The others are Gaussian perturbations of it, clipped to [-1, 1].
  - `pairwise_rank_loss(q_wm: f32[B, N], q_t: f32[B, N], mask: bool[B, N], margin, temp) -> f32`.
  - `fit_teacher_support(teacher, train_eps, heldout_eps, cfg) -> KnnSupport`, built on `support_key(teacher_feat(image), action)` over train vs. held-out transitions.
  - `make_rank_fn(teacher, teacher_support, cfg) -> rank_fn`, where `rank_fn(p, post_feat, batch, key) -> f32`.

How the loss works:
- **Pairs:** every `(i, j)` with `q_t[i] > q_t[j] + margin` and `mask[i] & mask[j]` is a valid pair.
- **Per-pair loss:** `softplus(−(q_wm[i] − q_wm[j]) / temp)`. The loss is the mean over valid pairs, and 0 when there are none.
- **Mask:** `teacher_support.in_support(support_key(teacher_feat(image_t), candidate))`, where the candidates are for `action[t+1]`. The logged action is always `True`.
- **`q_wm`:** `q_head` applied to the posterior `feat` at t.

- [ ] **Step 1: Write the failing tests**

```python
def test_rank_loss_low_when_orders_agree():
    q_t = jnp.array([[3., 2., 1.]]); m = jnp.ones((1, 3), bool)
    assert pairwise_rank_loss(q_t * 10, q_t, m, 0., 1.) < 1e-3

def test_rank_loss_masks_unsupported():
    q_t = jnp.array([[3., 2., 1.]]); q_w = jnp.array([[1., 2., 3.]])
    m = jnp.array([[True, False, False]])
    assert pairwise_rank_loss(q_w, q_t, m, 0., 1.) == 0.

def test_candidates_index0_is_logged(): ...

def test_gradient_moves_toward_teacher_order():
    # one SGD step on a linear q_w reduces the count of discordant pairs
```

- [ ] **Step 2: Run `.venv/bin/pytest tests/test_ranking.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement `ranking.py` and wire it into `wm_loss`.**
- [ ] **Step 4: Run `.venv/bin/pytest tests/test_ranking.py tests/test_rssm.py -v`.** Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat(world_model): support-restricted pairwise ranking loss`.

---

### Task 8: k-step error targets and calibrated error estimator

**Files:**
- Create: `bcwm/calib/__init__.py`, `bcwm/calib/errors.py`, `bcwm/calib/estimator.py`
- Test: `tests/test_calib.py`

**Interfaces:**
- Consumes: `observe`, `img_step`, `feat`, `reward_head`, `decode`, `sample_sequences`.
- Produces:
  - `kstep_targets(rewards: f32[B, K], v: f32[B, K], gamma) -> f32[B, K]`, where `out[:, k−1] = Σ_{i<k} γ^i r_i + γ^k v_{k−1}`.
  - `open_loop_errors(wm, value_fn, segs: SeqBatch, K, kind: Literal["bellman", "pixel"], key) -> tuple[ErrInputs, f32[B, K]]`.
  - `ErrInputs(feat_prev: f32[B, K, D], action: f32[B, K, A])`: the latent and action entering step k.
  - `ErrorHead`, and `fit_error_head(inputs, err, cfg, key) -> HeadParams`.
  - `predict_error(head, f, a, k) -> f32[B]`.
  - `ConformalCalibrator.fit(pred: f32[M, K], err: f32[M, K], alpha) -> ConformalCalibrator`, which exposes `.q: f32[K]` and `.upper(pred: f32[B], k: int) -> f32[B]` (= `pred · q[k−1]`).
  - `value_fn(f) -> f32[B]` is supplied by Phase 3: the min over the target twins of `Q(f, π(f))`.

How `open_loop_errors` works:
- Each segment starts from the posterior at index 0, and the model rolls forward open-loop on the logged actions `action[1..K]`.
- For `bellman`, the error is |imagined k-step target − real k-step target|. The real targets use the posterior latents and real rewards.
- For `pixel`, the error is the MSE between `decode(ẑ_k)` and the real `image[k]`.

How the head and calibration work:
- The head regresses `log(err + 1e-6)` from `[feat_prev, action, onehot(k)]` with an L1 loss, so it learns the median. `predict_error` returns the exponentiated output.
- Calibration is split-conformal. The score is `s = err / pred`, and `q_k` is the ⌈(M+1)(1−α)⌉-th smallest score for each k.
- The head is fit on train segments and calibrated on held-out segments.

- [ ] **Step 1: Write the failing tests**

```python
def test_kstep_targets_by_hand():
    r = jnp.array([[1., 2., 3.]]); v = jnp.array([[10., 20., 30.]])
    out = kstep_targets(r, v, 0.5)
    np.testing.assert_allclose(out[0], [1 + 0.5*10, 1 + 0.5*2 + 0.25*20, 1 + 1 + 0.75 + 0.125*30])

def test_conformal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    pred = rng.uniform(0.5, 2, (4000, 3)); err = pred * rng.exponential(1, (4000, 3))
    cal = ConformalCalibrator.fit(pred[:2000], err[:2000], alpha=0.1)
    assert ((err[2000:] <= pred[2000:] * cal.q).mean(0) >= 0.88).all()

def test_bellman_error_zero_for_perfect_model():
    # stub wm whose prior equals its posterior and whose reward head is exact → all errors < 1e-5

def test_error_shapes_and_segments_within_episodes(synthetic_dataset): ...
```

- [ ] **Step 2: Run `.venv/bin/pytest tests/test_calib.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement `errors.py` and `estimator.py`.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat(calib): per-horizon open-loop errors and split-conformal estimator`.

---

### Task 9: Ensemble disagreement, stop signals, threshold matching

**Files:**
- Create: `bcwm/stopping/__init__.py`, `bcwm/stopping/ensemble.py`, `bcwm/stopping/signals.py`
- Test: `tests/test_stopping.py`

**Interfaces:**
- Consumes: `observe`, `feat`, `predict_error`, `ConformalCalibrator`.
- Produces:
  - `train_dyn_ensemble(cfg, wm, train_eps, key) -> EnsParams`: `n_heads` MLPs that each predict the next posterior `feat` from `(feat, action)`, trained on frozen latents.
  - `ens_disagreement(ens, f, a) -> f32[B]`: the standard deviation across heads, averaged over dimensions.
  - `StopSignal` (a frozen dataclass):
    - Fields: `kind: Literal["calibrated_bellman", "calibrated_pixel", "raw_bellman", "ensemble", "fixed"]`, `head`, `calib`, `ens`.
    - Method: `score(f, a, k) -> f32[B]`. Higher means less trustworthy, and `fixed` always returns 0.
    - The calibrated kinds return `calib.upper(predict_error(head, f, a, k), k)`.
    - `raw_bellman` returns `predict_error(head, f, a, k)` without calibration; this is ablation 4.
  - `match_threshold(rollout_len_fn, target_mean_len: float, lo: float, hi: float, tol=0.05, max_iter=40) -> float`. It bisects on the threshold, where `rollout_len_fn(threshold) -> f32[B]` gives the rollout lengths. It raises `ValueError` if it doesn't converge.

Thresholds per arm:
- **`ours`:** `calibrated_bellman` at `err_threshold`. This arm defines the target mean length.
- **`ensemble` and `pixel`:** thresholds come from `match_threshold`.
- **`fixed`:** stops only at `H_max`. Its mean length is reported but not matched.

- [ ] **Step 1: Write the failing tests.** They check that:
  - When lengths are a monotone step function of the threshold over uniform scores, `match_threshold` hits the target mean within `tol`.
  - A constant `rollout_len_fn` raises `ValueError` in under 1 second.
  - `fixed` scores are all zero.
  - Ensemble disagreement on inputs 10σ out of distribution is greater than on in-distribution inputs.
- [ ] **Step 2: Run `.venv/bin/pytest tests/test_stopping.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat(stopping): stop signals, ensemble heads, matched thresholds`.

---

### Task 10: Truncated imagined rollouts with L-step targets

**Files:**
- Create: `bcwm/agent/__init__.py`, `bcwm/agent/rollout.py`
- Test: `tests/test_rollout.py`

**Interfaces:**
- Consumes: `img_step`, `feat`, `reward_head`, `StopSignal`, `KnnSupport`, `support_key`.
- Produces:
  - `ImaginedBatch(feat0: f32[B, D], action0: f32[B, A], target: f32[B], length: i32[B], weight: f32[B])`.
  - `imagine_truncated(wm, policy_fn, q_target_fn, signal, threshold, support: KnnSupport | None, start: RSSMState, H_max, gamma, key) -> ImaginedBatch`.

How a rollout runs:
1. Start from dataset posteriors. At each step, the action is `a_k = policy_fn(f_k)`.
2. Step k (counting from 1) **passes** when `(f_{k−1}, a_{k−1})` is in support (or `support is None`) **and** `signal.score(f_{k−1}, a_{k−1}, k) ≤ threshold`.
3. `L` is the number of consecutive passing steps from k = 1, capped at `H_max`.
4. The target is `Σ_{i<L} γ^i r̂_i + γ^L q_target_fn(f_L)`, and `weight = (L > 0)`.

Always compute all `H_max` steps and apply a running alive mask under `jax.lax.scan`, so
the code has no data-dependent control flow.

- [ ] **Step 1: Write the failing tests**

```python
def test_all_truncated_gives_zero_weight_and_finite_target():   # threshold = -inf
    assert (b.weight == 0).all() and jnp.isfinite(b.target).all()

def test_fixed_signal_full_horizon():
    assert (b.length == H_max).all()

def test_target_matches_manual_sum_for_L2():
    # stub wm with reward 1, q_target 10, and a signal that fails at step 3 → L = 2
    assert jnp.allclose(b.target, 1 + 0.99 + 0.99**2 * 10)

def test_support_none_equals_always_in_support(): ...
```

- [ ] **Step 2: Run `.venv/bin/pytest tests/test_rollout.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat(agent): truncated imagined rollouts with adaptive horizon`.

---

### Task 11: Phase 3 TD3+BC agent with arms and periodic recalibration

**Files:**
- Create: `bcwm/agent/td3bc.py`
- Test: `tests/test_td3bc.py`

**Interfaces:**
- Consumes: `observe`, `feat`, `imagine_truncated`, `open_loop_errors`, `fit_error_head`, `ConformalCalibrator`, `StopSignal`, `match_threshold`, `sample_sequences`, `sample_transitions`.
- Produces:
  - `AgentParams` (pytree: actor, twin critics, targets).
  - `act(p, f) -> f32[B, A]` and `q_min(p, f, a) -> f32[B]`.
  - `ArmSpec(name: str, use_support: bool, signal_kind: str)`, with presets:
    `ARMS = {"base": ArmSpec("base", False, "fixed"), "ours": ArmSpec("ours", True, "calibrated_bellman"), "ensemble": ArmSpec("ensemble", True, "ensemble"), "pixel": ArmSpec("pixel", True, "calibrated_pixel"), "fixed": ArmSpec("fixed", True, "fixed"), "no_support": ArmSpec("no_support", False, "calibrated_bellman"), "no_calib": ArmSpec("no_calib", True, "raw_bellman")}`.
    - Ablation 2 (no ranking loss) is not an arm: it's `ours` run with `replace(cfg, w_rank=0.0)`, which reuses the base world model.
    - The `raw_bellman` threshold is matched to the `ours` mean length, the same as for `ensemble` and `pixel`.
  - `AgentContext(head, calib, threshold, mean_len)`: the current estimator state, passed to checkpoints.
  - `train_agent(cfg, arm: ArmSpec, wm, train_eps, heldout_eps, support: KnnSupport | None, ens: EnsParams | None, key, on_checkpoint: Callable[[int, AgentParams, AgentContext], None]) -> AgentParams`.

**Each training step:**
- **Batches:** a real batch of 1-step TD transitions on posterior latents, plus an imagined batch from `imagine_truncated`.
- **Critic loss:** `mean(real TD²) + Σ(weight · img TD²) / max(Σ weight, 1)`.
- **Actor objective** (TD3+BC, real batch only): `λ·Q(f, π(f)) − ‖π(f) − a_data‖²`, with `λ = bc_alpha / mean|Q|`.

**Recalibration (my call).** The first `warmup_steps` are real-only. After that, and then
every `refit_every` steps, the agent:
1. recomputes `open_loop_errors` with the current `value_fn`, using kind `bellman` (or `pixel` for the `pixel` arm);
2. refits the head on train segments;
3. recalibrates on held-out segments;
4. sets `err_threshold = err_threshold_rel · std(real 1-step targets on held-out)`;
5. for the `ensemble` and `pixel` arms, re-matches thresholds to the mean length that the `ours` rule would produce on the same start batch.

**Checkpoints.** `on_checkpoint` fires every `ckpt_every` steps and at the end. The
context it receives covers the mean imagined length and the fraction of zero-length
rollouts.

- [ ] **Step 1: Write the failing tests.** They check that:
  - Under `Config.tiny()` on `synthetic_dataset`, every arm in `ARMS` trains for 300 steps with finite losses.
  - `on_checkpoint` fires at the expected steps.
  - With every rollout truncated, the critic loss equals the real-only TD loss.
  - After a refit, the held-out coverage at k = 1 is at least 1 − α − 0.03.
- [ ] **Step 2: Run `.venv/bin/pytest tests/test_td3bc.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat(agent): TD3+BC on latents with calibrated gated imagination`.

---

### Task 12: Evaluation, overestimation gap, diagnostic metrics

**Files:**
- Create: `bcwm/eval/__init__.py`, `bcwm/eval/evaluate.py`, `bcwm/eval/diagnostic.py`
- Test: `tests/test_eval.py` (statistics tests run anywhere; env-driven tests are marked `sim`)

**Interfaces:**
- Consumes: `make_env`, `normalized_score`, `observe`, `img_step`, `decode`, `act`, `q_min`, `predict_error`, `AgentContext`, `ens_disagreement`, `imagine_truncated`.
- Produces:
  - `EvalResult(score: float, gap: float, episodes: list[dict])`.
  - `evaluate(cfg, task, wm, agent, seed, n_episodes, env_factory=make_env) -> EvalResult`.
  - `checkpoint_metrics(cfg, wm, agent, ctx: AgentContext, ens, eval_result, heldout_eps, key) -> dict[str, float]`.
  - `spearman_ci(x, y, n_boot=2000, seed=0) -> tuple[float, float, float]`: (rho, lo, hi) with a 90% percentile bootstrap.
  - `rho_diff_ci(x1, x2, y, n_boot=2000, seed=0) -> tuple[float, float, float]`: ρ(x1, y) − ρ(x2, y) with a paired bootstrap.

What `evaluate` returns:
- `score` is the mean normalized return.
- `gap` is the mean over episodes of `q_min(f₀, act(f₀)) − Σ_t γ^t r_t`, summed over agent steps for the full episode. Here `f₀` is the posterior of the reset frame.
- `episodes` keeps the real transitions for the oracle metrics.

`checkpoint_metrics` returns exactly these keys:

| key | measured on |
|---|---|
| `oracle_pixel_err`, `oracle_latent_err`, `oracle_bellman_err`, `oracle_pred_err` | policy episodes, 1-step |
| `deploy_pixel_err`, `deploy_latent_err`, `deploy_bellman_err` | held-out dataset transitions |
| `deploy_pred_err` | mean calibrated upper bound over imagined policy rollouts from held-out starts |
| `ens_disagreement` | held-out starts with policy actions |

`latent_err` is the L2 distance between the prior `feat` and the posterior `feat`.

- [ ] **Step 1: Write the failing tests.** They check that:
  - `spearman_ci` gives rho = 1 on a monotone transform.
  - On 2,000 independent points, |rho| < 0.15.
  - `rho_diff_ci` gives lo > 0 when x1 is monotone in y and x2 is noise.
  - A stub agent whose `q_min` equals the exact discounted return gives a gap with |gap| < 1e-3. Use a fake `env_factory`, so this needs no sim.
  - `checkpoint_metrics` returns exactly the key set above.
- [ ] **Step 2: Run `.venv/bin/pytest tests/test_eval.py -v -m "not sim"`.** Expected: FAIL.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat(eval): returns, overestimation gap, diagnostic metrics`.

---

### Task 13: Pipeline — artifact cache, run_arm, cost ledger

**Files:**
- Create: `bcwm/pipeline/__init__.py`, `bcwm/pipeline/artifacts.py`, `bcwm/pipeline/run.py`, `bcwm/pipeline/costlog.py`, `scripts/run_arm.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - **`ArtifactCache(root: Path)`** with `.get_or_build(group: str, key: str, build: Callable[[], T]) -> T`. It pickles numpy-converted pytrees to `root/{group}/{key}.pkl`, writing a temp file and then using `os.replace`, so a crash never leaves a partial file.
  - **`run_arm(cfg, arm: str, task, dataset, seed, data_root, cache_root, out_dir, env_factory=make_env) -> RunSummary`.**
    - **Phase 0:** cached `teacher`.
    - **Phase 1:** cached `world_model` with ranking. For `base`, it uses `replace(cfg, w_rank=0.0)`, which gives a different hash and therefore a separate model.
    - **Phase 2:** cached `support`, a `KnnSupport` over `support_key(feat(posterior), action)` from all train transitions against held-out ones. The `ensemble` arm also gets a cached `ensemble` (`EnsParams`).
    - **Phase 3:** `train_agent`. Its `on_checkpoint` runs `evaluate` and `checkpoint_metrics` and appends one JSON line to `out_dir/metrics.jsonl` with `step`, `score`, `gap`, `mean_len`, `zero_len_frac`, and every metric key.
    - The cache key is `f"{task}-{dataset}-s{seed}-{cfg.hash(group)}"`.
  - **`CostLedger(path: Path)`** with:
    - `.record(run_id, phase, gpu_hours, usd_per_hour)`
    - `.total_usd() -> float`
    - `.check_can_launch(est_hours, cfg, allow_reserve=False) -> None`, which raises `BudgetExceeded` if `total + est · rate > budget − reserve` while `allow_reserve` is false.
  - **`scripts/run_arm.py`** with flags `--arm --task --dataset --seed --data-root --cache-root --out [--tiny]`.

`run_arm` times each phase's wall clock and records it to the ledger as GPU-hours.

- [ ] **Step 1: Write the failing tests.** They check that:
  - `run_arm(Config.tiny(), "ours", ...)` on `synthetic_dataset` with a fake `env_factory` finishes in under 3 minutes on CPU (mark this `slow`), and writes at least 2 lines to `metrics.jsonl`.
  - A following `ensemble` run with the same seed rebuilds neither teacher nor world model; assert this with a build counter.
  - `base` builds its own world model.
  - `CostLedger` blocks a launch that would dip into the reserve.
  - When `os.replace` is monkeypatched to raise, no file exists at the final artifact path.
- [ ] **Step 2: Run `.venv/bin/pytest tests/test_pipeline.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run `.venv/bin/pytest -v -m "not sim"`.** Expected: the whole suite passes.
- [ ] **Step 5: Commit** with the message `feat(pipeline): cached phases, run_arm CLI, cost ledger`.

---

### Task 14: Cloud image, data fetch, timing benchmark

**Files:**
- Create: `docker/Dockerfile`, `scripts/fetch_vd4rl.sh`, `scripts/bench_timing.py`, `docs/cloud.md`
- Verification: manual, on a rented GPU (steps below)

**`docker/Dockerfile`:** an NVIDIA CUDA 12 runtime base. It installs `jax[cuda12]` and the
package and sets `MUJOCO_GL=egl`.

**`scripts/fetch_vd4rl.sh TASK DATASET`:** uses `gdown` to fetch **only** `main/TASK/DATASET/64px` from the V-D4RL
Google Drive folder `15HpW6nlJexJP5A4ygGk-1plqt9XdcWGI` into `/data/vd4rl`. If the files
come as split zips, it recombines them, then prints the npz file count.

**`scripts/bench_timing.py`:** runs 1% of each phase's steps under `Config.default()` and
extrapolates the total time.

- [ ] **Step 1: On the GPU box, build the image and run `pytest -v` inside it.** Expected: everything passes, including the `sim` tests.
- [ ] **Step 2: Run `scripts/fetch_vd4rl.sh cheetah_run medium`, then `load_episodes` with the default `expected_len`.** Expected: no error, and about 100K transitions in total (V-D4RL Table 5).
- [ ] **Step 3: Check that the eval camera matches the data.** Compare the per-channel mean of `make_env("cheetah_run", 0).reset()` frames against the dataset's `is_first` frames. Expected: they agree within 10/255. If they don't, fix the camera in Task 3 before going further.
- [ ] **Step 4: Run `scripts/bench_timing.py --task cheetah_run --dataset medium`.** Expected: the projected Phases 0–3 total is ≤ `max_gpu_hours_per_run` (8.0). If it's over, shrink `deter`, `hidden`, or the step counts **globally** in `Config.default()`, record the change in `docs/cloud.md`, and rerun.
- [ ] **Step 5: Record the GPU type, $/hr, and projected hours in `docs/cloud.md`, and add the benchmark spend to the ledger.**
- [ ] **Step 6: Commit** with the message `chore(cloud): docker image, data fetch, timing benchmark`.

---

### Task 15: Pilot launcher and decision rule

**Files:**
- Create: `bcwm/pipeline/pilot.py`, `scripts/pilot.py`
- Test: `tests/test_pilot.py`

**Interfaces:**
- Consumes: `run_arm`, `CostLedger`, `spearman_ci`, `rho_diff_ci`, `PUBLISHED`.
- Produces:
  - **`decide_pilot(ours: list[float], ens: list[float], diag_diff: tuple[float, float, float]) -> Literal["CONTINUE", "MIXED", "PIVOT"]`.**
    - `returns_win = mean(ours) − mean(ens) > pooled_std(ours, ens)`.
    - `diag_win = diag_diff[0] > 0.2 and diag_diff[1] > 0`, where `diag_diff = rho_diff_ci(oracle_bellman_err, oracle_latent_err, gap)` pooled over all pilot checkpoints.
    - Both wins → CONTINUE, exactly one → MIXED, neither → PIVOT.
  - **`scripts/pilot.py launch`** runs arms `ours`, `ensemble`, and `base` on `cheetah_run / medium` for seeds 0–2, in that order so that `ensemble` reuses the cached artifacts from `ours`. It calls `check_can_launch` before each run.
  - **`scripts/pilot.py report`** writes `results/pilot.md` with:
    - each arm's final score (mean ± std) next to `PUBLISHED[("cheetah_run", "medium")]`
    - the mean imagined length per arm
    - ρ with its CI for each metric against `gap`
    - the verdict
    - the total spend so far.

- [ ] **Step 1: Write the failing tests**

```python
def test_continue():          assert decide_pilot([60, 62, 61], [40, 42, 41], (0.4, 0.2, 0.6)) == "CONTINUE"
def test_mixed_returns_only(): assert decide_pilot([60, 62, 61], [40, 42, 41], (0.05, -0.1, 0.2)) == "MIXED"
def test_mixed_diag_only():    assert decide_pilot([41, 42, 40], [40, 42, 41], (0.4, 0.2, 0.6)) == "MIXED"
def test_pivot():              assert decide_pilot([41, 42, 40], [40, 42, 41], (0.1, -0.1, 0.3)) == "PIVOT"
def test_report_renders_from_fake_metrics(tmp_path): ...  # 9 fake metrics.jsonl → results/pilot.md has verdict line
```

- [ ] **Step 2: Run `.venv/bin/pytest tests/test_pilot.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat(pilot): launcher, report, decision rule`.
- [ ] **Step 6: On the GPU box, run `scripts/pilot.py launch`.** That's 9 runs but only 6 world-model trainings. Expected: 9 `metrics.jsonl` files, with the ledger still below `budget − reserve`.
- [ ] **Step 7: Run `scripts/pilot.py report` and commit `results/pilot.md`.**
  - **CONTINUE or MIXED:** write Plan 2 (the full runs). For MIXED, the losing criterion goes first on Plan 2's risk list.
  - **PIVOT:** write the negative-result plan instead (spec §5.5). It adds one more setting with the same three arms and 3 seeds, paid for from the $150 reserve.
