# QRLWorld / bcwm

Bellman-calibrated world models for offline RL from pixels. One Python package, `bcwm`,
plus `scripts/` launchers and a `tests/` suite. Python >= 3.11, JAX / Flax / Optax.

## Running things

- Always use `.venv/bin/python`, never bare `python`/`python3`.
- Tests: `.venv/bin/python -m pytest tests/ -q`. Markers: `sim` (needs MuJoCo rendering),
  `slow` (> ~20 s). `testpaths = ["tests"]`, so a bare `pytest` works too.
- Installing: `pip install --no-cache-dir`. The disk runs near full; a cached wheel tree
  has filled it before.
- The full suite is slow (JAX compile). `tests/test_config.py tests/test_stopping.py
  tests/test_pipeline.py` takes ~3 min and covers the config/cache surface.

## Hard invariants

**Training code must never import the simulator.** The packages `data`, `teacher`,
`world_model`, `support`, `calib`, `stopping`, `agent` may not import `bcwm.envs`,
`bcwm.eval`, `dm_control`, or `mujoco` — directly or relatively. Enforced by
`tests/test_import_boundaries.py` (AST-based, catches `from .. import envs` too).

**Every `Config` field belongs to exactly one hash group.** The guard at the bottom of
`bcwm/config.py` raises `RuntimeError("GROUPS out of sync with Config fields")` at import
time otherwise. So a field cannot be added to a second group to express a dependency —
use `DEPENDS_ON`, which folds dependency hashes in recursively.

**`Config.tiny()` shrinks sizes and step counts only, never algorithmic choices.** It is
the CPU test config; if it changes behaviour, the tests stop testing the real thing.

## Config and the artifact cache

`Config` is one flat frozen dataclass — no per-dataset overrides, works with
`dataclasses.replace`. `cfg.hash(group)` covers `common` + that group's fields, plus
folded `DEPENDS_ON` hashes, so arms differing only in a later phase reuse earlier
artifacts.

The on-disk key is *not* `cfg.hash(group)` alone. `cache_keys()` in
`bcwm/pipeline/run.py` composes it from the task/dataset/seed, a `wm_id`, the group hash,
and an `ARTIFACT_VERSION` salt. Read that function before reasoning about cache
correctness — `wm_id` is already embedded in the `support` and `ensemble` keys, so a
group hash that looks under-specified in isolation may be fine in the composed key.

**Over-keying is the accepted trade.** A key carrying more than it strictly needs costs
extra rebuilds; a key carrying less causes silent stale hits. Prefer the former. Bump a
group's `ARTIFACT_VERSION` when its code changes meaning.

**Any change to hashing or key composition invalidates cached artifacts.** Say so
explicitly when you make one. Never delete a cache without asking.

## Conventions

- Functional model API: `wm` is a `WMParams` pytree, and model functions take params
  first. Same for `KnnSupport`, `EnsParams` (Flax structs with static fields).
- Dreamer pairing convention: `action[t+1]` is the action taken at `image[t]`.
- Lines run long (~120 cols, occasionally more). No ruff config is committed; match the
  surrounding file rather than reformatting.
- Module docstrings carry the real design rationale and are kept current. Read the
  docstring before changing a module, and update it with the change.

## Decision history

`docs/superpowers/plans/*-rulings.md` is the authoritative ledger of decisions already
made during execution, each with its cost-if-wrong. Check it before re-litigating a
design choice — many apparent oddities (the PCA residual in `KnnSupport.distance`, the
summed-pixel image loss, per-arm thresholds) are deliberate and recorded there.
`docs/superpowers/specs/` holds the design doc, `docs/cloud.md` the GPU runbook and
known limitations.

The win bar is in `bcwm/published.py`: beat the per-setting `best` published score in
>= 4 of 6 (task, dataset) settings.

## Scope

GPU runs cost real money and are launched by the author, not by an agent. Write and
unit-test locally; hand rented-GPU execution over rather than starting it.
