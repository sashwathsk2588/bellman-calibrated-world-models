# Commit map for the history rewrite

The history was rewritten with `git filter-branch`. Commit hashes cited in the tree are the pre-rewrite ones.
This file maps them to their equivalents on `origin/main`. No citation elsewhere has been edited.

- **Tree scanned and rewritten main:** `origin/main` @ `12af5e8`.
- **Pre-rewrite main:** `ecf7106` (`refs/original/refs/remotes/origin/main`). The local
  `refs/original/refs/heads/main` (`63f3b10`) is an older ancestor of it and is not used as the reference.
- **The rewrite as a whole:** all 129 pre-rewrite commits pair one to one with a commit on `12af5e8` by author
  date + subject, and every pair has an identical tree. 118 messages changed, 0 of them in anything
  other than `Co-Authored-By:` lines (blank-line trimming ignored).
- In this repository the pre-rewrite objects are held by local refs (`refs/original/*`) and reflogs. Those are not
  part of a normal clone, so expect the old hashes not to resolve elsewhere (not tested against the remote).

## Counts

| Category | Distinct |
|---|---|
| 1. On pre-rewrite main, mapped | 29 |
| 2. On pre-rewrite main, unmappable | 0 |
| 3. Never on pre-rewrite main (branch-only) | 9 |
| **Commits cited (1 + 2 + 3)** | **38** |
| 4. 7-hex tokens that are not commits | 11 |
| **7-hex tokens (all categories)** | **49** |

Commits are counted once each. 41 distinct tokens name those 38 commits: `4737e04` is also cited as
`4737e049` and in full, and `4a6db1c` in full.

## 1. On pre-rewrite main: mapped (29)

| Old | New | Subject | How matched |
|---|---|---|---|
| `021709d` | `5f17108` | Merge commit '42ce53f' into integration-2026-11-27 | date+subject; tree-equal |
| `0ab148b` | `b10ad82` | feat(diagnostic): scripts/check_coverage.py for coverage on saved checkpoints | date+subject; tree-equal |
| `1000640` | `4b93713` | docs(flips): the shared rule now covers bc_frozen_latents.py; narrow the old-rule caveat | date+subject; tree-equal |
| `24c50a7` | `2869947` | fix(flip_report): escape the pipe in the covariate label so the row matches its header | date+subject; tree-equal |
| `42ce53f` | `cf303c0` | docs(cloud): fold in the verified volume listing; fix G1's trace path to bc_g1/s0 | date+subject; tree-equal |
| `430c1b1` | `d5b79db` | docs(flips): bc_frozen_latents's traces were saved, not lost (fixes a false C2 claim) | date+subject; tree-equal |
| `4737e04` (also `4737e049`, `4737e049…`) | `8913f5e` | fix(scripts): G1 review advisories, R15 interval checked up front | date+subject; tree-equal |
| `49c90c2` | `82eeefb` | Merge branch 'coverage-finish' into integration-2026-11-27 | date+subject; tree-equal |
| `4a6db1c` (also `4a6db1cc…`) | `64a3395` | docs(bc_frozen_latents): --save-dir help names the zz traces; trace length is T, not T + 1 (review adv-a, adv-b) | date+subject; tree-equal |
| `4bdcfbc` | `cc0e551` | chore: ignore graphify-out/ | date+subject; tree-equal |
| `4c8160f` | `5420455` | feat(scripts): CPU-pod coverage launcher and the g2 flip rescore | date+subject; tree-equal |
| `63f3b10` | `df7f857` | fix: agent acts on deter + posterior class probabilities (R14) | date+subject; tree-equal |
| `642e38f` | `f96c8fa` | docs(findings): §6/§7 flip rates are the script's old rule, not today's (review I1) | date+subject; tree-equal |
| `7746052` | `e7f8356` | docs(scripts): scope the --pool-from caveat; g2's actor is frozen, so pooling is free | date+subject; tree-equal |
| `813aa7f` | `7537a20` | Merge branch 'plan2': Plan 2 (verdict-independent work) | date+subject; tree-equal |
| `823cb55` | `550df5f` | docs(cloud): list every per-view field flips.json carries | date+subject; tree-equal |
| `8a6bbd5` | `95b9cdc` | Merge commit 'ed6b022' into integration-2026-11-27 | date+subject; tree-equal |
| `8d4f76a` | `1995a17` | fix(scripts): refuse an unpoolable --with-policy run; sharpen the rescore's claims | date+subject; tree-equal |
| `95b49a2` | `1ae5311` | feat(diagnostic): empirical coverage of the calibrated Bellman bound | date+subject; tree-equal |
| `9773b5f` | `93493c6` | docs(flips): note episode-boundary caveat in sim_absorbing.py | date+subject; tree-equal |
| `a11a627` | `1dad340` | Revert "docs(diagnostic): flips is present on this branch; drop stale 'not yet merged' notes" | date+subject; tree-equal |
| `a94ff35` | `9dc45a5` | docs(rulings): R15 actor early stopping on held-out BC mse, plus its plan | date+subject; tree-equal |
| `ab793d3` | `9e02dea` | fix(diagnostic): review of 7a99d52 - same windows for unflipped errors, report writes never raise | date+subject; tree-equal |
| `bc9b161` | `954aeac` | feat(flips): write flip_rule into every bc_frozen_latents CSV row (review I2) | date+subject; tree-equal |
| `cff2753` | `2298300` | docs(findings): run A results, BC on frozen latents x feature noise (§6) | date+subject; tree-equal |
| `d8cb19d` | `cb856df` | docs(cloud): volume-inventory preflight and the g2 --pool-from constraint | date+subject; tree-equal |
| `eacd896` | `037e311` | test(flip_report): pin the cluster labels and the one-run undefined interval | date+subject; tree-equal |
| `ed6b022` | `b911283` | docs(test_flip_report): record why the label format is pinned, per review | date+subject; tree-equal |
| `f715f4b` | `fe33c10` | fix(agent): actor noise key fold_in(key, 2), disjoint from split(key) | date+subject; tree-equal |

## 2. On pre-rewrite main: unmappable (0)

None.

## 3. Branch-only: never on pre-rewrite main (9)

These are not ancestors of `ecf7106`. **On main** is the commit on `12af5e8` with the same author date and subject: it is
a counterpart that was replayed or cherry-picked, not the same commit. **Rewritten copy** is the tree-equal rewrite of
the cited commit itself. It is not on `origin/main` and is held only by local branches or tags.

| Old | On main | Rewritten copy (off main) | Subject | How matched |
|---|---|---|---|---|
| `040be85` | `07c7481` | `f1869c8` | refactor(flips): score bc_frozen_latents flips with the shared bcwm.eval.flips rule | date+subject; **patch differs**, tree differs |
| `23fee5f` | `5420455` | `c1d5de0` | feat(scripts): CPU-pod coverage launcher and the g2 flip rescore | date+subject; same patch-id, tree differs |
| `3513b44` | `1995a17` | `eb09898` | fix(scripts): refuse an unpoolable --with-policy run; sharpen the rescore's claims | date+subject; same patch-id, tree differs |
| `4b117ba` | `d5b79db` | `ea885f2` | docs(flips): bc_frozen_latents's traces were saved, not lost (fixes a false C2 claim) | date+subject; same patch-id, tree differs |
| `57fd096` | `4b93713` | `f54079b` | docs(flips): the shared rule now covers bc_frozen_latents.py; narrow the old-rule caveat | date+subject; same patch-id, tree differs |
| `614282d` | `e7f8356` | `4c12685` | docs(scripts): scope the --pool-from caveat; g2's actor is frozen, so pooling is free | date+subject; same patch-id, tree differs |
| `675b5f4` | `954aeac` | `f1dd4a0` | feat(flips): write flip_rule into every bc_frozen_latents CSV row (review I2) | date+subject; same patch-id, tree differs |
| `8010eb3` | `f96c8fa` | `a80e64b` | docs(findings): §6/§7 flip rates are the script's old rule, not today's (review I1) | date+subject; same patch-id, tree differs |
| `dcedc28` | unmappable | `a6f718a` | chore(flips): vendor bcwm/eval/flips.py from diag-flips | no commit on main has this date+subject |

`040be85` against `07c7481` is not a pure replay: `git range-diff 040be85^! 07c7481^!` shows changes to the commit.
A doc that cites `040be85` for its content should be checked by hand before it is re-pointed.
`dcedc28` has no counterpart by date + subject on `origin/main`.

## 4. 7-hex tokens that are not commits (11)

`git cat-file` reports each as `missing`.

| Token(s) | What it is |
|---|---|
| `a544cd8`, `f28aa2b` | md5 fragments of `bcwm/pipeline/flip_report.py` (powered-diagnostic-run plan, "Team Rules") |
| `1048576`, `1826575`, `1959975`, `4921875`, `5078125`, `6328125`, `8685625`, `8765625`, `9127025` | decimal numbers: digits of values in `runs/**/metrics.jsonl`, and `1048576` in `scripts/fetch_vd4rl.sh` |

Pod ids (for example `nprfn4o41e2447`) contain non-hex letters, so they are not hex tokens and do not appear here.

### Longer tokens (8-40 hex), for completeness

567 distinct tokens of 8-40 characters are not commits either: 545 are all digits (numbers), and
22 contain a letter:

- cache-key and config-stamp hashes, agent hashes, a run id: `0688a586ef`, `068c0e291b`, `1a98d727c3`, `1d3390989d`,
  `2048a49e5e`, `28acc9e2d3`, `5c647b8297`, `7213a3d0eb`, `b2b0161b8b`, `b676a7c472`, `cc7e6b1353`, `d3350a35bd`,
  `d9eb3fc7b1`
- report fingerprints: `4478eaeab3c41bb0`, `4809b7bc894fc75e`
- mantissas of floats in exponent notation: `220446049250313e`, `4214056666112606e`, `7530065530704126e`,
  `881784197001252e`, `959937900718716e`
- a bundle SHA-256 prefix: `bf97e20d`
- the suffix of a dataset episode name: `a5be129b`

## Reproducing the enumeration

Run from a checkout that still has the old objects. A token is a whole word of 7-40 lowercase hex characters
(`git grep -w`, text files only; `AGENTS.md` is a symlink to `CLAUDE.md`). The scan is pinned to `12af5e8`, so this file
does not count itself.

```bash
git grep -I -h -o -w -E '[0-9a-f]{7,40}' 12af5e8 -- . | sort -u > tokens.txt
wc -l < tokens.txt                                    # 619
grep -c -E '^.{7}$' tokens.txt                        # 49 seven-character tokens
git cat-file --batch-check='%(objectname) %(objecttype)' < tokens.txt | paste -d' ' tokens.txt - > typed.txt
grep -c ' commit$' typed.txt                          # 41 tokens that name a commit
grep ' commit$' typed.txt | awk '{print $2}' | sort -u | wc -l          # 38 distinct commits
awk 'length($1)==7 && $NF=="missing"' typed.txt | wc -l                 # 11 seven-hex non-commits

# category of each cited commit: on pre-rewrite main, or branch-only
grep ' commit$' typed.txt | awk '{print $2}' | sort -u | while read h; do
  git merge-base --is-ancestor $h ecf7106 && echo main || echo branch
done | sort | uniq -c                                 # 9 branch, 29 main

# match one old commit: same author date + subject on new main, then compare trees
git log -1 --format='%aI %s' <old>
git log --format='%h %aI %s' 12af5e8 | grep -F "<that date> <that subject>"
git rev-parse <old>^{tree} <new>^{tree}
```
