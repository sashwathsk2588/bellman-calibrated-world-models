## Diagnostic with flips separated: cheetah_run / medium, ensemble s0

4 checkpoint rows from 1 runs; 4 carry flip columns. All CIs are 90% percentile bootstrap; clusters are runs (arm, seed).

### PRE-REGISTERED (spec 5.4/5.5, unchanged)

- ρ(oracle_bellman_err, gap) − ρ(oracle_latent_err, gap): -0.600, row-bootstrap CI [-2.000, 0.000], run-clustered CI n/a (need at least 2 groups to resample runs, got 1) (4 rows from 1 runs used, 0 dropped)
- diag_win (row-bootstrap CI; needs diff > 0.2 and lower end > 0): False

### POST-HOC (not pre-registered; exploratory)

Flipped episodes: 4 of 120; flip signal: torso; rule: torso_zz median<0.3 over last 100 (proxy: mean reward<0.1).

| arm | rows | mean flip_rate |
|---|---|---|
| ensemble | 4 | 0.033 |

ρ(Bellman error, ·) − ρ(latent error, ·), flips separated several ways:

| view | diff | row-bootstrap CI (as decide_pilot) | run-clustered CI | rows / runs |
|---|---|---|---|---|
| all rows (pre-registered statistic) | -0.600 | [-2.000, 0.000] | n/a (need at least 2 groups to resample runs, got 1) | 4 / 1 |
| unflipped episodes only (x and y) | -0.400 | [-2.000, 2.000] | n/a (need at least 2 groups to resample runs, got 1) | 4 / 1 |
| flip_rate as covariate (partial ρ | flip_rate) | -1.111 | [-1.111, 0.000] | n/a (need at least 2 groups to resample runs, got 1) | 4 / 1 |
| stratum: rows with flip_rate = 0 | insufficient data (too few rows) | | | 1 / 1 |
| stratum: rows with flip_rate > 0 (still flip-confounded) | -1.500 | [-2.000, 0.000] | n/a (need at least 2 groups to resample runs, got 1) | 3 / 1 |
| all-episode x vs gap_unflipped (y only) | -0.600 | [-2.000, 0.000] | n/a (need at least 2 groups to resample runs, got 1) | 4 / 1 |

Reading the table:
- Row-bootstrap CI: resamples checkpoints; it is what `decide_pilot` consumes. Run-clustered CI: resamples whole runs, the honest one given autocorrelated checkpoints within a run (undefined with a single run).
- The strata views are the less model-dependent read; the partial-ρ view assumes a rank-linear flip effect on a discrete flip_rate with many ties at 0.
- The unflipped view drops whole flipped episodes, including their upright prefix, which holds the entry-into-flip states where a Bellman error would most plausibly predict failure: a selection on the outcome that may understate the Bellman side.

| metric | ρ vs flip_rate [90% run-clustered CI] | rows | ρ vs gap_unflipped [90% run-clustered CI] | rows |
|---|---|---|---|---|
| oracle_pixel_err | insufficient data (need at least 2 groups to resample runs, got 1) | 4 | insufficient data (need at least 2 groups to resample runs, got 1) | 4 |
| oracle_latent_err | insufficient data (need at least 2 groups to resample runs, got 1) | 4 | insufficient data (need at least 2 groups to resample runs, got 1) | 4 |
| oracle_bellman_err | insufficient data (need at least 2 groups to resample runs, got 1) | 4 | insufficient data (need at least 2 groups to resample runs, got 1) | 4 |
| oracle_pred_err | insufficient data (need at least 2 groups to resample runs, got 1) | 4 | insufficient data (need at least 2 groups to resample runs, got 1) | 4 |
| deploy_pixel_err | insufficient data (need at least 2 groups to resample runs, got 1) | 4 | insufficient data (need at least 2 groups to resample runs, got 1) | 4 |
| deploy_latent_err | insufficient data (need at least 2 groups to resample runs, got 1) | 4 | insufficient data (need at least 2 groups to resample runs, got 1) | 4 |
| deploy_bellman_err | insufficient data (need at least 2 groups to resample runs, got 1) | 4 | insufficient data (need at least 2 groups to resample runs, got 1) | 4 |
| deploy_pred_err | insufficient data (need at least 2 groups to resample runs, got 1) | 4 | insufficient data (need at least 2 groups to resample runs, got 1) | 4 |
| ens_disagreement | insufficient data (need at least 2 groups to resample runs, got 1) | 4 | insufficient data (need at least 2 groups to resample runs, got 1) | 4 |
| oracle_td_residual | insufficient data (need at least 2 groups to resample runs, got 1) | 4 | insufficient data (need at least 2 groups to resample runs, got 1) | 4 |
| deploy_td_residual | insufficient data (need at least 2 groups to resample runs, got 1) | 4 | insufficient data (need at least 2 groups to resample runs, got 1) | 4 |
| oracle_bellman_err_unflipped | insufficient data (need at least 2 groups to resample runs, got 1) | 4 | insufficient data (need at least 2 groups to resample runs, got 1) | 4 |
| oracle_latent_err_unflipped | insufficient data (need at least 2 groups to resample runs, got 1) | 4 | insufficient data (need at least 2 groups to resample runs, got 1) | 4 |
| gap | insufficient data (need at least 2 groups to resample runs, got 1) | 4 | insufficient data (need at least 2 groups to resample runs, got 1) | 4 |

Post-hoc statistics were chosen after the pre-registered one failed: read them as hypotheses for the next run, not as a verdict.
