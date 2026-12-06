# Phase 2 replay summary

Completion means replay steps completed, not semantic task success.
Fixed output lengths and token-digest agreement do not establish live semantic correctness. Output match is a diagnostic against matched isolated runs; a missing reference is reported as nan.
Trials are averaged within seed, then seeds receive equal weight. Latency percentiles describe completed jobs only.
Paired ratios require equal planned and completed work, matching resources/inputs, and matching trial sets.
Bootstrap resamples seed clusters (2000 draws; RNG seed 291); intervals need at least two seeds.
Throughput ratio > 1 favors the policy; JCT ratio < 1 favors the policy.
Slowdown uses only matched isolated prompt/decode timings plus each job's actual tool gaps.
Mock-transport runs are marked synthetic_performance and excluded from paired performance claims.
Aborted/incomplete runs retain their planned denominator and any completed records; they cannot establish a paired gain.
`paired.csv` retains strict equality of all observed trial sets as a diagnostic. `policy_summary.csv` retains all-trial descriptive aggregates and is not the mixed-trial ablation table.
Short-task cutoff (expected output tokens, frozen on dev): 782.5.

## T0 ablations

| Policy | Seeds / runs | Trial IDs | Completed / submitted | Tasks/min | Mean JCT (s) | P95 (s) | Short / long slowdown | Output match to isolated |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cache (6ffbee52) | 2 / 2 | [0] | 40 / 40 | 1.993 | 186.8 | 374.6 | 1.2 / 1.21 | 0.2 |
| fifo (42eadd78) | 2 / 2 | [0] | 40 / 40 | 2.013 | 184.7 | 371.3 | 1.21 / 1.2 | 0.15 |
| fixed-ttl (8d175b50) | 2 / 2 | [0] | 40 / 40 | 1.877 | 216.2 | 414.5 | 1.48 / 1.4 | 0.175 |
| cache (6ffbee52) | 2 / 2 | [0] | 40 / 40 | 3.191 | 71.28 | 152.4 | 4.77 / 3.21 | 0.225 |
| fifo (42eadd78) | 2 / 2 | [0] | 40 / 40 | 2.975 | 80.58 | 175.6 | 4.98 / 3.55 | 0.175 |
| fixed-ttl (8d175b50) | 2 / 2 | [0] | 40 / 40 | 3.078 | 77.59 | 164.5 | 5.07 / 3.52 | 0.2 |

Exact seed IDs and per-seed trial IDs are in this scope's policy CSV. Rows with different seed sets are descriptive; use the paired table for comparisons.

Only trial 0 is used for every strategy and baseline in this scope. Additional baseline repeats do not remove T0-only ablations.

Paired results: `paired_t0.csv`. Each row uses its explicitly listed seed/trial pairs; excluded samples are not replaced by an intersection.

| Policy | Baseline | Eligible / excluded seeds | Trial pairs | Throughput ratio | JCT ratio | Excluded reasons |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| cache | fifo | 2 / 0 | 2 | 0.9906 | 1.012 |  |
| fixed-ttl | fifo | 2 / 0 | 2 | 0.9334 | 1.171 |  |
| cache | fifo | 2 / 0 | 2 | 1.075 | 0.8256 |  |
| fixed-ttl | fifo | 2 / 0 | 2 | 1.035 | 0.94 |  |
| cache | affinity | 0 / 2 | 0 | nan | nan | missing_baseline:2 |
| fifo | affinity | 0 / 2 | 0 | nan | nan | missing_baseline:2 |
| fixed-ttl | affinity | 0 / 2 | 0 | nan | nan | missing_baseline:2 |
| cache | affinity | 0 / 2 | 0 | nan | nan | missing_baseline:2 |
| fifo | affinity | 0 / 2 | 0 | nan | nan | missing_baseline:2 |
| fixed-ttl | affinity | 0 / 2 | 0 | nan | nan | missing_baseline:2 |

## Confirmatory repeats

| Policy | Seeds / runs | Trial IDs | Completed / submitted | Tasks/min | Mean JCT (s) | P95 (s) | Short / long slowdown | Output match to isolated |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |

No runs have this complete trial scope.

Exact seed IDs and per-seed trial IDs are in this scope's policy CSV. Rows with different seed sets are descriptive; use the paired table for comparisons.

This scope requires exactly trials [0, 1] for both policies within each seed. Partial repeats are excluded rather than averaged with full repeats.

Paired results: `paired_confirmatory.csv`. Each row uses its explicitly listed seed/trial pairs; excluded samples are not replaced by an intersection.

| Policy | Baseline | Eligible / excluded seeds | Trial pairs | Throughput ratio | JCT ratio | Excluded reasons |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| cache | fifo | 0 / 2 | 0 | nan | nan | confirmatory_trial_set_mismatch:2 |
| fixed-ttl | fifo | 0 / 2 | 0 | nan | nan | confirmatory_trial_set_mismatch:2 |
| cache | fifo | 0 / 2 | 0 | nan | nan | confirmatory_trial_set_mismatch:2 |
| fixed-ttl | fifo | 0 / 2 | 0 | nan | nan | confirmatory_trial_set_mismatch:2 |
| cache | affinity | 0 / 2 | 0 | nan | nan | missing_baseline:2 |
| fifo | affinity | 0 / 2 | 0 | nan | nan | missing_baseline:2 |
| fixed-ttl | affinity | 0 / 2 | 0 | nan | nan | missing_baseline:2 |
| cache | affinity | 0 / 2 | 0 | nan | nan | missing_baseline:2 |
| fifo | affinity | 0 / 2 | 0 | nan | nan | missing_baseline:2 |
| fixed-ttl | affinity | 0 / 2 | 0 | nan | nan | missing_baseline:2 |

Baselines: fifo, affinity. Complete exclusion diagnostics remain in `paired.csv`.
Battery-powered runs are listed but never paired.
These are finite-stream replay measurements. They do not establish steady-state capacity.
