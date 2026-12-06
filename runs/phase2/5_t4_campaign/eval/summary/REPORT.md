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
| affinity (4521cb83) | 3 / 3 | [0] | 60 / 60 | 2.417 | 73.98 | 149.2 | 1.66 / 1.7 | 0.217 |
| cache (6ffbee52) | 3 / 3 | [0] | 60 / 60 | 2.424 | 72.03 | 147.2 | 1.7 / 1.65 | 0.233 |
| fifo (42eadd78) | 3 / 3 | [0] | 60 / 60 | 2.422 | 73.9 | 148.7 | 1.7 / 1.69 | 0.183 |
| isolated (f89a9f09) | 1 / 1 | [0] | 20 / 20 | 1.257 | 332 | 638.2 | 15 / 6.13 | 1 |
| joint (aebabe3c) | 3 / 3 | [0] | 60 / 60 | 2.441 | 71.17 | 142.8 | 1.71 / 1.61 | 0.233 |
| joint-checkpoint (c0310004) | 3 / 3 | [0] | 60 / 60 | 2.481 | 67.59 | 132.8 | 1.63 / 1.54 | 0.217 |
| queue (f44ae5aa) | 3 / 3 | [0] | 60 / 60 | 2.402 | 74.69 | 151.6 | 1.71 / 1.69 | 0.233 |
| fixed-ttl (8d175b50) | 3 / 3 | [0] | 60 / 60 | 2.417 | 74.1 | 149.9 | 1.79 / 1.69 | 0.2 |
| ram-cache (32f7767b) | 3 / 3 | [0] | 60 / 60 | 2.377 | 78.72 | 157.5 | nan / nan | nan |

Exact seed IDs and per-seed trial IDs are in this scope's policy CSV. Rows with different seed sets are descriptive; use the paired table for comparisons.

Only trial 0 is used for every strategy and baseline in this scope. Additional baseline repeats do not remove T0-only ablations.

Paired results: `paired_t0.csv`. Each row uses its explicitly listed seed/trial pairs; excluded samples are not replaced by an intersection.

| Policy | Baseline | Eligible / excluded seeds | Trial pairs | Throughput ratio | JCT ratio | Excluded reasons |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| affinity | fifo | 3 / 0 | 3 | 0.9979 | 0.9978 |  |
| cache | fifo | 3 / 0 | 3 | 1.001 | 0.9693 |  |
| joint | fifo | 3 / 0 | 3 | 1.008 | 0.9632 |  |
| joint-checkpoint | fifo | 3 / 0 | 3 | 1.023 | 0.9189 |  |
| queue | fifo | 3 / 0 | 3 | 0.9918 | 1.007 |  |
| fixed-ttl | fifo | 3 / 0 | 3 | 0.9979 | 1.003 |  |
| ram-cache | fifo | 0 / 3 | 0 | nan | nan | resource_mismatch:3 |
| cache | affinity | 3 / 0 | 3 | 1.003 | 0.9713 |  |
| fifo | affinity | 3 / 0 | 3 | 1.002 | 1.002 |  |
| joint | affinity | 3 / 0 | 3 | 1.01 | 0.9653 |  |
| joint-checkpoint | affinity | 3 / 0 | 3 | 1.026 | 0.9212 |  |
| queue | affinity | 3 / 0 | 3 | 0.994 | 1.009 |  |
| fixed-ttl | affinity | 3 / 0 | 3 | 1 | 1.005 |  |
| ram-cache | affinity | 0 / 3 | 0 | nan | nan | resource_mismatch:3 |

## Confirmatory repeats

| Policy | Seeds / runs | Trial IDs | Completed / submitted | Tasks/min | Mean JCT (s) | P95 (s) | Short / long slowdown | Output match to isolated |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cache (6ffbee52) | 3 / 6 | [0, 1] | 120 / 120 | 2.427 | 71.53 | 145.9 | 1.69 / 1.64 | 0.217 |
| fifo (42eadd78) | 3 / 6 | [0, 1] | 120 / 120 | 2.419 | 73.92 | 147.5 | 1.69 / 1.7 | 0.167 |

Exact seed IDs and per-seed trial IDs are in this scope's policy CSV. Rows with different seed sets are descriptive; use the paired table for comparisons.

This scope requires exactly trials [0, 1] for both policies within each seed. Partial repeats are excluded rather than averaged with full repeats.

Paired results: `paired_confirmatory.csv`. Each row uses its explicitly listed seed/trial pairs; excluded samples are not replaced by an intersection.

| Policy | Baseline | Eligible / excluded seeds | Trial pairs | Throughput ratio | JCT ratio | Excluded reasons |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| affinity | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| cache | fifo | 3 / 0 | 6 | 1.003 | 0.9653 |  |
| joint | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint-checkpoint | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| queue | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| fixed-ttl | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| ram-cache | fifo | 0 / 3 | 0 | nan | nan | resource_mismatch:3 |
| cache | affinity | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| fifo | affinity | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint | affinity | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint-checkpoint | affinity | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| queue | affinity | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| fixed-ttl | affinity | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| ram-cache | affinity | 0 / 3 | 0 | nan | nan | resource_mismatch:3 |

Baselines: fifo, affinity. Complete exclusion diagnostics remain in `paired.csv`.
Battery-powered runs are listed but never paired.
These are finite-stream replay measurements. They do not establish steady-state capacity.
