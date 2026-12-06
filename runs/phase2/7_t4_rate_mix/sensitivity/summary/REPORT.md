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
| fifo (42eadd78) | 3 / 3 | [0] | 60 / 60 | 2.071 | 149 | 256.9 | 3.42 / 2.51 | 0.05 |
| joint (aebabe3c) | 3 / 3 | [0] | 60 / 60 | 2.119 | 135.4 | 239.6 | 2.99 / 2.25 | 0.0333 |
| joint-checkpoint (c0310004) | 3 / 3 | [0] | 60 / 60 | 2.221 | 123.1 | 201.6 | 2.81 / 2.04 | 0.0833 |
| fifo (42eadd78) | 3 / 3 | [0] | 60 / 60 | 3.066 | 37.73 | 89.59 | 1.22 / 1.26 | 0.217 |
| joint (aebabe3c) | 3 / 3 | [0] | 60 / 60 | 3.121 | 36.08 | 82.72 | 1.22 / 1.22 | 0.25 |
| joint-checkpoint (c0310004) | 3 / 3 | [0] | 60 / 60 | 3.128 | 34.46 | 78.97 | 1.15 / 1.14 | 0.217 |
| fifo (42eadd78) | 3 / 3 | [0] | 60 / 60 | 1.487 | 55.8 | 116.5 | 1.3 / 1.26 | 0.2 |
| joint (aebabe3c) | 3 / 3 | [0] | 60 / 60 | 1.486 | 54.73 | 117.6 | 1.26 / 1.24 | 0.2 |
| joint-checkpoint (c0310004) | 3 / 3 | [0] | 60 / 60 | 1.502 | 52.81 | 111.9 | 1.23 / 1.19 | 0.183 |
| fifo (42eadd78) | 3 / 3 | [0] | 60 / 60 | 3.013 | 115.5 | 224.1 | 2.89 / 2.76 | 0.15 |
| joint (aebabe3c) | 3 / 3 | [0] | 60 / 60 | 3.08 | 109.5 | 213.1 | 2.81 / 2.58 | 0.183 |
| joint-checkpoint (c0310004) | 3 / 3 | [0] | 60 / 60 | 3.172 | 109.2 | 202.8 | 2.89 / 2.57 | 0.183 |

Exact seed IDs and per-seed trial IDs are in this scope's policy CSV. Rows with different seed sets are descriptive; use the paired table for comparisons.

Only trial 0 is used for every strategy and baseline in this scope. Additional baseline repeats do not remove T0-only ablations.

Paired results: `paired_t0.csv`. Each row uses its explicitly listed seed/trial pairs; excluded samples are not replaced by an intersection.

| Policy | Baseline | Eligible / excluded seeds | Trial pairs | Throughput ratio | JCT ratio | Excluded reasons |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| joint | fifo | 3 / 0 | 3 | 1.023 | 0.9065 |  |
| joint-checkpoint | fifo | 3 / 0 | 3 | 1.071 | 0.8037 |  |
| joint | fifo | 3 / 0 | 3 | 1.015 | 0.9579 |  |
| joint-checkpoint | fifo | 3 / 0 | 3 | 1.017 | 0.9189 |  |
| joint | fifo | 3 / 0 | 3 | 0.9985 | 0.9848 |  |
| joint-checkpoint | fifo | 3 / 0 | 3 | 1.009 | 0.9535 |  |
| joint | fifo | 3 / 0 | 3 | 1.022 | 0.9364 |  |
| joint-checkpoint | fifo | 3 / 0 | 3 | 1.052 | 0.9327 |  |
| fifo | joint | 3 / 0 | 3 | 0.9782 | 1.108 |  |
| joint-checkpoint | joint | 3 / 0 | 3 | 1.047 | 0.8838 |  |
| fifo | joint | 3 / 0 | 3 | 0.9855 | 1.044 |  |
| joint-checkpoint | joint | 3 / 0 | 3 | 1.002 | 0.9587 |  |
| fifo | joint | 3 / 0 | 3 | 1.002 | 1.016 |  |
| joint-checkpoint | joint | 3 / 0 | 3 | 1.011 | 0.968 |  |
| fifo | joint | 3 / 0 | 3 | 0.9792 | 1.071 |  |
| joint-checkpoint | joint | 3 / 0 | 3 | 1.03 | 0.9959 |  |

## Confirmatory repeats

| Policy | Seeds / runs | Trial IDs | Completed / submitted | Tasks/min | Mean JCT (s) | P95 (s) | Short / long slowdown | Output match to isolated |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |

No runs have this complete trial scope.

Exact seed IDs and per-seed trial IDs are in this scope's policy CSV. Rows with different seed sets are descriptive; use the paired table for comparisons.

This scope requires exactly trials [0, 1, 2] for both policies within each seed. Partial repeats are excluded rather than averaged with full repeats.

Paired results: `paired_confirmatory.csv`. Each row uses its explicitly listed seed/trial pairs; excluded samples are not replaced by an intersection.

| Policy | Baseline | Eligible / excluded seeds | Trial pairs | Throughput ratio | JCT ratio | Excluded reasons |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| joint | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint-checkpoint | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint-checkpoint | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint-checkpoint | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint-checkpoint | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| fifo | joint | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint-checkpoint | joint | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| fifo | joint | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint-checkpoint | joint | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| fifo | joint | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint-checkpoint | joint | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| fifo | joint | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint-checkpoint | joint | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |

Baselines: fifo, joint. Complete exclusion diagnostics remain in `paired.csv`.
Battery-powered runs are listed but never paired.
These are finite-stream replay measurements. They do not establish steady-state capacity.
