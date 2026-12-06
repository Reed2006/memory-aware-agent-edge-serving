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
| affinity (4521cb83) | 3 / 3 | [0] | 30 / 30 | 2.666 | 71.4 | 134 | 2.21 / 1.94 | 0.333 |
| affinity-fixed-j2 (654f202a) | 3 / 3 | [0] | 30 / 30 | 2.605 | 76.27 | 120.3 | 6.55 / 1.69 | 0.333 |
| affinity-fixed-j3 (8376ef42) | 3 / 3 | [0] | 30 / 30 | 2.53 | 75.09 | 127.9 | 4.44 / 1.8 | 0.333 |
| cache-a4 (6ffbee52) | 3 / 3 | [0] | 30 / 30 | 2.786 | 65.05 | 120.2 | 2.19 / 1.71 | 0.333 |
| fifo (42eadd78) | 3 / 3 | [0] | 30 / 30 | 2.634 | 72.1 | 135.3 | 2.32 / 1.95 | 0.333 |
| fixed-k1-j1 (f89a9f09) | 3 / 3 | [0] | 30 / 30 | 1.518 | 160.2 | 274.6 | 17.8 / 3.42 | 1 |
| fixed-k1-jinf (64f02c48) | 3 / 3 | [0] | 30 / 30 | 2.316 | 87.41 | 160.9 | 2.82 / 2.33 | 0.267 |
| fixed-k2-j2 (f4348eb5) | 3 / 3 | [0] | 30 / 30 | 2.573 | 78.01 | 122.4 | 6.77 / 1.72 | 0.333 |
| fixed-k2-j3 (8df38ae3) | 3 / 3 | [0] | 30 / 30 | 2.501 | 77.11 | 130 | 4.64 / 1.88 | 0.233 |
| fixed-k2-j4 (05f2467e) | 3 / 3 | [0] | 30 / 30 | 2.631 | 74.33 | 132.5 | 3.89 / 1.93 | 0.3 |
| joint-a16 (bf53f512) | 3 / 3 | [0] | 30 / 30 | 2.783 | 63.31 | 115.8 | 2.78 / 1.55 | 0.3 |
| joint-a4 (aebabe3c) | 3 / 3 | [0] | 30 / 30 | 2.727 | 66.71 | 123.6 | 2.2 / 1.75 | 0.3 |
| joint-a8 (33353caf) | 3 / 3 | [0] | 30 / 30 | 2.768 | 64.39 | 119.5 | 2.6 / 1.62 | 0.3 |
| joint-checkpoint-a4 (c0310004) | 3 / 3 | [0] | 30 / 30 | 2.744 | 66.11 | 122.9 | 2.23 / 1.74 | 0.367 |
| queue-a4 (f44ae5aa) | 3 / 3 | [0] | 30 / 30 | 2.626 | 72.05 | 133.6 | 2.3 / 1.94 | 0.2 |
| ttl-10-a4 (8d175b50) | 3 / 3 | [0] | 30 / 30 | 2.587 | 74.73 | 141 | 2.48 / 2 | 0.267 |
| ttl-15-a4 (7b71a702) | 3 / 3 | [0] | 30 / 30 | 2.579 | 75.29 | 142.4 | 2.52 / 2.01 | 0.3 |
| ttl-30-a4 (64711758) | 3 / 3 | [0] | 30 / 30 | 2.587 | 74.77 | 141.1 | 2.51 / 2 | 0.233 |
| ram-cache (32f7767b) | 3 / 3 | [0] | 30 / 30 | 2.566 | 75.15 | 138.6 | nan / nan | nan |

Exact seed IDs and per-seed trial IDs are in this scope's policy CSV. Rows with different seed sets are descriptive; use the paired table for comparisons.

Only trial 0 is used for every strategy and baseline in this scope. Additional baseline repeats do not remove T0-only ablations.

Paired results: `paired_t0.csv`. Each row uses its explicitly listed seed/trial pairs; excluded samples are not replaced by an intersection.

| Policy | Baseline | Eligible / excluded seeds | Trial pairs | Throughput ratio | JCT ratio | Excluded reasons |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| affinity | fifo | 3 / 0 | 3 | 1.011 | 0.9914 |  |
| affinity-fixed-j2 | fifo | 3 / 0 | 3 | 0.9872 | 1.071 |  |
| affinity-fixed-j3 | fifo | 3 / 0 | 3 | 0.9641 | 1.056 |  |
| cache-a4 | fifo | 3 / 0 | 3 | 1.054 | 0.9062 |  |
| fixed-k1-j1 | fifo | 3 / 0 | 3 | 0.5836 | 2.244 |  |
| fixed-k1-jinf | fifo | 3 / 0 | 3 | 0.8844 | 1.213 |  |
| fixed-k2-j2 | fifo | 3 / 0 | 3 | 0.9765 | 1.093 |  |
| fixed-k2-j3 | fifo | 3 / 0 | 3 | 0.9553 | 1.077 |  |
| fixed-k2-j4 | fifo | 3 / 0 | 3 | 1 | 1.035 |  |
| joint-a16 | fifo | 3 / 0 | 3 | 1.051 | 0.887 |  |
| joint-a4 | fifo | 3 / 0 | 3 | 1.035 | 0.9284 |  |
| joint-a8 | fifo | 3 / 0 | 3 | 1.045 | 0.8964 |  |
| joint-checkpoint-a4 | fifo | 3 / 0 | 3 | 1.039 | 0.9179 |  |
| queue-a4 | fifo | 3 / 0 | 3 | 0.9978 | 0.9999 |  |
| ttl-10-a4 | fifo | 3 / 0 | 3 | 0.9831 | 1.04 |  |
| ttl-15-a4 | fifo | 3 / 0 | 3 | 0.9789 | 1.049 |  |
| ttl-30-a4 | fifo | 3 / 0 | 3 | 0.983 | 1.041 |  |
| ram-cache | fifo | 0 / 3 | 0 | nan | nan | resource_mismatch:3 |

## Confirmatory repeats

| Policy | Seeds / runs | Trial IDs | Completed / submitted | Tasks/min | Mean JCT (s) | P95 (s) | Short / long slowdown | Output match to isolated |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |

No runs have this complete trial scope.

Exact seed IDs and per-seed trial IDs are in this scope's policy CSV. Rows with different seed sets are descriptive; use the paired table for comparisons.

This scope requires exactly trials [0, 1, 2] for both policies within each seed. Partial repeats are excluded rather than averaged with full repeats.

Paired results: `paired_confirmatory.csv`. Each row uses its explicitly listed seed/trial pairs; excluded samples are not replaced by an intersection.

| Policy | Baseline | Eligible / excluded seeds | Trial pairs | Throughput ratio | JCT ratio | Excluded reasons |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| affinity | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| affinity-fixed-j2 | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| affinity-fixed-j3 | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| cache-a4 | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| fixed-k1-j1 | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| fixed-k1-jinf | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| fixed-k2-j2 | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| fixed-k2-j3 | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| fixed-k2-j4 | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint-a16 | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint-a4 | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint-a8 | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| joint-checkpoint-a4 | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| queue-a4 | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| ttl-10-a4 | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| ttl-15-a4 | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| ttl-30-a4 | fifo | 0 / 3 | 0 | nan | nan | confirmatory_trial_set_mismatch:3 |
| ram-cache | fifo | 0 / 3 | 0 | nan | nan | resource_mismatch:3 |

Baselines: fifo. Complete exclusion diagnostics remain in `paired.csv`.
Battery-powered runs are listed but never paired.
These are finite-stream replay measurements. They do not establish steady-state capacity.
