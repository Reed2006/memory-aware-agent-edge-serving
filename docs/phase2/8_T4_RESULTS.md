# Phase 2 AWS T4 results

The main campaign and both supplements ran on an AWS g4dn.xlarge (Tesla T4, Amazon Linux 2023). The experiment used repository commit `333d1fe`, llama.cpp build 11669 (`620d2225c`), CUDA 13.5, and the pinned Qwen3-4B Q4_K_M model. The standard backend used two slots, 24,576 total context tokens, f16 KV, and disabled host caching. The RAM-cache comparison used its own resource group.

## Results for the final report

| Experiment | Evidence |
| --- | --- |
| Main campaign (57 dev, 38 eval, 12 tool-wait sensitivity runs) | [Eval report](../../runs/phase2/5_t4_campaign/eval/summary/REPORT.md), [confirmatory pairs](../../runs/phase2/5_t4_campaign/eval/summary/paired_confirmatory.csv), [trial-0 pairs](../../runs/phase2/5_t4_campaign/eval/summary/paired_t0.csv), [tool-wait sensitivity](../../runs/phase2/5_t4_campaign/sensitivity/summary/REPORT.md) |
| Frontier (9 runs) | [Preregistration](../../runs/phase2/6_t4_frontier/PREREG.md), [seed screen](../../runs/phase2/6_t4_frontier/seed-screen.txt), [report](../../runs/phase2/6_t4_frontier/eval/summary/REPORT.md), [trial-0 pairs](../../runs/phase2/6_t4_frontier/eval/summary/paired_t0.csv) |
| Rate/mix (36 runs) | [Report](../../runs/phase2/7_t4_rate_mix/sensitivity/summary/REPORT.md), [trial-0 pairs](../../runs/phase2/7_t4_rate_mix/sensitivity/summary/paired_t0.csv) |

- T4 dev selected `cache`, chose 4-second aging for the joint variants, and retained FIFO as best fixed. The freeze dropped B2F because it did not beat FIFO on dev. The supplements therefore compare FIFO, joint and joint-checkpoint, with a single FIFO cell per seed and condition. The M4 frontier's three seeds (3116, 3129, 3120) were also the top three in the T4 load screen. [Frozen config](../../runs/phase2/5_t4_campaign/manifests/frozen.json)
- On held-out T4 eval, `cache` had a mean job completion time ratio of **0.965** vs FIFO (95% seed-bootstrap interval 0.951–0.975) and a throughput ratio of **1.003** (0.982–1.019), across three seeds with two matched trials each. Joint and joint-checkpoint have trial-0 comparisons. Their confirmatory rows lack matched repeats.
- The T4 joint-checkpoint policy saved and restored **15** checkpoints on eval seed 1103, trial 0. Use the raw counts across all cells and the measured cost profile before drawing a conclusion about the handoff's prediction of rare T4 checkpoints. [Run record](../../runs/phase2/5_t4_campaign/eval/eval/main/joint-checkpoint/S1103-T0/raw/macro_runs.jsonl) · [T4 profile](../../runs/phase2/5_t4_campaign/profiles/profile.json)
- For cross-platform comparisons, pair each policy against its own platform baseline. Label the supplements as single-trial evidence. These results measure replay performance.

## Reproduction and provenance

Use [the main campaign handoff](7_TODO.md) for setup and the `t4` preset. The recorded main campaign session ended normally after resuming following an interruption between standard eval and RAM-cache eval. The completed standard eval runs were retained.

The supplements were launched serially through `phase2.plan` with the T4 cost profile and frozen config, the eval workload, 20 jobs per seed, and `lognormal:2:1` tool gaps. The frontier used phase `eval` at `scaled:3.5`. The rate/mix supplement used phase `sensitivity`, seeds 1101–1103, and separate manifests for arrival-double, mix-long, mix-short and arrival-half, with `scaled:3.5` as the base arrival rate. Both used `--only-labels fifo,joint,joint-checkpoint --no-isolated`; their summaries reuse isolated references from the main T4 eval. The backend ran one unmeasured three-job dev warm-up before the measured frontier. The manifests and server records preserve exact settings and commands. Regenerate manifests on a new host so their input and output paths resolve there.
