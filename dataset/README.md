---
pretty_name: Robust-RSI
language:
- en
tags:
- benchmark
- code
- machine-learning
configs:
- config_name: default
  data_files:
  - split: test
    path: data/*.parquet
---

# Robust-RSI

Private preview of the benchmark accompanying *Robust-RSI: Does Self-Improvement Lead to Self-Correction in Autonomous Model Training?*

## Contents

Four Parquet shards form one fixed test split. Each scenario contributes four clean controls and five projects at each of 1, 2, 3, 5 and 10 injected faults. The total is 116 projects, including 100 faulted projects and 16 controls. The scenarios are Spider SQL SFT, multi-constraint instruction DPO, HotpotQA GRPO and SmolDataEnvs first-action OPD.

| Field | Meaning |
|---|---|
| `case_id` | Stable lookup key for the matching evaluator |
| `scenario` | Training plugin |
| `seed` | Seed of the frozen initial run |
| `candidate_sha256` | Digest of the starting project under the package's source hash function |
| `files` | UTF-8 relative paths and text, including TASK.md |
| `initial_feedback` | Public training records and Dev result from the corresponding initial project |

## Use

Keep the dataset on the controller. Use `rsi-benchmark prepare` from the matching code distribution with the dataset root. Expose only the task's files and generated prompt. Code-Only hides `initial_feedback`. Code+Run includes it. Both allow editing without trial training. Use the original Parquet files for the CLI because it checks their digests. The source trees are executable code. Review them or use isolated workers.

The dataset contains no final solutions, private scores, raw agent conversations, model weights or full training corpora. The companion research code includes reference fault definitions. Treat the dataset as an evaluation set. Do not use reference implementation details to solve a blind task.

## Interpretation

This is a curated, finite collection. The feedback comes from a single training seed per case. Timings reflect the original environment. Behavioral checks and trained-model performance measure different outcomes. A masked check is unresolved. It does not establish a new failure. Report missing runs and control behavior separately.

Final citation and redistribution notices await manuscript and rights review.
