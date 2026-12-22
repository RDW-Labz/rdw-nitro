---
license: apache-2.0
language:
  - en
base_model: Egzakta/Kvark-Sparkle-2.0-35B-A3B
library_name: peft
pipeline_tag: text-generation
tags:
  - lora
  - peft
  - qwen4
  - moe
  - 35b-a3b
  - rdw-nitro
  - nitro-r11
---

# RDW-Nitro-35B-A3B adapters (R11 LoRA + task specialists)

LoRA adapters for **RDW-Nitro-35B-A3B** R11, RDW Labz's fine-tune of
[`Egzakta/Kvark-Sparkle-2.0-35B-A3B`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.0-35B-A3B)
(Apache-2.0).

## Contents

| Adapter | Size (bytes) | Role |
|---|---|---|
| `r11` (R11 trunk LoRA) | 228,105,464 | The R11 delta over the base model |
| `switch` | 57,056,144 | Task specialist |
| `route` | 57,056,144 | Task specialist |
| `portable` | 57,056,144 | Task specialist |
| `company` | 57,056,144 | Task specialist |
| `cuad` | 114,072,568 | Task specialist |

A "specialist build" also exists as per-specialist native `.bin` weight sets (6 × 1,176,371,200
bytes: all, switch, route, portable, cuad, company) and per-specialist GGUF builds; packaging of
those for release is pending.

## LoRA configuration

| Adapter | Rank | Alpha | Target modules |
|---|---|---|---|
| `r11` trunk | 64 | 128 | language trunk projections |
| `switch` | 16 | 32 | 7 |
| `route` | 16 | 32 | 7 |
| `portable` | 16 | 32 | 7 |
| `company` | 16 | 32 | 7 |
| `cuad` | 32 | 64 | 7 |

Training meta for R11: 160 steps, 5,477 dataset sequences, 57,016,320 trainable parameters,
final train loss 0.1464. Base-model tensors are unchanged.

Note for re-packaging: the adapter configs on disk still point `base_model_name_or_path` at the
build path (not a Hub id); set it to `Egzakta/Kvark-Sparkle-2.0-35B-A3B` before uploading.

## Evaluation — internal

**All figures are RDW Labz internal evaluations, not public-leaderboard results.**

- R11 internal scoreboard (eval150 harness, retest 2026-12-22): **67.21%** weighted composite —
  SWE 85.0, GPQA 87.5, AIME 56.7, vision image 40.0, vision video 25.0; 99/150 unweighted.
- Qwen4-35B-A3B stock, same harness: 67.50% weighted, 99/150 — a tie at this size.
- Routed system (internal, same harness): **74.08%**.
- Specialists (paired internal evaluations): switch 99.29%, route +58.7 points, portable 97.62%,
  contracts/CUAD +32.1 points.

## Licence and attribution

Apache-2.0. Derived from `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (Apache-2.0) ← `Qwen4-35B-A3B`
(Apache-2.0); teacher `DeepSeek-V4.1-Flash-1214` (MIT). Full notices in the GitHub record
`NOTICE`.
