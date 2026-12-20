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

- R11 internal scoreboard (N=150 harness, greedy): **67.42%** overall — SWE 87.5, GPQA 90,
  AIME 33.3, vimg 60, vvid 30.
- Deepcheck routed system (internal): **74.08%** vs. R11 greedy **67.42%**.
- suite5 (750-item internal mixed suite, specialist build vs. base): **0.8636 vs. 0.4158**;
  switch 0.996, route 0.900, portable 0.946, cuad 0.612, company 0.286.
- Paired specialist evaluations (internal): switch 99.29% vs. base 19.11%; portable 97.62%;
  route +58.7 points; CUAD F1 gains.

## Licence and attribution

Apache-2.0. Derived from `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (Apache-2.0) ← `Qwen4-35B-A3B`
(Apache-2.0); teacher `DeepSeek-V4.1-Flash-1214` (MIT). Full notices in the GitHub record
`NOTICE`.

## Release status

Adapters staged, not yet uploaded (2026-12-19). Remove this section when published.
