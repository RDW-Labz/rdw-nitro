---
license: apache-2.0
language:
  - en
base_model: Egzakta/Kvark-Sparkle-2.0-35B-A3B
library_name: transformers
pipeline_tag: text-generation
tags:
  - qwen4
  - moe
  - sparse-moe
  - 35b-a3b
  - rdw-nitro
  - nitro-r11
---

# RDW-Nitro-35B-A3B (R11, BF16)

**RDW-Nitro-35B-A3B** is RDW Labz's fine-tune of
[`Egzakta/Kvark-Sparkle-2.0-35B-A3B`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.0-35B-A3B)
(Apache-2.0), a 35B-total / 3B-active sparse MoE Qwen4 model. This repository holds the **R11
best checkpoint** (`best_hf_final`) in BF16.

## Model details

| Property | Value |
|---|---|
| Architecture | `Qwen4MoeForConditionalGeneration` (`qwen4_moe`) |
| Layers | 40 — 30 Gated DeltaNet (`linear_attention`) + 10 indexed/full attention |
| Experts | 256 routed (8 active per token) + 1 shared per layer |
| Hidden size | 2048 (16 attention heads, head_dim 256, 2 KV heads) |
| Vocab | 248,320 |
| Vision | 27-layer encoder (patch 16); image/video inputs supported |
| PLE | 20.5B-parameter n-gram embedding table (layer 2), from the base model |
| Extra heads | MTP head; DFlash2 speculative draft head (separate repo: `RDW-Nitro-35B-A3B-DFlash2`) |
| Precision | BF16 |
| Context (served) | 262,144 tokens |
| Base model | `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (Apache-2.0) ← `Qwen4-35B-A3B` (Apache-2.0) |
| Teacher (training data) | DeepSeek-V4.1-Flash-1214 (MIT) |
| Licence | Apache-2.0 |

**What changed vs. the base.** R11 is a LoRA-based fine-tune (rank 64, alpha 128) of the language
trunk on verifier-checked reasoning and tool traces for the RDW-Nitro line, generated in part
with DeepSeek-V4.1-Flash-1214 as teacher (160 steps, 5,477 dataset sequences, 57,016,320
trainable parameters, final train loss 0.1464). Experts, routers, vision encoder, MTP head and
PLE table are carried from the base model.

## Evaluation — internal

**All figures are RDW Labz internal evaluations, not public-leaderboard results.**

R11 internal scoreboard (N=150 harness, greedy):

| Task | Score |
|---|---|
| **Overall** | **67.42%** |
| SWE | 87.5 |
| GPQA | 90.0 |
| AIME | 33.3 |
| vimg | 60.0 |
| vvid | 30.0 |

A routed system ("Deepcheck") using the task specialists scores **74.08%** on the same harness
versus R11 greedy **67.42%**.

suite5 (750-item internal mixed suite, specialist build vs. base): **0.8636 vs. 0.4158**.
Per-suite specialist build: switch 0.996, route 0.900, portable 0.946, cuad 0.612, company 0.286.

Paired specialist evaluations (internal): switch 99.29% vs. base 19.11%; portable 97.62%;
route +58.7 points; CUAD F1 gains.

## Serving

Measured on one RTX 5090 (32 GB) with the RDW Strata native engine: ~373 tok/s single-stream
decode, ~383 tok/s aggregate concurrent, prefill ~11k tok/s, 262,144-token context, needle
recall exact at ~110k tokens. See the GitHub record for full serving notes:
`https://github.com/RDW-Labz/rdw-nitro`.

## Variants

| Repository | Format |
|---|---|
| `RDWLabz/rdw-nitro-35b-a3b` (this) | BF16 safetensors (3 shards), HF config + processor |
| `RDWLabz/rdw-nitro-35b-a3b-GGUF` | GGUF for llama.cpp-family runtimes |
| `RDWLabz/rdw-nitro-35b-a3b-NVFP4` | NVFP4 expert / FP8 attention export for RTX 5090-class GPUs |
| `RDWLabz/rdw-nitro-35b-a3b-adapters` | R11 LoRA + five task specialists (switch, route, portable, cuad, company) |

## Licence and attribution

Apache-2.0. This model is a derivative of `Egzakta/Kvark-Sparkle-2.0-35B-A3B` by Egzakta AI Lab
/ KVARK (Apache-2.0), itself a derivative of `Qwen4-35B-A3B` by the Qwen Team, Alibaba Group
(Apache-2.0). The DFlash2 draft head is `Qwen4-35B-A3B-Dflash2` (Apache-2.0). Training traces
were generated in part with `DeepSeek-V4.1-Flash-1214` (MIT). Upstream notices are reproduced in
the repository `NOTICE` file.

## Release status

Weights are staged and not yet uploaded (2026-12-19). Remove this section when the weights are
published.
