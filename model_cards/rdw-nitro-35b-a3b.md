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
Internal eval150 harness (150 items, same verifier, composite weights SWE .30, GPQA .25,
AIME .20, vision image .15, vision video .10; temp 0), retest 2026-12-22 on the live R11 GGUF
serve.

| Metric | Nitro R11 |
|---|---|
| **Composite (weighted)** | **67.21%** |
| Unweighted | 99/150 (66.00%) |
| SWE | 85.0 |
| GPQA | 87.5 |
| AIME | 56.7 |
| Vision image | 40.0 |
| Vision video | 25.0 |

Qwen4-35B-A3B stock scores **67.50%** weighted and **99/150** unweighted on the same harness —
a tie at this size; the story is speed and the specialists.

Specialists (paired internal evaluations): switch 99.29%, route +58.7 points, portable 97.62%,
contracts/CUAD +32.1 points. Routed system: **74.08%** (internal, same harness).

## Serving

Measured on one RTX 5090 (32 GB) with the RDW Strata native engine: **420.9 tok/s
single-stream**, 262,144-token context. See the GitHub record for full serving notes:
`https://github.com/RDW-Labz/rdw-nitro`.

## Variants

| Repository | Format |
|---|---|
| `RDWLabz/rdw-nitro-35b-a3b` (this) | BF16 safetensors (3 shards), HF config + processor |
| `RDWLabz/rdw-nitro-35b-a3b-GGUF` | GGUF — the benchmarked live-serve form |
| `RDWLabz/rdw-nitro-35b-a3b-NVFP4` | NVFP4 expert / FP8 attention export for RTX 5090-class GPUs |
| `RDWLabz/rdw-nitro-35b-a3b-adapters` | R11 LoRA + five task specialists (switch, route, portable, cuad, company) |

## Licence and attribution

Apache-2.0. This model is a derivative of `Egzakta/Kvark-Sparkle-2.0-35B-A3B` by Egzakta AI Lab
/ KVARK (Apache-2.0), itself a derivative of `Qwen4-35B-A3B` by the Qwen Team, Alibaba Group
(Apache-2.0). The DFlash2 draft head is `Qwen4-35B-A3B-Dflash2` (Apache-2.0). Training traces
were generated in part with `DeepSeek-V4.1-Flash-1214` (MIT). Upstream notices are reproduced in
the repository `NOTICE` file.
