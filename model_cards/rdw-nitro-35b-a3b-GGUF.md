---
license: apache-2.0
language:
  - en
base_model: Egzakta/Kvark-Sparkle-2.0-35B-A3B
library_name: gguf
pipeline_tag: text-generation
tags:
  - gguf
  - qwen4
  - moe
  - 35b-a3b
  - rdw-nitro
  - nitro-r11
---

# RDW-Nitro-35B-A3B-GGUF (R11)

GGUF quantization of **RDW-Nitro-35B-A3B** R11, RDW Labz's fine-tune of
[`Egzakta/Kvark-Sparkle-2.0-35B-A3B`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.0-35B-A3B)
(Apache-2.0).

## Files

| File | Size (bytes) | Notes |
|---|---|---|
| `all.gguf` | 16,728,177,792 | R11 native GGUF (`native5` layout) |
| `special.gguf` | 16,728,177,792 | Specialist-routed build GGUF |
| `Nitro-Strata-R11.gguf` | 16,728,177,792 | Single-GGUF R11 export |

The matching PLE (n-gram embedding) and MTP draft files are base-model components; the GGUF
release layout for third-party runtimes is pending final packaging.

## Model

| Property | Value |
|---|---|
| Architecture | `Qwen4MoeForConditionalGeneration` (`qwen4_moe`), 40 layers (30 linear-attention + 10 indexed-attention) |
| Experts | 256 routed (8 active) + 1 shared per layer, 35B total / 3B active |
| Vision | 27-layer encoder |
| Context (served) | 262,144 tokens |
| Licence | Apache-2.0 |

## Evaluation — internal

**All figures are RDW Labz internal evaluations, not public-leaderboard results.**

- R11 internal scoreboard (N=150 harness, greedy): **67.42%** overall — SWE 87.5, GPQA 90,
  AIME 33.3, vimg 60, vvid 30.
- Deepcheck routed system (internal): **74.08%** vs. R11 greedy **67.42%**.
- suite5 (750-item internal mixed suite, specialist build vs. base): **0.8636 vs. 0.4158**;
  switch 0.996, route 0.900, portable 0.946, cuad 0.612, company 0.286.
- Paired specialist evaluations (internal): switch 99.29% vs. base 19.11%; portable 97.62%;
  route +58.7 points; CUAD F1 gains.

## Serving (measured, internal)

One RTX 5090 (32 GB), RDW Strata native engine, `--max-context 262144`, `--kv int8`, MTP
speculation: ~373 tok/s single-stream decode, ~383 tok/s aggregate concurrent, prefill
~11k tok/s, needle recall exact at ~110k tokens.

## Licence and attribution

Apache-2.0. Derived from `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (Apache-2.0) ← `Qwen4-35B-A3B`
(Apache-2.0); DFlash2 draft head `Qwen4-35B-A3B-Dflash2` (Apache-2.0); teacher
`DeepSeek-V4.1-Flash-1214` (MIT). Full notices in the GitHub record `NOTICE`.

## Release status

Files staged, not yet uploaded (2026-12-19). Remove this section when published.
