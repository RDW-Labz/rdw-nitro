---
license: apache-2.0
language:
  - en
base_model: RDWLabz/rdw-nitro-35b-a3b
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags:
  - gguf
  - qwen4
  - moe
  - 35b-a3b
  - rdw-nitro
  - nitro-r11
  - rdw-strata
---

# RDW-Nitro-35B-A3B-GGUF (R11)

GGUF release of
[RDW-Nitro-35B-A3B](https://huggingface.co/RDWLabz/rdw-nitro-35b-a3b) R11, RDW Labz's
fine-tune of
[`Egzakta/Kvark-Sparkle-2.0-35B-A3B`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.0-35B-A3B)
(Apache-2.0). This is the R11 GGUF release form in the `native5` layout, the form the RDW Strata
native engine serves.

Every number on this card is an RDW Labz internal measurement. None is a public leaderboard
result.

## Recommended runtime: RDW Strata native Rust engine

Serve these files with the **RDW Strata native Rust engine** (`rdwqwen4`), with the **vision
encoder enabled** and the **task-specialist banks loaded** (`switch`, `route`, `portable`,
`cuad`, `company`, plus the code lane `python09`). This is the recommended path. The engine
serves the model natively with MTP speculation, keeps the PLE table in host RAM and runs a
262,144-token context. Measured on one RTX 5090 (32 GB): **420.9 tok/s** peak median
single-stream (388.13 tok/s warm) on quantized `native5/all.gguf` in a serial queue with MTP
drafting. This GGUF repository is not public yet.

The engine is an RDW Labz component and is not included in this repository. The serving
configuration is in
[`docs/serving.md`](https://github.com/RDW-Labz/rdw-nitro/blob/main/docs/serving.md) in the
GitHub record.

**Stock GGUF runtimes are a compatibility fallback only.** llama.cpp-family runtimes are not the
recommended path for full quality or speed. MTP speculation, the specialist lanes and the vision
path described here are the Strata engine's, and no number on this card was measured on a stock
runtime.

## Files

| File | Size (bytes) | Notes |
|---|---|---|
| `all.gguf` | 16,728,177,792 | R11 GGUF (`native5` layout), the R11 weights benchmarked |
| `special.gguf` | 16,728,177,792 | Specialist-routed build GGUF |
| `Nitro-Strata-R11.gguf` | 16,728,177,792 | Single-GGUF R11 export |

**Required companion files.** The PLE (n-gram embedding) table and the MTP draft files are
base-model components and are required alongside the GGUF. As served for the measurements
below, the engine paired `all.gguf` with the expert pack and PLE GGUF from
`Qwen4-35B-A3B-UD-IQ3_XXS` and with the base MTP head; see `docs/serving.md` for the exact
layout.

## Model

| Property | Value |
|---|---|
| Architecture | `Qwen4MoeForConditionalGeneration` (`qwen4_moe`), 40 layers (30 Gated DeltaNet + 10 attention) |
| Experts | 256 routed (8 active) + 1 shared per layer; 35B total / 3B active |
| Vision | 27-layer encoder, enabled in the engine with `--vision` |
| PLE | 20.5B-parameter n-gram embedding table (layer 2), held in host RAM |
| Context (served) | 262,144 tokens |
| Licence | Apache-2.0 |

## Evaluation (internal)

All figures below are RDW Labz internal evaluations run by RDW Labz, including the peer
results. They are not public-leaderboard results.

### eval150

150 items, one verifier, composite weights SWE .30, GPQA .25, AIME .20, vision image .15,
vision video .10, temperature 0. Retest 2026-12-22 on the live R11 serve (Strata engine, GGUF
layout, MTP speculation, PLE in host RAM) on one RTX 5090; deterministic (byte-identical to the
2026-12-19 run).

| Metric | Nitro R11 | Stock Qwen4-35B-A3B, same harness |
|---|---|---|
| **Composite (weighted)** | **67.21%** | 67.50% |
| Unweighted | 99/150 (66.00%) | 99/150 |
| SWE | 85.0 | Nitro trails by 5.00 |
| GPQA | 87.5 | Nitro leads by 2.50 |
| AIME | 56.7 | Nitro leads by 6.67 |
| Vision image | 40.0 | Nitro trails by 5.00 |
| Vision video | 25.0 | Tied |

This is a tie at this size. The story is speed and the specialists.

### Specialists

| Specialist | Result (paired internal evaluation) |
|---|---|
| switch | 99.29% |
| portable | 97.62% |
| route | +58.7 points |
| contracts / CUAD | +32.1 points |

The specialist-routed system scores **74.08%** on the eval150 harness, against 67.21% for R11
greedy. That figure needs the specialist adapters and a router. It is an internal eval150 result
and is not a broad win over DeepSeek-V4.1-Flash-1214.

### Serving speed

One RTX 5090 (32 GB), RDW Strata native engine, `--max-context 262144`, `--kv int8`, MTP
speculation on quantized `native5/all.gguf`: **420.9 tok/s** peak median single-stream
(non-stream wall, 256 completion tokens, median of three trials); warm run **388.13 tok/s**.
The engine has no continuous batching and serves a serial queue. This GGUF build is not public yet.

### bench2 screen (2026-12-24)

An internal 28-task screening suite (math 7, code 6, extraction 4, grounded QA 4, long context
3, specialist 4). It is not a leaderboard. "Semantic" means correct; "strict" means correct and
in exactly the requested format.

| Nitro configuration | Semantic | Strict | Median latency |
|---|---|---|---|
| Default (specialist lanes, thinking off) | 25/28 | 17/28 | 0.23 s |
| Reasoning high, math/grounded/long-context items only (14 items) | 14/14 | 10/14 | 0.33 s |
| Category-routed (composite of the two rows above) | **27/28 (96.4%)** | 21/28 | about 0.3 s |

The category-routed row is stitched from the two runs above on disjoint item sets with the same
grader: reasoning for math, grounded and long-context items, default lanes for code, extraction
and specialist items. Its only miss is one timezone code task. The four specialist tasks passed
4/4, and the code lane `python09` passed 5/6.

Hosted peers on the same suite (semantic, then strict where it differs, then median latency):
inkling-2-mini 28/28 at 5.75 s; qwen4-35b-a3b 27/28, strict 26/28, at 6.33 s; glm-5.3-flash
25/28 at 6.08 s; claude-haiku-5-5 28/28, strict 26/28, at 9.77 s; claude-sonnet-5-6 28/28 at
9.27 s; gpt-6.1-sol 28/28 at 12.58 s; deepseek-v4.1-flash-1214 28/28, strict 27/28, at 10.00 s.

Latency is not like-for-like: Nitro was called directly over HTTP with thinking off at
temperature 0, while peers went through the one-shot `hermes` agent, which adds about 4 s of
startup. Five of the seven peers answered all 28 items correctly and Nitro did not; no parity
with those models is claimed. The
[main model card](https://huggingface.co/RDWLabz/rdw-nitro-35b-a3b) has the full tables and
reading notes.

## Licence and attribution

Apache-2.0. Copyright 2026 RDW Labz (rDW, LLC).

- Derivative of `Egzakta/Kvark-Sparkle-2.0-35B-A3B` by Egzakta AI Lab / KVARK (Apache-2.0),
  itself a derivative of `Qwen4-35B-A3B` by the Qwen Team, Alibaba Group (Apache-2.0).
- DFlash2 speculative draft head: `Qwen4-35B-A3B-Dflash2` (Apache-2.0).
- Teacher for training traces: `DeepSeek-V4.1-Flash-1214` (MIT).

Upstream notices are in [`NOTICE`](https://github.com/RDW-Labz/rdw-nitro/blob/main/NOTICE) and
the licence text is in [`LICENSE`](https://github.com/RDW-Labz/rdw-nitro/blob/main/LICENSE),
both in the GitHub record: https://github.com/RDW-Labz/rdw-nitro
