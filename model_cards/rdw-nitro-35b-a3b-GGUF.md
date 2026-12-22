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

GGUF release of **RDW-Nitro-35B-A3B** R11, RDW Labz's fine-tune of
[`Egzakta/Kvark-Sparkle-2.0-35B-A3B`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.0-35B-A3B)
(Apache-2.0). This is the R11 GGUF release form (native5 layout). The 2026-12-22 eval150 retest
was run against the live R11 serve on one RTX 5090 with RDW Labz's Strata native engine (GGUF
layout, MTP speculation, PLE table in host RAM).

## Files

| File | Size (bytes) | Notes |
|---|---|---|
| `all.gguf` | 16,728,177,792 | R11 GGUF (`native5` layout) — the R11 weights benchmarked |
| `special.gguf` | 16,728,177,792 | Specialist-routed build GGUF |
| `Nitro-Strata-R11.gguf` | 16,728,177,792 | Single-GGUF R11 export |

The matching PLE (n-gram embedding) and MTP draft files are base-model components and are
required alongside the GGUF; the GGUF release layout for third-party runtimes is pending final
packaging.

## Model

| Property | Value |
|---|---|
| Architecture | `Qwen4MoeForConditionalGeneration` (`qwen4_moe`), 40 layers (30 linear-attention + 10 indexed-attention) |
| Experts | 256 routed (8 active) + 1 shared per layer, 35B total / 3B active |
| Vision | 27-layer encoder |
| Context (served) | 262,144 tokens |
| Licence | Apache-2.0 |

## Evaluation — internal

**All figures below are RDW Labz internal evaluations, not public-leaderboard results.**
Evaluated on the internal eval150 harness: 150 items, same verifier, composite weights
SWE .30, GPQA .25, AIME .20, vision image .15, vision video .10; temp 0. Retest 2026-12-22 on
the live R11 serve; deterministic (byte-identical to the 2026-12-19 run).

| Metric | Nitro R11 |
|---|---|
| **Composite (weighted)** | **67.21%** |
| Unweighted | 99/150 (66.00%) |
| SWE | 85.0 |
| GPQA | 87.5 |
| AIME | 56.7 |
| Vision image | 40.0 |
| Vision video | 25.0 |

**Same-harness comparison.** Qwen4-35B-A3B stock scores **67.50%** weighted and **99/150**
unweighted on the same harness — a tie at this size. Nitro leads on AIME (+6.67) and GPQA
(+2.50), trails on SWE (-5.00) and vision image (-5.00), with vision video tied. The story is
speed and the specialists.

**Specialists (paired internal evaluations):**

| Specialist | Result |
|---|---|
| switch | 99.29% |
| route | +58.7 points |
| portable | 97.62% |
| contracts / CUAD | +32.1 points |

The routed system using the specialists scores **74.08%** (internal, same harness).

## Serving (measured, internal)

One RTX 5090 (32 GB), RDW Strata native engine, `--max-context 262144`, `--kv int8`, MTP
speculation: **420.9 tok/s single-stream** (non-stream wall, 256 completion tokens; median of
three trials).

## Licence and attribution

Apache-2.0. Derived from `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (Apache-2.0) ← `Qwen4-35B-A3B`
(Apache-2.0); DFlash2 draft head `Qwen4-35B-A3B-Dflash2` (Apache-2.0); teacher
`DeepSeek-V4.1-Flash-1214` (MIT). Full notices in the GitHub record `NOTICE` and the repository
`LICENSE`.

Repository record: https://github.com/RDW-Labz/rdw-nitro
