---
license: apache-2.0
language:
  - en
base_model: Egzakta/Kvark-Sparkle-2.0-35B-A3B
base_model_relation: adapter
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
  - rdw-strata
---

# RDW-Nitro-35B-A3B adapters (R11 LoRA + task specialists)

LoRA adapters for
[RDW-Nitro-35B-A3B](https://huggingface.co/RDWLabz/rdw-nitro-35b-a3b) R11, RDW Labz's
fine-tune of
[`Egzakta/Kvark-Sparkle-2.0-35B-A3B`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.0-35B-A3B)
(Apache-2.0). The repository holds the R11 trunk LoRA and five task specialists.

Every number on this card is an RDW Labz internal measurement. None is a public leaderboard
result.

## Recommended runtime: RDW Strata native Rust engine

Use these specialists with the **RDW Strata native Rust engine** (`rdwqwen4`), which loads them
as banks and serves them as lanes next to the R11 model, with the **vision encoder enabled**.
The recommended set is `switch`, `route`, `portable`, `cuad` and `company`, plus the code lane
`python09`. The engine serves the model natively with MTP speculation, keeps the PLE table in
host RAM and runs a 262,144-token context; R11 measured **420.9 tok/s** peak median
single-stream (388.13 tok/s warm) on one RTX 5090 (32 GB) with quantized `native5/all.gguf` in
a serial queue. The live specialist adapters are the 19 files under `adapters/` on
[`RDWLabz/Nitro-Specialists-R11`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11).

`python09` is an engine-side bank and is not one of the six adapters in this repository. The
engine is an RDW Labz component and is not included here; serving notes are in
[`docs/serving.md`](https://github.com/RDW-Labz/rdw-nitro/blob/main/docs/serving.md) in the
GitHub record.

Outside the engine, these are standard PEFT LoRA adapters over the base model. Stock
llama.cpp-family runtimes are a compatibility fallback for the
[GGUF repository](https://huggingface.co/RDWLabz/rdw-nitro-35b-a3b-GGUF) only, and they are not
the recommended path for full quality or speed.

## Contents

| Adapter | Size (bytes) | LoRA rank / alpha | Target modules | Role |
|---|---|---|---|---|
| `r11` | 228,105,464 | 64 / 128 | Language trunk projections | The R11 delta over the base model |
| `switch` | 57,056,144 | 16 / 32 | 7 | Task specialist |
| `route` | 57,056,144 | 16 / 32 | 7 | Task specialist: request routing |
| `portable` | 57,056,144 | 16 / 32 | 7 | Task specialist: skill and tool selection |
| `company` | 57,056,144 | 16 / 32 | 7 | Task specialist: company directory lookup |
| `cuad` | 114,072,568 | 32 / 64 | 7 | Task specialist: contract clauses |

R11 training: 160 steps, 5,477 dataset sequences, 57,016,320 trainable parameters, final train
loss 0.1464. Base-model tensors are unchanged; the experts, routers, vision encoder, MTP head
and PLE table are carried from the base.

## Evaluation (internal)

All figures below are RDW Labz internal evaluations. They are not public-leaderboard results.

### Specialists

| Specialist | Result (paired internal evaluation, specialist against base) |
|---|---|
| `switch` | 99.29% |
| `portable` | 97.62% |
| `route` | +58.7 points |
| `cuad` (contracts / CUAD) | +32.1 points |
| `company` | No result reported; treat as experimental |

A routed system that dispatches to the specialists scores **74.08%** on the internal eval150
harness, against 67.21% for R11 greedy. That figure needs these adapters and a router. It is an
internal eval150 result and is not a broad win over DeepSeek-V4.1-Flash-1214.

### R11

On the eval150 harness (150 items, temperature 0, retest 2026-12-22) R11 scores **67.21%**
weighted and 99/150 unweighted: SWE 85.0, GPQA 87.5, AIME 56.7, vision image 40.0, vision video
25.0. Stock Qwen4-35B-A3B scores 67.50% weighted and 99/150 on the same harness, a tie. Nitro
leads on AIME (+6.67) and GPQA (+2.50) and trails on SWE (-5.00) and vision image (-5.00). The
story is speed and the specialists.

### bench2 screen (2026-12-24)

An internal 28-task screening suite (math 7, code 6, extraction 4, grounded QA 4, long context
3, specialist 4), not a leaderboard.

- The four specialist tasks passed 4/4. The two contract items were served by the `cuad` lane,
  skill selection by `portable` and route selection by the `all` lane. These items are a lane
  check; the hosted peers also passed them.
- The code lane `python09` passed 5/6 code tasks.
- Nitro overall: 25/28 semantic and 17/28 strict in default mode (median 0.23 s); 14/14 semantic
  and 10/14 strict with reasoning high on the 14 math, grounded and long-context items; **27/28
  semantic (96.4%)** and 21/28 strict category-routed, a composite of those two runs on disjoint
  item sets with the same grader. The only category-routed miss is one timezone code task.
- Hosted peers on the same suite scored between 25/28 and 28/28 semantic, and five of the seven
  scored 28/28. No parity with those models is claimed. The
  [main model card](https://huggingface.co/RDWLabz/rdw-nitro-35b-a3b) has the full tables and
  reading notes.

## Licence and attribution

Apache-2.0. Copyright 2026 RDW Labz (rDW, LLC).

- Adapters for a derivative of `Egzakta/Kvark-Sparkle-2.0-35B-A3B` by Egzakta AI Lab / KVARK
  (Apache-2.0), itself a derivative of `Qwen4-35B-A3B` by the Qwen Team, Alibaba Group
  (Apache-2.0).
- DFlash2 speculative draft head paired with the model: `Qwen4-35B-A3B-Dflash2` (Apache-2.0).
- Teacher for training traces: `DeepSeek-V4.1-Flash-1214` (MIT).

Upstream notices are in [`NOTICE`](https://github.com/RDW-Labz/rdw-nitro/blob/main/NOTICE) and
the licence text is in [`LICENSE`](https://github.com/RDW-Labz/rdw-nitro/blob/main/LICENSE),
both in the GitHub record: https://github.com/RDW-Labz/rdw-nitro
