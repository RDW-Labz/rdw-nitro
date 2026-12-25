---
license: apache-2.0
language:
  - en
base_model: Egzakta/Kvark-Sparkle-2.0-35B-A3B
base_model_relation: finetune
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - qwen4
  - moe
  - sparse-moe
  - 35b-a3b
  - vision
  - rdw-nitro
  - nitro-r11
  - rdw-strata
---

# RDW-Nitro-35B-A3B (R11, BF16)

RDW-Nitro-35B-A3B is RDW Labz's fine-tune of
[`Egzakta/Kvark-Sparkle-2.0-35B-A3B`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.0-35B-A3B)
(Apache-2.0), a 35B-total / 3B-active sparse MoE Qwen4 model with a vision encoder. This
repository holds the R11 best checkpoint (`best_hf_final`) in BF16.

On RDW Labz's internal 150-item harness, R11 ties stock Qwen4-35B-A3B: 67.21% against 67.50%
weighted, 99/150 each. The story is speed and the specialists. R11 decodes at 420.9 tok/s
peak median (388.13 tok/s warm) single-stream on one RTX 5090 with quantized `native5/all.gguf`
in a serial queue under the RDW Strata native Rust engine, and its task-specialist banks raise
the routed system to 74.08% on the same harness. That 74.08% figure is internal eval150 and is
not a broad win over DeepSeek-V4.1-Flash-1214. The quantized GGUF and NVFP4 builds are not
public yet; the live public weights are the BF16 shards, R11 LoRA and DFlash2 head on
[`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11).

Every number on this card is an RDW Labz internal measurement. None is a public leaderboard
result.

## Results at a glance

| What | Result | Measured on |
|---|---|---|
| Decode speed | **420.9 tok/s** single-stream (388.13 tok/s warm) | One RTX 5090 (32 GB), quantized `native5/all.gguf`, serial queue, 262,144-token context |
| Quality, eval150 | **67.21%** weighted, **99/150** unweighted | Internal 150-item harness. Stock Qwen4-35B-A3B on the same harness: 67.50%, 99/150 (a tie) |
| Specialists | switch **99.29%**, portable **97.62%**, route **+58.7 pts**, contracts/CUAD **+32.1 pts** | Paired internal evaluations |
| Specialist-routed system | **74.08%** against 67.21% for R11 greedy | Same internal harness |
| bench2 screen, 2026-12-24 | **27/28** semantic category-routed, 25/28 default | Internal 28-task screening suite, not a leaderboard |

Method, caveats and peer results are in [Evaluation](#evaluation-internal).

## Recommended runtime: RDW Strata native Rust engine

Serve Nitro with the **RDW Strata native Rust engine** (`rdwqwen4`), with the **vision encoder
enabled** and the **task-specialist banks loaded**. This is the recommended path, and it is the
engine every Nitro figure on this card was measured on.

The engine:

- serves the model natively with MTP (multi-token prediction) speculation;
- keeps the 20.5B-parameter PLE table in host RAM, so the model runs on one 32 GB GPU;
- runs the configured 262,144-token context window;
- loads the 27-layer vision encoder for image and video input;
- loads the specialist banks as selectable lanes: `switch`, `route`, `portable`, `cuad`,
  `company`, and the code lane `python09`.

| Setting | As measured |
|---|---|
| Hardware | One NVIDIA GeForce RTX 5090 (32 GB) |
| Context | `--max-context 262144` |
| KV cache | `--kv int8` |
| Speculation | MTP drafting |
| PLE table | Host RAM |
| Vision | Enabled (`--vision`) |
| Decode speed | 420.9 tok/s peak median single-stream on quantized `native5/all.gguf` in a serial queue (388.13 tok/s warm) |

The engine serves the GGUF build
([`RDWLabz/rdw-nitro-35b-a3b-GGUF`](https://huggingface.co/RDWLabz/rdw-nitro-35b-a3b-GGUF)) and
the NVFP4 export
([`RDWLabz/rdw-nitro-35b-a3b-NVFP4`](https://huggingface.co/RDWLabz/rdw-nitro-35b-a3b-NVFP4)).
This BF16 repository is the reference checkpoint for fine-tuning and conversion. The serving
stack exposes an OpenAI-compatible `/v1/chat/completions` endpoint, picks a lane per request and
reports it in the `x-nitro-adapter` response header.

The engine is an RDW Labz component and is not included in this model repository. The full
serving configuration is in
[`docs/serving.md`](https://github.com/RDW-Labz/rdw-nitro/blob/main/docs/serving.md) in the
GitHub record.

**Other runtimes.** Stock llama.cpp-family runtimes are a compatibility fallback for the GGUF
files only. They are not the recommended path for full quality or speed: MTP speculation, the
specialist lanes and the vision path described here are the Strata engine's, and no number on
this card was measured on a stock runtime.

## Model details

| Property | Value |
|---|---|
| Architecture | `Qwen4MoeForConditionalGeneration` (`qwen4_moe`) |
| Layers | 40: 30 Gated DeltaNet (`linear_attention`) + 10 indexed/full attention |
| Experts | 256 routed (8 active per token) + 1 shared, per layer |
| Hidden size | 2048 (16 attention heads, head_dim 256, 2 KV heads) |
| Vocab | 248,320 |
| Vision | 27-layer encoder (patch 16); image and video inputs |
| PLE | 20.5B-parameter n-gram embedding table (layer 2), carried from the base model |
| Extra heads | MTP head; DFlash2 speculative draft head (`RDW-Nitro-35B-A3B-DFlash2`) |
| Files | BF16 safetensors, 3 shards, 111,934,559,562 bytes including the PLE table |
| Context (served) | 262,144 tokens |
| Base model | `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (Apache-2.0), derived from `Qwen4-35B-A3B` (Apache-2.0) |
| Teacher (training data) | `DeepSeek-V4.1-Flash-1214` (MIT) |
| Licence | Apache-2.0 |

**What changed from the base.** R11 is a LoRA fine-tune (rank 64, alpha 128) of the language
trunk on verifier-checked reasoning and tool traces, generated in part with
DeepSeek-V4.1-Flash-1214 as teacher: 160 steps, 5,477 dataset sequences, 57,016,320 trainable
parameters, final train loss 0.1464. The experts, routers, vision encoder, MTP head and PLE
table are carried from the base model.

## Task specialists

The specialists are LoRA adapters that the Strata engine loads as banks and serves as lanes.
The adapters are published in
[`RDWLabz/rdw-nitro-35b-a3b-adapters`](https://huggingface.co/RDWLabz/rdw-nitro-35b-a3b-adapters).

| Lane | Used for | Internal result (paired, specialist against base) |
|---|---|---|
| `switch` | Task specialist | 99.29% |
| `portable` | Skill and tool selection from a catalog | 97.62% |
| `route` | Request routing | +58.7 points |
| `cuad` | Contract clause extraction | +32.1 points |
| `company` | Company directory lookup | No result reported; treat as experimental |
| `python09` | Python code lane | 5/6 code tasks on the bench2 screen (below) |

`python09` is an engine-side bank and is not one of the six adapters in the adapters repository.

## Evaluation (internal)

All figures in this section are RDW Labz internal evaluations run by RDW Labz, including the
peer rows. They are not public-leaderboard results and are not comparable to third-party
benchmark tables.

### eval150

Internal eval150 harness: 150 items, one verifier, composite weights SWE .30, GPQA .25,
AIME .20, vision image .15, vision video .10, temperature 0. Retest 2026-12-22 on the live R11
serve on one RTX 5090; deterministic (byte-identical to the 2026-12-19 run). SWE, GPQA and AIME
are the harness's own category labels.

| Metric | Nitro R11 | Stock Qwen4-35B-A3B, same harness |
|---|---|---|
| **Composite (weighted)** | **67.21%** | 67.50% |
| Unweighted | 99/150 (66.00%) | 99/150 |
| SWE | 85.0 | Nitro trails by 5.00 |
| GPQA | 87.5 | Nitro leads by 2.50 |
| AIME | 56.7 | Nitro leads by 6.67 |
| Vision image | 40.0 | Nitro trails by 5.00 |
| Vision video | 25.0 | Tied |

This is a tie at this size, not a win. The fine-tune moves points between categories and leaves
the unweighted total unchanged.

### Specialists and the routed system

In paired internal evaluations the specialists score: switch 99.29%, portable 97.62%, route
+58.7 points and contracts/CUAD +32.1 points. A routed system that dispatches to the
specialists scores **74.08%** on the eval150 harness, against 67.21% for R11 greedy. The 74.08%
figure needs the specialist adapters and a router; it is not the score of this checkpoint alone.
It is an internal eval150 result and is not a broad win over DeepSeek-V4.1-Flash-1214.

### Serving speed

One RTX 5090 (32 GB), RDW Strata native engine, `--max-context 262144`, `--kv int8`, MTP
speculation on quantized `native5/all.gguf`: **420.9 tok/s** peak median single-stream
(non-stream wall, 256 completion tokens, median of three trials); warm run **388.13 tok/s**.
The engine has no continuous batching and serves a serial queue. This is a single-machine
measurement. The quantized GGUF build is not public yet.

### bench2 screen (2026-12-24)

bench2 is an internal 28-task screening suite written by RDW Labz: math 7, code 6 (executed
against tests in an isolated subprocess), extraction 4, grounded QA 4, long context 3,
specialist 4. It is a quick regression screen, not a leaderboard. Scores come from single
runs, and one item is worth 3.6 points.

Two scores are reported. "Semantic" means the answer is correct. "Strict" means it is correct
and in exactly the requested format.

| Nitro configuration | Semantic | Strict | Median latency | Semantic misses |
|---|---|---|---|---|
| Default (specialist lanes, thinking off) | 25/28 | 17/28 | 0.23 s | m2, m5 (math), c4 (timezone code) |
| Reasoning high, math/grounded/long-context items only (14 items) | 14/14 | 10/14 | 0.33 s | none |
| Category-routed (composite of the two rows above) | **27/28 (96.4%)** | 21/28 | about 0.3 s | c4 (timezone code) |

Default-run breakdown: math 5/7, code 5/6, extraction 4/4, grounded 4/4, long context 3/3,
specialist 4/4.

Hosted peers on the same suite and grader:

| Peer | Semantic | Strict | Median latency (includes about 4 s agent startup) |
|---|---|---|---|
| inkling-2-mini | 28/28 | 28/28 | 5.75 s |
| qwen4-35b-a3b (hosted) | 27/28 | 26/28 | 6.33 s |
| glm-5.3-flash | 25/28 | 25/28 | 6.08 s |
| claude-haiku-5-5 | 28/28 | 26/28 | 9.77 s |
| claude-sonnet-5-6 | 28/28 | 28/28 | 9.27 s |
| gpt-6.1-sol | 28/28 | 28/28 | 12.58 s |
| deepseek-v4.1-flash-1214 | 28/28 | 27/28 | 10.00 s |

How to read these tables:

- Five of the seven peers answered all 28 items correctly. Nitro did not. This screen does not
  show parity with those models, and no such claim is made.
- The category-routed row is a composite, not a single run. It takes the reasoning-high
  outputs for the 14 math, grounded and long-context items and the default-lane outputs for the
  14 code, extraction and specialist items. The two sets are disjoint and were graded by the
  same grader. It models a client that turns reasoning on for those three categories and leaves
  it off elsewhere; the caller sets that per request.
- Reasoning is not applied to code. In a separate run with reasoning forced on every item,
  three code answers were cut off at the token limit, so code stays on the default `python09`
  lane.
- Latency is not like-for-like. Nitro was called directly over HTTP on its own serving
  endpoint at temperature 0. Peers were called through the one-shot `hermes` command-line agent
  against hosted endpoints, at the agent's default sampling settings, which adds about 4 s of
  agent startup plus network time. The latency columns show what each path cost in this setup,
  not model speed.
- Strict scores on Nitro mostly reflect formatting. With thinking off, Nitro often wraps a
  requested bare value in Markdown or adds an explanation. The three semantic misses in default
  mode were a conditional-probability answer cut off at the token limit (m2), a wrong recurrence
  value (m5) and date-parsing code that ignored the timezone offset (c4). Reasoning mode
  answered m2 and m5 correctly.
- The four specialist items are a lane check. They went to the `cuad` lane (two contract
  items), the `portable` lane (skill selection) and the `all` lane (route selection), and all
  four passed. Every peer also passed them, so they confirm lane selection rather than measure
  specialist quality. The code lane `python09` handled all six code tasks and passed five.
- The grader was revised twice after the first pass (four rule fixes: one expected-answer
  typo, tolerance for Markdown bold, numeric equality for "2.40" against "2.4", and no
  requirement for code fences). All saved outputs were regraded with the final grader
  (`bench2.py`, sha256 prefix `b9a30d0c1cefdfd8`); no output was changed.

Request settings used for Nitro:

```json
{"temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}
```

```json
{"temperature": 0, "reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": true}}
```

The first is the default condition; the second is the reasoning condition.

## Limitations

- On the general harness R11 ties stock Qwen4-35B-A3B. It trails on SWE and vision image.
- Vision works but is the weakest area: 40.0 on image and 25.0 on video in eval150.
- With thinking off, R11 missed two of seven math items on the bench2 screen and often departs
  from strict output formats. Turn reasoning on for math-style requests, and validate output
  format where it matters.
- The `company` specialist has no reported result and should be treated as experimental.
- The speed figure and the specialist lanes depend on the RDW Strata engine. Other runtimes
  will not reproduce them.
- All evaluations are internal and have not been independently reproduced.

## Variants

| Repository | Format |
|---|---|
| [`RDWLabz/rdw-nitro-35b-a3b`](https://huggingface.co/RDWLabz/rdw-nitro-35b-a3b) (this) | BF16 safetensors (3 shards), HF config and processor |
| [`RDWLabz/rdw-nitro-35b-a3b-GGUF`](https://huggingface.co/RDWLabz/rdw-nitro-35b-a3b-GGUF) | GGUF, the R11 release form served by the Strata engine |
| [`RDWLabz/rdw-nitro-35b-a3b-NVFP4`](https://huggingface.co/RDWLabz/rdw-nitro-35b-a3b-NVFP4) | NVFP4 expert / FP8 attention export for RTX 5090-class GPUs |
| [`RDWLabz/rdw-nitro-35b-a3b-adapters`](https://huggingface.co/RDWLabz/rdw-nitro-35b-a3b-adapters) | R11 LoRA and five task specialists (switch, route, portable, cuad, company) |

## Licence and attribution

Apache-2.0. Copyright 2026 RDW Labz (rDW, LLC).

- This model is a derivative of `Egzakta/Kvark-Sparkle-2.0-35B-A3B` by Egzakta AI Lab / KVARK
  (Apache-2.0).
- Kvark-Sparkle-2.0-35B-A3B is itself a derivative of `Qwen4-35B-A3B` by the Qwen Team, Alibaba
  Group (Apache-2.0).
- The DFlash2 speculative draft head is `Qwen4-35B-A3B-Dflash2` (Apache-2.0).
- Training traces were generated in part with `DeepSeek-V4.1-Flash-1214` as teacher (MIT).

Upstream notices are reproduced in
[`NOTICE`](https://github.com/RDW-Labz/rdw-nitro/blob/main/NOTICE), and the licence text is in
[`LICENSE`](https://github.com/RDW-Labz/rdw-nitro/blob/main/LICENSE), both in the GitHub
record: https://github.com/RDW-Labz/rdw-nitro
