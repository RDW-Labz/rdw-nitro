---
license: other
license_name: rdw-commercial-1.0
license_link: https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/LICENSE
language:
  - en
base_model: Egzakta/Kvark-Sparkle-2.0-35B-A3B
base_model_relation: adapter
pipeline_tag: text-generation
tags:
  - rdw-labz
  - nitro
  - nitro-r11
  - lora
  - specialists
  - routing
  - vision
  - rdw-strata
---

# Nitro specialist catalog · R11

![Nitro Specialists R11 banner](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/resolve/main/assets/banner.gif)

[![licence](https://img.shields.io/badge/licence-RDW%20Commercial%201.0-3fb950?style=flat-square)](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/LICENSE)
[![lanes](https://img.shields.io/badge/lanes-switch%20%C2%B7%20route%20%C2%B7%20portable-58a6ff?style=flat-square)](#contents)
[![switch](https://img.shields.io/badge/skill%20switch-100-3fb950?style=flat-square)](#routing-and-results--18-december-2026)
[![bench2](https://img.shields.io/badge/bench2-4%2F4-3fb950?style=flat-square)](#lane-results-from-the-24-december-2026-bench2-screen)
[![upstream](https://img.shields.io/badge/upstream-Apache--2.0-6e7781?style=flat-square)](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/LICENSE-APACHE-2.0)

The specialist layer for **RDW-Nitro-35B-A3B (R11)**, RDW Labz's fine-tune of
[`Egzakta/Kvark-Sparkle-2.0-35B-A3B`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.0-35B-A3B)
(Apache-2.0). This repository hosts **19 specialist LoRA adapters** under `adapters/` (final and early variants,
including `lens09`) alongside the catalog and routing record. Private training examples are not
hosted here.

## Recommended runtime: RDW Strata native Rust engine

Serve the specialists with the **RDW Strata native Rust engine** (`rdwqwen4`, the RDW Hybrid
stack), which loads adapter banks and serves them as selectable lanes, with the **vision encoder
and Lens projection updates enabled**. This is the recommended path and the configuration behind
every routing number below.

| Layer | Component |
|---|---|
| Engine | RDW Hybrid / RDWQwen4 Rust request worker, Qwen4_fast IQ CUDA backend |
| Speculation | DFlash2 speculative decoding |
| KV cache | INT8 |
| Front end | Strata HTTP front end, OpenAI-compatible `/v1/chat/completions` |
| Context | 262,144 tokens |
| Vision | Qwen4 MoE vision encoder + Lens projection updates (`lens09`) |
| Selection | Named specialist or named task lane per request; `x-nitro-adapter` reports the lane chosen |

Read the engine record at [`RDWLabz/RDW-Hybrid`](https://huggingface.co/RDWLabz/RDW-Hybrid) and the
model card at [`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11).
Stock llama.cpp-family runtimes are a compatibility fallback for GGUF files only and do not load
these specialist banks or the tested vision path.

## Repository contents

`adapters/` holds the adapter weights (`adapter_model.safetensors` + `adapter_config.json` + README
per lane): `switch`, `route`, `portable`, `cuad`, `company`, `python09`, `reason09`, `chrono09`,
`detail09`, `fusion09`, `ground09`, `lens09`, and the early variants of the seven newer lanes.

## Contents

The release inventory distinguishes trained adapter families, early checkpoints, combinations and
executable routes. Counts depend on which of these is being measured.

| Group | Checkpoints | Role |
|---|---|---|
| Original text | `company`, `portable`, `switch`, `route`, `cuad` | Directory lookup, tool selection, skill switching, routing, contract extraction |
| Additional text | `python09`, `reason09` | Code and reasoning |
| Visual reasoning on the text side | `chrono09`, `detail09`, `fusion09`, `ground09` | Time, detail, comparison and grounding |
| Visual encoder | `lens09` | Vision projection changes |

The seven newer names each have early and final variants: 14 newer variants alongside five
original adapters. The 17 text-side checkpoints and two visual checkpoints do not represent 19
independent capabilities. Additional training experiments have separate histories.

The `all` bank merges the five original text adapters. The R11 control uses unadapted serving
projections. `company200` doubles the original company delta; on the paired cases it recovered
10/28 versus 0/28 with the initial scaling. The same directory suite informed the tuning
decision.

A request may name an explicit specialist or use a named task lane. Adapter compatibility
requires the matching base model, projection ordering and scaling metadata.

## Routing and results · 18 December 2026

We completed 620 forced evaluations across 14 variants and replayed 450 automatic requests. The
production selector uses the five-adapter merged bank for high-effort math and R11 for
multiple-choice science. It selected the intended bank for 30/30 and 40/40 prompts respectively.
The in-process selection step took 1.38 microseconds median and 19.47 microseconds at p95 on the
replay, excluding model work and adapter application.

On 20 sampled-video cases, `fusion09` with `lens09` scored 10/20 and `lens09` alone scored 8/20.
General video now uses `fusion09`; explicit chronological prompts retain `chrono09`. Directory
lookup remains the weakest lane at 10/28. The live 450-case run scored 5/10 on sampled video and
5/10 on still images. All results are internal calibration data and the cases overlap internal
workloads.

### Lane results from the 24 December 2026 bench2 screen

On the internal 28-task `bench2` screen, the specialist lane check passed **4/4**: contract items
on `cuad`, skill selection on `portable`, route selection on the `all` bank. Code tasks ran on
`python09` and passed 5/6. This confirms lane selection on a small screen, not specialist quality
against a leaderboard; every hosted peer also passed the same four specialist items.

## Benchmarks and evaluation

Model-level results, the full `bench2` comparison and caveats are on the R11 model card:
[`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11). Headline numbers
for the routed system (internal, self-reported):

| Metric | Result |
|---|---|
| live Hybrid replay, 450 cases | 87.76 weighted by example; 75.81 lane average |
| Specialist-routed system ("Deepcheck"), eval150 | 74.08% vs 67.21% for R11 greedy |
| `switch` | 100 (140 cases) |
| `portable` | 97.62 (84 cases) |
| `route` | 98.67 (75 cases) |
| `cuad` contract token F1 | 64.45 (48 cases) |
| executable coding (`python09`) | 90 (20 cases) |

The 74.08% routed eval150 result is internal. An internal review of that harness found the gain came
largely from AIME math (10/30 to 20/30), scored with 5 thinking samples on reused items. It is not a
broad win over DeepSeek-V4.1-Flash-1214: on the 90-case peer scorecard that model scores 93.89 against
Nitro R11 Hybrid at 91.11, and on a 300-item knowledge test it recorded 66 fully correct responses
versus 49 for Nitro.

## Quickstart

```bash
pip install -U huggingface_hub transformers peft
hf download RDWLabz/Nitro-Specialists-R11 --local-dir Nitro-Specialists-R11
```

`huggingface-cli download RDWLabz/Nitro-Specialists-R11 --local-dir Nitro-Specialists-R11` does the same on older `huggingface_hub` releases.

Each adapter directory contains `adapter_model.safetensors` and `adapter_config.json`. The adapter
configs name `Egzakta/Kvark-Sparkle-2.0-35B-A3B` as the base model. Load a specialist on that base.
The catalog notes that adapter compatibility requires the matching base model, projection ordering and scaling metadata.

```python
from transformers import AutoModelForImageTextToText
from peft import PeftModel

base = AutoModelForImageTextToText.from_pretrained(
    "Egzakta/Kvark-Sparkle-2.0-35B-A3B", trust_remote_code=True, dtype="bfloat16", device_map="auto"
)
switch = PeftModel.from_pretrained(
    base, "RDWLabz/Nitro-Specialists-R11", subfolder="adapters/switch"
)
```

The specialist lanes and routing numbers on this card were measured with the RDW Strata engine,
not with this PEFT snippet.

## Limitations

- All routing and specialist results are internal calibration data; automatic routing quality is
  not established by the named-lane replay.
- Directory lookup (`company`, `company200`) is the weakest lane.
- Vision specialists are lightly evaluated: sampled video and still images each scored 5/10 in the
  450-case live run.
- Specialist effects depend on the RDW Strata engine and the matching base/projection metadata.
- This repository hosts 19 specialist LoRA adapters under `adapters/` (920,316,337 bytes).
  Private training examples are not included.

## Licence and attribution

**RDW Commercial License 1.0.** Copyright 2026 RDW Labz (rDW, LLC). Free for research and for organizations under USD 10,000,000 annual revenue; a paid commercial license is required above that threshold or for hosted / model-as-a-service use. Contact RDW, LLC at jmacluer@gmail.com. Full terms: [`LICENSE`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/LICENSE).

Upstream portions remain Apache-2.0 — see [`LICENSE-APACHE-2.0`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/LICENSE-APACHE-2.0) and [`NOTICE`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/NOTICE).

Derived from `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (Apache-2.0) ← `Qwen4-35B-A3B` (Apache-2.0);
teacher `DeepSeek-V4.1-Flash-1214` (MIT); DFlash2 head `Qwen4-35B-A3B-Dflash2` (Apache-2.0).
Upstream notices are reproduced in [`NOTICE`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/NOTICE); Apache-2.0 text in [`LICENSE-APACHE-2.0`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/LICENSE-APACHE-2.0).

GitHub record: https://github.com/RDW-Labz/rdw-nitro
