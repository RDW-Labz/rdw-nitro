---
license: other
license_name: rdw-commercial-1.0
license_link: https://huggingface.co/RDWLabz/RDW-Hybrid/blob/main/LICENSE
language:
  - en
tags:
  - rdw-labz
  - nitro
  - rdw-hybrid
  - rdwqwen4
  - rust
  - cuda
  - inference
  - vision
---

# RDW Hybrid · RDWQwen4

![RDW Hybrid RDWQwen4 banner](https://huggingface.co/RDWLabz/RDW-Hybrid/resolve/main/assets/banner.gif)

[![licence](https://img.shields.io/badge/licence-RDW%20Commercial%201.0-3fb950?style=flat-square)](https://huggingface.co/RDWLabz/RDW-Hybrid/blob/main/LICENSE)
[![engine](https://img.shields.io/badge/engine-rev%209b16cd6-58a6ff?style=flat-square)](#stack)
[![decode](https://img.shields.io/badge/decode-420.9%20tok%2Fs-3fb950?style=flat-square)](#measured-performance)
[![context](https://img.shields.io/badge/context-262%2C144-8b949e?style=flat-square)](#stack)
[![vision](https://img.shields.io/badge/vision-Lens%20updates-3fb950?style=flat-square)](#stack)

Public engine integration record for the **RDW Strata native Rust engine** (`rdwqwen4`, RDW Hybrid
stack), Rust revision `9b16cd6`, tested with RDW-Nitro-35B-A3B R11 on one RTX 5090. This repository contains the integration record and **engine binaries** under `bin/` (`rdw-cuda-sm120`, `rdw-cuda-sm89`, `rdw-sampled`). No model checkpoint is hosted here.

**This is the recommended runtime for RDW-Nitro R11.** It serves the model natively with
DFlash2 speculative decoding, PLE in host RAM, an INT8 KV cache, the vision encoder with Lens
projection updates, and the task-specialist banks loaded as selectable lanes. The 420.9 tok/s
measurement below used MTP drafting on quantized `native5/all.gguf`, not DFlash2.

## Stack

| Component | Detail |
|---|---|
| Request worker | Rust (revision `9b16cd6`) |
| Backend | Qwen4_fast IQ CUDA backend with RDW changes |
| Speculation | DFlash2 speculative decoding |
| KV cache | INT8 |
| Context | 262,144 positions, including an eight-token reserve |
| Front end | Strata HTTP front end, OpenAI-compatible `/v1/chat/completions` |
| Model IDs | former model ID plus `nitro` and `nitro-r11` |
| Vision | Local Qwen4 MoE vision implementation with Lens projection updates |
| Specialists | Adapter banks loaded as lanes; selection reported in `x-nitro-adapter` |

Deployment requires compatible model, tokenizer, IQ pack, n-gram and draft assets. See the model
card at [`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11) and the
specialist catalog at
[`RDWLabz/Nitro-Specialists-R11`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11).

## Download

```bash
hf download RDWLabz/RDW-Hybrid --local-dir RDW-Hybrid
```

`huggingface-cli download RDWLabz/RDW-Hybrid --local-dir RDW-Hybrid` does the same on older `huggingface_hub` releases.

The binaries are `bin/rdw-cuda-sm120`, `bin/rdw-cuda-sm89` and `bin/rdw-sampled`. This repository does not include engine source or install instructions.

## Measured performance

| Metric | Result | Conditions |
|---|---|---|
| Decode, single stream | **420.9 tok/s** | One RTX 5090 (32 GB), quantized `native5/all.gguf`, MTP `--spec 2`, serial queue, 256 completion tokens, median of three trials |
| Decode, warm run | 388.13 tok/s | Ten 256-token responses after warmup, 18 December 2026 |
| Context | 262,144 tokens | Including eight-token reserve; a 262,112-token synthetic prompt recovered three labels |

These are single-machine measurements that depend on the engine, quantization, speculative
decoding and selected adapters. They are not a standalone checkpoint guarantee.

**420.9 tok/s** is the peak median of three 256-token single-stream runs on one RTX 5090 (32 GB); the warm run was **388.13 tok/s** over ten 256-token responses (18 December 2026). The serving record for that measurement (`docs/serving.md`) is the quantized `native5/all.gguf` build with MTP drafting (`--spec 2`), the base MTP head, and the PLE table in host RAM. The engine has no continuous batching: it generates one request at a time in a serial queue. The BF16 safetensors checkpoint (3 shards), the R11 LoRA adapter and the DFlash2 draft head are public on [`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11). The quantized `native5` GGUF and NVFP4 builds are not public yet, so the 420.9 tok/s figure cannot be reproduced from the files that are public today. The BF16 checkpoint is not the artifact that was timed.

## Verified behaviour

- **Positions.** The API exposes 262,144 positions and one 262,112-token synthetic prompt recovered
  three labels.
- **Concurrency.** Concurrent clients are queued. Each of 4, 8 and 16 simultaneous responses
  matched its serial reference. The GPU processes one generation at a time; continuous batching
  remains open.
- **Endpoints.** Checked endpoints include chat completions, streaming, model discovery, Responses,
  Messages and token counting. Tests covered authentication failures, multi-turn chat and
  reproducible seeds. Compatibility outside the tested requests is unverified.
- **Vision.** MP4 input uses up to 16 sampled frames and omits audio. Two two-colour clips tested
  temporal order. In the production verification, the MP4 smoke check verified a non-empty answer
  and `fusion09` selection; it did not score temporal accuracy.
- **Production verification · 18 December 2026.** Nitro runs the RDW Hybrid worker on the RTX 5090
  with the former Strata model server stopped. The HTTP compatibility layer, tokenizer and Python
  environment remain dependencies. Authentication, model discovery, three concurrent requests,
  distinct adapter choices, a direct MP4 request and the 262,144-position configuration passed on
  the candidate and live endpoints.
- **Supervision.** The supervisor manages the Rust and compatibility processes together.
  Readiness returns HTTP 503 while the worker is offline.

## Limitations

- Continuous batching is not implemented; the GPU processes one generation at a time and
  concurrent clients are queued.
- Compatibility outside the tested requests is unverified.
- Vision sampling covers up to 16 MP4 frames and omits audio; temporal accuracy was not scored.
- This repository hosts the compiled engine binaries `bin/rdw-cuda-sm120`, `bin/rdw-cuda-sm89`
  and `bin/rdw-sampled`. The sm_120 and sm_89 names are the CUDA architectures those two builds target.
- Engine source code, model weights, adapter files and installation instructions are not distributed
  in this repository.

## Licence and attribution

**RDW Commercial License 1.0.** Copyright 2026 RDW Labz (rDW, LLC). Free for research and for organizations under USD 10,000,000 annual revenue; a paid commercial license is required above that threshold or for hosted / model-as-a-service use. Contact RDW, LLC at jmacluer@gmail.com. Full terms: [`LICENSE`](https://huggingface.co/RDWLabz/RDW-Hybrid/blob/main/LICENSE).

Upstream portions remain Apache-2.0 — see [`LICENSE-APACHE-2.0`](https://huggingface.co/RDWLabz/RDW-Hybrid/blob/main/LICENSE-APACHE-2.0) and [`NOTICE`](https://huggingface.co/RDWLabz/RDW-Hybrid/blob/main/NOTICE).

Keep the upstream engine licence, model notices and integration requirements attached to their
respective artifacts. Model lineage: `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (Apache-2.0) ←
`Qwen4-35B-A3B` (Apache-2.0); DFlash2 head `Qwen4-35B-A3B-Dflash2` (Apache-2.0); teacher
`DeepSeek-V4.1-Flash-1214` (MIT). Upstream notices are in [`NOTICE`](https://huggingface.co/RDWLabz/RDW-Hybrid/blob/main/NOTICE); Apache-2.0 text
in [`LICENSE-APACHE-2.0`](https://huggingface.co/RDWLabz/RDW-Hybrid/blob/main/LICENSE-APACHE-2.0).

GitHub record: https://github.com/RDW-Labz/rdw-nitro
