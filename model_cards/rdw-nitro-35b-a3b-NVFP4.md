---
license: apache-2.0
language:
  - en
base_model: Egzakta/Kvark-Sparkle-2.0-35B-A3B
library_name: transformers
pipeline_tag: text-generation
tags:
  - nvfp4
  - qwen4
  - moe
  - 35b-a3b
  - rdw-nitro
  - nitro-r11
  - rtx-5090
---

# RDW-Nitro-35B-A3B-NVFP4 (R11)

NVFP4 export of **RDW-Nitro-35B-A3B** R11 for NVIDIA RTX 5090-class GPUs (Blackwell `sm_120`),
RDW Labz's fine-tune of
[`Egzakta/Kvark-Sparkle-2.0-35B-A3B`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.0-35B-A3B)
(Apache-2.0).

## Export

| Property | Value |
|---|---|
| Target | NVIDIA GeForce RTX 5090, `sm_120` |
| Routed experts | NVFP4 W4A4 (group 16) |
| Trunk attention | FP8 block-128 |
| Hyper-connections, vision encoder, MTP head | BF16 (strict) |
| PLE (20.5B n-gram embedding) | host DDR5 (pinned) |
| DFlash2 drafter | `RDW-Nitro-35B-A3B-DFlash2` |
| Estimated VRAM | 21.9 GB |
| Total size | 64,240,501,733 bytes (~59.83 GiB) |
| Licence | Apache-2.0 (see note below) |

## Evaluation — internal

**All figures are RDW Labz internal evaluations, not public-leaderboard results.**

- R11 internal scoreboard (N=150 harness, greedy): **67.42%** overall — SWE 87.5, GPQA 90,
  AIME 33.3, vimg 60, vvid 30.
- Deepcheck routed system (internal): **74.08%** vs. R11 greedy **67.42%**.
- suite5 (750-item internal mixed suite, specialist build vs. base): **0.8636 vs. 0.4158**;
  switch 0.996, route 0.900, portable 0.946, cuad 0.612, company 0.286.
- Paired specialist evaluations (internal): switch 99.29% vs. base 19.11%; portable 97.62%;
  route +58.7 points; CUAD F1 gains.

## Serving

Measured on one RTX 5090 (32 GB): ~373 tok/s single-stream decode, ~383 tok/s aggregate
concurrent, prefill ~11k tok/s, 262,144-token context, needle recall exact at ~110k tokens.

## Licence note

Apache-2.0 as a derivative of `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (Apache-2.0) ←
`Qwen4-35B-A3B` (Apache-2.0). The build directory on disk also carries an RDW proprietary
notice (`RDW_COMMERCIAL_LICENSE.md`, `THIRD_PARTY_NOTICES.md`) from the export pipeline; that
notice is not consistent with Apache-2.0 publication and must be resolved before release.

## Release status

Files staged, not yet uploaded (2026-12-19). Remove this section when published.
