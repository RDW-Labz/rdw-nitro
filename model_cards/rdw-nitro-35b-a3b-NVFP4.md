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

- R11 internal scoreboard (eval150 harness, retest 2026-12-22): **67.21%** weighted composite —
  SWE 85.0, GPQA 87.5, AIME 56.7, vision image 40.0, vision video 25.0; 99/150 unweighted.
- Qwen4-35B-A3B stock, same harness: 67.50% weighted, 99/150 — a tie at this size.
- Routed system (internal, same harness): **74.08%**.
- Specialists (paired internal evaluations): switch 99.29%, route +58.7 points, portable 97.62%,
  contracts/CUAD +32.1 points.

## Serving

Measured on one RTX 5090 (32 GB) with the R11 GGUF serve: **420.9 tok/s single-stream**,
262,144-token context.

## Licence note

Apache-2.0 as a derivative of `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (Apache-2.0) ←
`Qwen4-35B-A3B` (Apache-2.0). The build directory on disk also carries an RDW proprietary
notice (`RDW_COMMERCIAL_LICENSE.md`, `THIRD_PARTY_NOTICES.md`) from the export pipeline; that
notice is not consistent with Apache-2.0 publication and must be resolved before release.

## Release status

Staged, not published (2026-12-22). Not part of this release.
