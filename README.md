# RDW-Nitro-35B-A3B

**RDW-Nitro-35B-A3B (R11)** is RDW Labz's fine-tune of
[Egzakta/Kvark-Sparkle-2.0-35B-A3B](https://huggingface.co/Egzakta/Kvark-Sparkle-2.0-35B-A3B)
(Apache-2.0) — a 35B-total / 3B-active sparse MoE Qwen4 model. The R11 checkpoint is the best
checkpoint of the RDW-Nitro line (`best_hf_final`).

This repository is the public record: the verified internal evaluation numbers, licence and
attribution, serving notes, and the artifact inventory. **Weights are not in this repository.**

## Model at a glance

| Property | Value |
|---|---|
| Base model | `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (Apache-2.0), itself derived from `Qwen4-35B-A3B` (Apache-2.0) |
| Architecture | `Qwen4MoeForConditionalGeneration` (`qwen4_moe`) |
| Layers | 40 — 30 Gated DeltaNet (`linear_attention`) + 10 indexed/full attention |
| Experts | 256 routed (8 active per token) + 1 shared, per layer |
| Hidden size | 2048 (attention: 16 heads, head_dim 256, 2 KV heads) |
| Vocab | 248,320 |
| Vision | 27-layer encoder, patch size 16 |
| PLE / n-gram embedding | 20.5B-parameter n-gram embedding table (layer 2), carried from the base model |
| Extra heads | Multi-Token Prediction (MTP); DFlash2 speculative draft head (`RDW-Nitro-35B-A3B-DFlash2`, Apache-2.0) |
| Context (served) | 262,144 tokens |
| Teacher (training data) | DeepSeek-V4.1-Flash-1214 (MIT) |
| Licence | Apache-2.0 (see `NOTICE` for upstream attribution) |

## What changed vs. the base

The RDW-Nitro R11 branch is a LoRA-based fine-tune (rank 64, alpha 128) of the base
model's language trunk on verifier-checked reasoning and tool traces produced for the RDW-Nitro
line, including traces generated with the DeepSeek-V4.1-Flash-1214 teacher. All other tensors —
experts, routers, vision encoder, MTP head, PLE table — are carried from the base model.
R11 training meta (from the exported checkpoint): 160 steps, 5,477 dataset sequences, 57,016,320
trainable parameters, final train loss 0.1464.

The line also ships five task specialists (LoRA adapters and a routed "specialist build"):
`switch`, `route`, `portable`, `cuad`, `company`.

## Evaluation record — all internal

**Every number below is from RDW Labz internal evaluations.** They are not from a public
leaderboard and must not be compared to or quoted as leaderboard results.

### R11 internal scoreboard (eval150 harness, retest 2026-12-22)

Same eval150 harness (150 items, same verifier, composite weights SWE .30, GPQA .25, AIME .20,
vision image .15, vision video .10), temp 0, on the live R11 serve on one RTX 5090.

| Task | Score |
|---|---|
| **Composite (weighted)** | **67.21%** |
| Unweighted | 99/150 (66.00%) |
| SWE | 85.0 |
| GPQA | 87.5 |
| AIME | 56.7 |
| Vision image | 40.0 |
| Vision video | 25.0 |

On the same harness, Qwen4-35B-A3B stock scores **67.50%** weighted and **99/150** unweighted —
a tie at this size. The story is speed and the specialists.

A routed system using the specialists ("Deepcheck" routed system, internal) scores **74.08%** on
the same harness against R11 at **67.21%**.

### Specialist evaluations (paired internal)

| Specialist | Result |
|---|---|
| switch | 99.29% |
| route | +58.7 points |
| portable | 97.62% |
| contracts / CUAD | +32.1 points |

### Serving measurements (internal, one RTX 5090 32 GB)

| Metric | Value |
|---|---|
| Decode, single stream | 420.9 tok/s |
| Context window | 262,144 tokens |

These are single-machine measurements on one consumer RTX 5090 with the RDW Strata native
engine (GGUF `all.gguf` + MTP speculation + PLE table in host RAM). See `docs/serving.md`.

## Licence and attribution

- RDW-Nitro-35B-A3B is a derivative of `Egzakta/Kvark-Sparkle-2.0-35B-A3B`, licensed
  Apache-2.0, which is a derivative of `Qwen4-35B-A3B` / `Qwen4-35B-A3B-FP8` by the Qwen Team,
  Alibaba Group, Apache-2.0.
- The DFlash2 speculative draft head is `Qwen4-35B-A3B-Dflash2` (Apache-2.0).
- Training traces were generated in part with `DeepSeek-V4.1-Flash-1214` (MIT).
- RDW Labz modifications, specialist adapters, engine records, docs and evaluation records are
  governed by the **RDW Commercial License 1.0** (`LICENSE`): free for research and for
  organizations under USD 10M annual revenue; a paid license is required above that or for
  hosted/model-as-a-service use. Upstream Apache-2.0 portions remain Apache-2.0
  (`LICENSE-APACHE-2.0`); full upstream notices are in `NOTICE`.

## Repository contents

| Path | What |
|---|---|
| `docs/scoreboard-r11.md` | R11 internal scoreboard (eval150) |
| `docs/serving.md` | How the model is served (engine flags, speed, context) |
| `model_cards/` | Hugging Face model cards prepared for release (BF16, GGUF, NVFP4, adapters) |
| `tools/create_hf_repos.py` | Creates the HF repos (private) and uploads cards only — no weights |

## Status

- 2026-12-19: public record staged; numbers superseded by the 2026-12-22 eval150 retest.
- 2026-12-22: this record updated with the verified eval150 retest figures and made public.
