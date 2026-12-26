# RDW-Nitro-35B-A3B

![RDW-Nitro 35B-A3B R11](docs/assets/banner-nitro.gif)

[![licence](https://img.shields.io/badge/licence-RDW%20Commercial%201.0-3fb950?style=flat-square)](LICENSE)
[![params](https://img.shields.io/badge/params-35B%20total%20%C2%B7%203B%20active-58a6ff?style=flat-square)](#model-at-a-glance)
[![decode](https://img.shields.io/badge/decode-420.9%20tok%2Fs-3fb950?style=flat-square)](#serving-measurements-internal-one-rtx-5090-32-gb)
[![MATH-500](https://img.shields.io/badge/MATH--500-97.6%25-3fb950?style=flat-square)](#public-benchmark-results-full-sets)
[![HumanEval](https://img.shields.io/badge/HumanEval-93.9%25-3fb950?style=flat-square)](#public-benchmark-results-full-sets)
[![GPQA-D greedy](https://img.shields.io/badge/GPQA--D-71.2%25%20greedy%20%C2%B7%2081.3%25%20maj%408-58a6ff?style=flat-square)](#public-benchmark-results-full-sets)
[![MMLU-Pro](https://img.shields.io/badge/MMLU--Pro-81.2%25-3fb950?style=flat-square)](#public-benchmark-results-full-sets)
[![context](https://img.shields.io/badge/context-262%2C144-8b949e?style=flat-square)](#model-at-a-glance)
[![upstream](https://img.shields.io/badge/upstream-Apache--2.0-6e7781?style=flat-square)](LICENSE-APACHE-2.0)

**RDW-Nitro-35B-A3B (R11)** is RDW Labz's fine-tune of
[Egzakta/Kvark-Sparkle-2.0-35B-A3B](https://huggingface.co/Egzakta/Kvark-Sparkle-2.0-35B-A3B)
(Apache-2.0) — a 35B-total / 3B-active sparse MoE Qwen4 model. The R11 checkpoint is the best
checkpoint of the RDW-Nitro line (`best_hf_final`).

This repository is the public record: the evaluation numbers, licence and attribution, serving notes,
and the artifact inventory. **Weights are not in this GitHub repository.** They are on Hugging Face:

- [`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11): R11 BF16 checkpoint (3 shards), R11 LoRA adapter (`adapter_r11/`), DFlash2 draft head (`dflash2/`), [GGUF builds](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/gguf) and [NVFP4 build](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/nvfp4)
- [`RDWLabz/Nitro-Specialists-R11`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11): 19 specialist LoRA adapters under `adapters/`
- [`RDWLabz/RDW-Hybrid`](https://huggingface.co/RDWLabz/RDW-Hybrid): compiled engine binaries under `bin/`

## Quickstart

```bash
pip install -U huggingface_hub transformers peft
hf download RDWLabz/Nitro-35B-A3B-R11 --local-dir Nitro-35B-A3B-R11
hf download RDWLabz/Nitro-Specialists-R11 --local-dir Nitro-Specialists-R11
hf download RDWLabz/RDW-Hybrid --local-dir RDW-Hybrid
```

On older `huggingface_hub` releases, the same downloads are:

```bash
huggingface-cli download RDWLabz/Nitro-35B-A3B-R11 --local-dir Nitro-35B-A3B-R11
huggingface-cli download RDWLabz/Nitro-Specialists-R11 --local-dir Nitro-Specialists-R11
huggingface-cli download RDWLabz/RDW-Hybrid --local-dir RDW-Hybrid
```

The three BF16 shards (`model-00001-of-00003.safetensors` … `model-00003-of-00003.safetensors`) are the merged R11 checkpoint.
`adapter_r11/` is the R11 LoRA for the base model `Egzakta/Kvark-Sparkle-2.0-35B-A3B`; do not apply it on top of the merged checkpoint.
`dflash2/` is the DFlash2 speculative draft head.
`Nitro-Specialists-R11` stores 19 specialist adapters under `adapters/`.
`RDW-Hybrid` stores `bin/rdw-cuda-sm120`, `bin/rdw-cuda-sm89` and `bin/rdw-sampled`.

```python
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel

repo = "RDWLabz/Nitro-35B-A3B-R11"
processor = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    repo, trust_remote_code=True, dtype="bfloat16", device_map="auto"
)

# R11 LoRA on the base model, not on the merged checkpoint:
base = AutoModelForImageTextToText.from_pretrained(
    "Egzakta/Kvark-Sparkle-2.0-35B-A3B", trust_remote_code=True, dtype="bfloat16", device_map="auto"
)
r11 = PeftModel.from_pretrained(base, repo, subfolder="adapter_r11")
```

These snippets load the reference weights. They are not the serving path behind the speed figure.
Loading `qwen4_moe` needs a transformers build that supports this architecture, plus the custom
tokenizer and processor files on the Hugging Face checkpoint.


## Public benchmark results (full sets)

Run 2026-12-24/25 on the RDW Hybrid / rdwqwen4 production serve (5090; MMLU-Pro thinking-on split
across the 5090 and the 4090 replica; MMMU on the 4090 replica)
using EleutherAI lm-evaluation-harness 0.4.13 (LiveCodeBench uses the official `lcb_runner`), temperature 0, single greedy run unless stated. No
subsets or re-sampling. These are internal runs, not official leaderboard submissions. The engine
auto-routes each request and reports the lane in the `x-nitro-adapter` header; the **Lane** column
records what the reported score actually ran on.

![public benchmarks](docs/assets/public-benchmarks.gif)

The chart plots GPQA Diamond as majority@8 (81.3%). The table headlines the greedy single-sample
score, **71.21%** (141/198), and also reports majority@8 **81.31%** (161/198) and avg@8 71.65%.

| Benchmark | Full set | Score | Lane | Setting |
|---|---:|---:|---|---|
| MATH-500 | 500 | **97.60%** (math_verify) | `all` specialist bank | reasoning high |
| GSM8K | 1,319 | **96.97%** (strict match) | `r11` base (no specialist) | reasoning high |
| HumanEval | 164 | **93.90%** pass@1 (instruct, code executed) | `python09` specialist | thinking off |
| IFEval | 541 | **80.22%** prompt-strict / **86.21%** inst-strict | `r11` base (no specialist) | thinking off |
| GPQA Diamond | 198 | **71.21%** greedy, single sample (141/198) | `r11` base (no specialist) | reasoning xhigh, temp 0 |
| GPQA Diamond | 198 | 81.31% majority@8 (161/198); avg@8 71.65% | `r11` base (no specialist) | reasoning xhigh, temp 0.7, top_p 0.95 |
| MMLU-Pro | 12,032 | **81.20%** (custom-extract, 9,770/12,032) | `r11` base (no specialist) | reasoning high (thinking on) |
| MBPP | 500 | **80.20%** pass@1 (instruct, code executed) | `python09` specialist | thinking off |
| LiveCodeBench v5 | 880 | **57.50%** pass@1 (506/880) | auto-routed `python09` mix (`r11` base also 57.50%) | thinking off, temp 0 |
| AIME 2024 | 30 | **70.00%** | `r11` base (no specialist) | reasoning high |
| MMLU-Pro | 12,032 | 66.16% (custom-extract) | `r11` base (no specialist) | thinking off |
| AIME 2025 | 30 | **63.33%** | `r11` base (no specialist) | reasoning high |
| MMMU validation | 900 | **62.44%** | `detail09` + `lens09` vision specialist | thinking off |

### Specialist vs base control

The same benchmarks were run with the base control lane forced (`X-RDW-Specialist: r11`) where a
specialist lane was involved, so the specialist contribution is visible rather than assumed:

| Benchmark | Base `r11` (no specialist) | Specialist lane | Specialist delta |
|---|---:|---:|---:|
| MATH-500 | 95.60% | `all` bank 97.60% | **+2.00** |
| GSM8K | 96.97% | auto 96.36% | −0.61 (base better) |
| HumanEval | 93.29% | `python09` 93.90% | **+0.61** |
| MBPP | 79.60% | `python09` 80.20% | **+0.60** |
| AIME 2024 | 70.00% | `all` bank 63.33% | −6.67 (base better) |
| AIME 2025 | 63.33% | `all` bank 46.67% | −16.66 (base better) |
| GPQA Diamond (greedy xhigh) | 71.21% | forced `all` 75.25% | **+4.04** |
| MMLU-Pro | 66.16% thinking off / 81.20% thinking on | not run with a specialist lane | — |
| IFEval | 80.22 / 86.21% | not run with a specialist lane | — |
| LiveCodeBench v5 | 57.50% | auto `python09` mix 57.50% | 0.00 (same total, different difficulty mix) |
| MMMU | — | `detail09` + `lens09` 62.44% | vision requires the lens |

Specialist lanes are not uniformly better: they help MATH-500, code, and GPQA greedy, while the
base control wins on GSM8K and AIME. Where a specialist lane scored higher, the table above reports
that lane and names it; both sides are disclosed here. The auto-router also chooses per prompt, so a single run can mix lanes.

Method notes: reasoning high = `reasoning_effort=high` + `enable_thinking=true`; thinking off =
`enable_thinking=false`. GPQA Diamond uses the public `losercheers/gpqa_diamond` mirror (198 items,
same fields) because `Idavidrein/gpqa` is gated. The headline is greedy xhigh **71.21%** (141/198)
at temperature 0. Majority vote over 8 samples at temperature 0.7 / top_p 0.95 is **81.31%**
(161/198); avg@8 is 71.65%. Those sampled runs used a prompt that asks for the final line "The answer
is (X)". The lm-eval CoT prompt with flexible-extract scored 62.12% (strict 0.0 because answers did
not use the harness phrase).
AIME averages over each year's 30 problems; MATH-500 uses `math_verify`; IFEval reports prompt-level
and instruction-level strict. MMLU-Pro is the full 12,032-item test set (lm-eval `mmlu_pro`,
custom-extract exact match): **81.20%** (9,770/12,032; 80.86% macro over the 14 subjects) with
reasoning high / thinking on, split across the 5090 (10 subjects, 8,157 items) and the 4090 replica
(4 subjects, 3,875 items), and 66.16% thinking off. MMMU validation is all 900 items across 30 subjects
(lm-eval prompt/eval utils, vision attached); it ran on the 4090 replica (sm_89 build) while the
5090 was free. LiveCodeBench release_v5 (official `lcb_runner`, `--scenario codegeneration`, 880
problems, n=1, temperature 0, max_tokens 2048, `enable_thinking=false`) scored **57.50%** pass@1
(506/880) on both auto-routed `python09` (4090 replica: easy 253/279 = 90.68%, medium 196/331 =
59.21%, hard 57/270 = 21.11%) and forced `r11` base (5090: easy 251/279 = 89.96%, medium 203/331 =
61.33%, hard 52/270 = 19.26%) — identical total, slightly different difficulty mix. Harness and raw JSON: `tools/eval_public_bench.py` and
`docs/public-benchmarks-2026-12-24.md` in the [GitHub record](https://github.com/RDW-Labz/rdw-nitro).

## Benchmark coverage

Completed full public suites: GPQA Diamond, AIME 2024, AIME 2025, MATH-500, GSM8K, HumanEval, MBPP,
IFEval, MMLU-Pro (12,032), MMMU validation (900), and LiveCodeBench release_v5 (880). On the suites that overlap with the stock
Qwen4-35B-A3B card, Nitro is at or above the stock model on MATH-500, GSM8K, HumanEval, IFEval and
AIME 2025, and below it on AIME 2024 and GPQA majority-vote comparison; MMLU-Pro was run both
thinking off (66.16%) and thinking on (81.20%). Not yet run: SWE-bench Verified, Terminal-Bench, HLE and the
Artificial Analysis Intelligence Index — the agentic and composite suites frontier model cards lead
with. Those gaps are the next runs, not hidden numbers.

## Results at a glance

| What | Result | Measurement |
|---|---|---|
| Live Hybrid replay | **87.76 / 100** weighted by example (75.81 lane average) | 450-case internal replay, 18 Dec 2026 |
| Peer scorecard | **91.11 / 100** equal-domain composite, 81/90 correct | 90-case three-domain comparison, 18 Dec 2026 |
| eval150 | **67.21%** weighted, **99/150** | Internal harness, 22 Dec 2026; stock Qwen4-35B-A3B 67.50%, 99/150 |
| Specialist-routed system | **74.08%** vs 67.21% R11 greedy | Same eval150 harness |
| bench2 screen | **27/28** semantic category-routed; 25/28 default | Internal 28-task screen, 24 Dec 2026 |
| Decode speed | **420.9 tok/s** single-stream (388.13 tok/s warm) | One RTX 5090 (32 GB), quantized `native5/all.gguf` (public as [`gguf/all.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/all.gguf)), serial queue, 262,144-token context |

All figures are RDW Labz internal measurements, not public-leaderboard results.

![bench2 screen](docs/assets/bench2-results.gif)

**Recommended runtime:** the RDW Strata native Rust engine (`rdwqwen4`, RDW Hybrid stack) with the vision encoder and task-specialist banks loaded. See
[RDWLabz/RDW-Hybrid](https://huggingface.co/RDWLabz/RDW-Hybrid) and
[RDWLabz/Nitro-Specialists-R11](https://huggingface.co/RDWLabz/Nitro-Specialists-R11).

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
| Licence | RDW Commercial License 1.0 (upstream portions Apache-2.0; see `LICENSE`, `LICENSE-APACHE-2.0`, `NOTICE`) |

## What changed vs. the base

The RDW-Nitro R11 branch is a LoRA-based fine-tune (rank 64, alpha 128) of the base
model's language trunk on verifier-checked reasoning and tool traces produced for the RDW-Nitro
line, including traces generated with the DeepSeek-V4.1-Flash-1214 teacher. All other tensors —
experts, routers, vision encoder, MTP head, PLE table — are carried from the base model.
R11 training meta (from the exported checkpoint): 160 steps, 5,477 dataset sequences, 57,016,320
trainable parameters, final train loss 0.1464.

The live specialist repository hosts 19 LoRA adapters under `adapters/`, including the original
text lanes `switch`, `route`, `portable`, `cuad` and `company`, plus later code, reasoning and
vision lanes. See [`RDWLabz/Nitro-Specialists-R11`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11).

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

The 74.08% routed figure is an internal eval150 result for a system that uses the specialist adapters and a router. It is not the base R11 checkpoint, and it is not a broad win over the teacher model. An internal review of this harness found the gain came largely from AIME math (10/30 to 20/30), scored with 5 thinking samples on reused items. On the 90-case peer scorecard, DeepSeek-V4.1-Flash-1214 scores 93.89 against Nitro R11 Hybrid at 91.11. On a separate 300-item knowledge test, DeepSeek recorded 66 fully correct responses versus 49 for Nitro.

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
| Decode, single stream | 420.9 tok/s (peak median of three 256-token runs) |
| Decode, warm run | 388.13 tok/s (ten 256-token responses after warmup, 18 December 2026) |
| Context window | 262,144 tokens |

**420.9 tok/s** is the peak median of three 256-token single-stream runs on one RTX 5090 (32 GB); the warm run was **388.13 tok/s** over ten 256-token responses (18 December 2026). The serving record for that measurement (`docs/serving.md`) is the quantized `native5/all.gguf` build with MTP drafting (`--spec 2`), the base MTP head, and the PLE table in host RAM. The engine has no continuous batching: it generates one request at a time in a serial queue. The BF16 safetensors checkpoint (3 shards), the R11 LoRA adapter and the DFlash2 draft head are public on [`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11). The quantized [GGUF builds](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/gguf) and [NVFP4 build](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/nvfp4) are public on the same model repository. The timed `native5/all.gguf` build is public as [`gguf/all.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/all.gguf), which matches the SHA-256 recorded for `native5/all.gguf` in [`gguf/SHA256SUMS`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/SHA256SUMS). Reproducing the 420.9 tok/s figure also requires the RDW Strata engine and the base-model companion files. The BF16 checkpoint is not the artifact that was timed. See `docs/serving.md`.

## Quantized builds

The GGUF and NVFP4 builds are public. Download only the build you need:

```bash
# The timed GGUF build and the GGUF checksum file
hf download RDWLabz/Nitro-35B-A3B-R11 gguf/all.gguf gguf/SHA256SUMS --local-dir Nitro-35B-A3B-R11

# The NVFP4 build
hf download RDWLabz/Nitro-35B-A3B-R11 --include "nvfp4/*" --local-dir Nitro-35B-A3B-R11
```

### GGUF

| File | Contents |
|---|---|
| [`gguf/all.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/all.gguf) | R11 GGUF (`native5` layout), the R11 weights used for the 420.9 tok/s measurement |
| [`gguf/special.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/special.gguf) | Specialist-routed build GGUF |
| [`gguf/Nitro-Strata-R11.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/Nitro-Strata-R11.gguf) | Single-GGUF R11 export |
| [`gguf/SHA256SUMS`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/SHA256SUMS) | SHA-256 checksums for the three GGUF files |

Each GGUF file is 16,728,177,792 bytes. In `gguf/SHA256SUMS`, the checksum for `gguf/all.gguf` is listed under the original name `native5/all.gguf`; compare that checksum against the downloaded `gguf/all.gguf`. The recommended runtime for these files is the RDW Strata native Rust engine described above.

### NVFP4

[`nvfp4`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/nvfp4) contains the mixed-precision NVFP4/FP8 build in compressed-tensors format: three shards, `nvfp4/model-00001-of-00003.safetensors` … `nvfp4/model-00003-of-00003.safetensors`, with its index, configuration, tokenizer files and [`nvfp4/SHA256SUMS`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/nvfp4/SHA256SUMS). The routed experts use NVFP4 and trunk attention uses FP8, as recorded in [`nvfp4/rtx5090_basalt_pack_manifest.json`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/nvfp4/rtx5090_basalt_pack_manifest.json).

Two Linux launch scripts for the RTX 5090 are included:

- [`nvfp4/serve_rtx5090_sglang.sh`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/nvfp4/serve_rtx5090_sglang.sh): SGLang with DFlash2 speculative decoding.
- [`nvfp4/serve_rtx5090_vllm.sh`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/nvfp4/serve_rtx5090_vllm.sh): vLLM with built-in BF16 MTP decoding.

Both scripts expect the NVFP4 model at `RDW-Nitro-35B-A3B-5090-NVFP4`, relative to the working directory, and the SGLang script also expects the DFlash2 draft head at `RDW-Nitro-35B-A3B-DFlash2`. Map those names to the downloaded folders before running a script:

```bash
hf download RDWLabz/Nitro-35B-A3B-R11 --include "nvfp4/*" "dflash2/*" --local-dir Nitro-35B-A3B-R11
ln -s Nitro-35B-A3B-R11/nvfp4 RDW-Nitro-35B-A3B-5090-NVFP4
ln -s Nitro-35B-A3B-R11/dflash2 RDW-Nitro-35B-A3B-DFlash2

# Choose one:
bash Nitro-35B-A3B-R11/nvfp4/serve_rtx5090_sglang.sh
# bash Nitro-35B-A3B-R11/nvfp4/serve_rtx5090_vllm.sh
```

The 420.9 tok/s figure was measured on the GGUF build, not on the NVFP4 build.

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
| `model_cards/` | Earlier staging cards for BF16, GGUF, NVFP4 and adapters; those staging repos are not the live public uploads |
| `tools/publish_hf_cards.py` | Pushes model cards + licence files to the live HF repos |
| `tools/create_hf_repos.py` | Creates HF repos (private) and uploads cards only — no weights |
| `model_cards/hf/` | Live HF cards for Nitro-35B-A3B-R11, Nitro-Specialists-R11, RDW-Hybrid |

## Status

- 2026-12-19: public record staged; numbers superseded by the 2026-12-22 eval150 retest.
- 2026-12-22: this record updated with the verified eval150 retest figures and made public.
- 2026-12-24: BF16 checkpoint, R11 LoRA, DFlash2 draft head, 19 specialist adapters and engine binaries uploaded to the three public Hugging Face repos.
- 2026-12-24: launch pass. GPQA Diamond now leads with the greedy single-sample score, speed is tied to the quantized `native5` GGUF build, and the specialist and Hybrid cards describe the files they host.
- 2026-12-25: full LiveCodeBench v5 result published: **57.50%** pass@1 (506/880).
- 2026-12-26: documentation updated for the public [GGUF builds](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/gguf) and [NVFP4 build](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/nvfp4) on [`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11).
