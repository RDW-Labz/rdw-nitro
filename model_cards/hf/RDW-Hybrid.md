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

Public runtime repository for the **RDW Strata native Rust engine** (`rdwqwen4`, RDW Hybrid
stack), tested with RDW-Nitro-35B-A3B R11 on RTX 5090 (sm_120) and RTX 4090 (sm_89). This repository hosts the
**prefix-cache-v2 engine binaries** under `bin/` (`rdw-cuda-sm120`, `rdw-cuda-sm89`, `rdw-sampled`, with
`bin/SHA256SUMS`), the **standalone OpenAI-compatible HTTP server and public router** under `server/`, and
ready-to-run `setup_stack.py`, `run_stack.py`, and `smoke_test.py` for the 3-repo stack. Model weights live in
[`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11) and native specialist banks in
[`RDWLabz/Nitro-Specialists-R11`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11) — run all three together.

**This is the recommended runtime for RDW-Nitro R11.** It serves the model natively with
DFlash2 speculative decoding, PLE in host RAM, an INT8 KV cache, the vision encoder with Lens
projection updates, and the task-specialist banks loaded as selectable lanes. The 420.9 tok/s
measurement below used MTP drafting on quantized `native5/all.gguf`, not DFlash2.

## Recommended: run all 3 Nitro repos together (RDW-Hybrid full stack)

Run all three Nitro Hugging Face repos together on the **RDW-Hybrid native engine**. Each repo owns one layer of the stack:

| Repo | Role in the 3-repo stack | What it provides |
|---|---|---|
| [`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11) | Model & tokenizer | Nitro tokenizer and config, BF16 R11 checkpoint, R11 LoRA (`adapter_r11/`), DFlash2 head, GGUF and NVFP4 builds |
| [`RDWLabz/Nitro-Specialists-R11`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11) | Specialist banks | PEFT LoRA adapters under `adapters/` (incl. promoted `cuwarm1`) plus prebuilt native engine banks under `native_banks/` (`base`, `all`, `python09`, `cuwarm1`, `portable`, etc.) |
| [`RDWLabz/RDW-Hybrid`](https://huggingface.co/RDWLabz/RDW-Hybrid) | Engine & server | Prefix-cache-v2 binaries under `bin/` (`rdw-cuda-sm120` for RTX 5090, `rdw-cuda-sm89` for RTX 4090, `rdw-sampled`), standalone OpenAI server and public router under `server/`, plus `setup_stack.py`, `run_stack.py` and `smoke_test.py` |

### One-command setup + launch

Requirements: Linux x86_64, **RTX 5090 (sm_120)** or **RTX 4090 (sm_89)**, **≥ 48 GB system RAM** (PLE n-gram table lives in host RAM), and **CUDA 13 cuBLAS** (`libcublas.so.13` and `libcublasLt.so.13`).

`setup_stack.py` downloads all three Nitro repos and links them into one `runtime/` directory. It also fetches the public upstream base IQ pack (`.q4iq` trunk, PLE table, DFlash2 pack) from `chenwainuo/Qwen4-35B-A3B-qwen4_fast` (~27.4 GB, SHA-256 verified) and uses Nitro's tokenizer from `Nitro-35B-A3B-R11` (~3.7 GB native bank pack from `Nitro-Specialists-R11` + binaries/scripts from `RDW-Hybrid`).

```bash
pip install -U "huggingface_hub>=0.30" jinja2 tokenizers numpy

# Fetch setup_stack.py from the RDW-Hybrid repo, then download and assemble all 3 Nitro repos
hf download RDWLabz/RDW-Hybrid setup_stack.py --local-dir ./nitro-setup
python3 ./nitro-setup/setup_stack.py --dir ./nitro-full-stack

# Start RDW-Hybrid + public specialist router on http://127.0.0.1:8000/v1
python3 ./nitro-full-stack/RDW-Hybrid/run_stack.py --port 8000
```

Verify in another terminal (checks `/health`, auto-routing, explicit `cuwarm1` selection, public allowlist enforcement, prefix-cache hits, and SSE streaming):

```bash
python3 ./nitro-full-stack/RDW-Hybrid/smoke_test.py --base-url http://127.0.0.1:8000

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nitro","chat_template_kwargs":{"enable_thinking":false},"max_tokens":256,"messages":[{"role":"user","content":"Write a Python function that reverses a linked list."}]}'
```

To use a specific bank, pass `"specialist": "cuwarm1"` (or `"python09"`, `"all"`, `"r11"`, ...) in the request body or header `X-RDW-Specialist: cuwarm1`. The response header `X-Nitro-Adapter` and field `nitro_specialist` report the bank that actually served the request. The public router auto-routes code/SWE to `python09` (pinned per trajectory so the prefix cache stays warm), contracts to `cuwarm1`, GPQA/high-effort math/tools to `all`, and AIME/general chat to base `r11`. **Private organization-specific adapters are not in the public router or `native_banks/` pack.**

**Prefer manual downloads of all three repos?** The three commands below download all three local trees side by side (note that `hf download` of `Nitro-35B-A3B-R11` defaults to the full 105 GB BF16 checkpoint; add `--include` patterns if you only want GGUF or tokenizer files):

```bash
hf download RDWLabz/Nitro-35B-A3B-R11 --local-dir Nitro-35B-A3B-R11
hf download RDWLabz/Nitro-Specialists-R11 --local-dir Nitro-Specialists-R11
hf download RDWLabz/RDW-Hybrid --local-dir RDW-Hybrid
```

**Verification status of the standalone stack (26 Dec 2026):** `rdw-cuda-sm120` in `bin/` is byte-identical (SHA-256 `b2b0245d…`) to the live prefix-cache-v2 binary running in production. The env-configurable `rdw-sampled` was built from that exact Rust source (an unpatched build reproduced production SHA-256 `b7018db1…` byte-for-byte before applying the path-override patch). Prompt rendering and tokenization with public `tokenizer.json` + the bundled `chat_template.jinja` matched production Strata token IDs on 24/24 test prompts with 0 mismatches, and the full HTTP server + `run_stack.py` + `smoke_test.py` passed end-to-end integration tests against a protocol-mock worker (GPU inference on a separate real-card smoke is scheduled after the active SWE-bench GPU reservation finishes).

---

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

The binaries are `bin/rdw-cuda-sm120` (sm_120 / RTX 5090, prefix-cache v2 — SHA-256 `b2b0245d0de3827c60745c996c9c03de9cdc059fc7934d10c87f4add8ce9aca2`, byte-identical to the live production binary), `bin/rdw-cuda-sm89` (sm_89 / RTX 4090, compiled from the same v2 CUDA source) and `bin/rdw-sampled` (prefix-cache v2 with env-overridable paths: `NITRO_TOKENIZER_DIR`, `NITRO_MODELS_DIR`, `RDW_CUDA_BIN`, `NITRO_MAX_SEQ`, `NITRO_VRAM_RESERVE_MB`). Checksums are in `bin/SHA256SUMS` (`cd RDW-Hybrid/bin && sha256sum -c SHA256SUMS`). The OpenAI server (`server/serve_openai.py`), public router (`server/routing_public.py`, `server/release_routes_public.json`), bank builder (`server/build_bank.py`), `chat_template.jinja` and `layout.json` are in `server/` with their own `server/SHA256SUMS`.

The model weights are public on [`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11):

- [GGUF builds](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/gguf): [`gguf/all.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/all.gguf), [`gguf/special.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/special.gguf), [`gguf/Nitro-Strata-R11.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/Nitro-Strata-R11.gguf) and [`gguf/SHA256SUMS`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/SHA256SUMS).
- [NVFP4 build](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/nvfp4): three shards with configuration, tokenizer files, checksums and RTX 5090 serving scripts for SGLang and vLLM.

```bash
# The timed GGUF build and the GGUF checksum file
hf download RDWLabz/Nitro-35B-A3B-R11 gguf/all.gguf gguf/SHA256SUMS --local-dir Nitro-35B-A3B-R11

# The NVFP4 build
hf download RDWLabz/Nitro-35B-A3B-R11 --include "nvfp4/*" --local-dir Nitro-35B-A3B-R11
```

`gguf/SHA256SUMS` lists clean `gguf/`-relative filenames (fixed 26 Dec 2026 — run `cd Nitro-35B-A3B-R11/gguf && sha256sum -c SHA256SUMS`). `gguf/special.gguf` is the `python09` code-specialist-patched GGUF. Note the hosted GGUFs omit the 11.52 GB PLE tensor, so llama.cpp b13712 needs an external `--ple` shard and `-ot per_layer_token_embd=CPU`. For NVFP4 serving and the local folder mapping required by its launch scripts, see [Quantized builds](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11#quantized-builds) on the model card.

## Measured performance

| Metric | Result | Conditions |
|---|---|---|
| Decode, single stream | **420.9 tok/s** | One RTX 5090 (32 GB), quantized `native5/all.gguf` (public as [`gguf/all.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/all.gguf)), MTP `--spec 2`, serial queue, 256 completion tokens, median of three trials |
| Decode, warm run | 388.13 tok/s | Ten 256-token responses after warmup, 18 December 2026 |
| Context | 262,144 tokens | Including eight-token reserve; a 262,112-token synthetic prompt recovered three labels |

These are single-machine measurements that depend on the engine, quantization, speculative
decoding and selected adapters. They are not a standalone checkpoint guarantee.

**420.9 tok/s** is the peak median of three 256-token single-stream runs on one RTX 5090 (32 GB); the warm run was **388.13 tok/s** over ten 256-token responses (18 December 2026). The serving record for that measurement (`docs/serving.md`) is the quantized `native5/all.gguf` build with MTP drafting (`--spec 2`), the base MTP head, and the PLE table in host RAM. The engine has no continuous batching: it generates one request at a time in a serial queue. The BF16 safetensors checkpoint (3 shards), the R11 LoRA adapter and the DFlash2 draft head are public on [`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11). The quantized [GGUF builds](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/gguf) and [NVFP4 build](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/nvfp4) are public on the same model repository. The timed `native5/all.gguf` build is public as [`gguf/all.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/all.gguf), which matches the SHA-256 recorded for `native5/all.gguf` in [`gguf/SHA256SUMS`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/SHA256SUMS). Reproducing the 420.9 tok/s figure also requires the RDW Strata engine and the base-model companion files. The BF16 checkpoint is not the artifact that was timed. The 420.9 tok/s figure was measured on the GGUF build, not on the NVFP4 build.

### Verified engine & stack upgrade benchmarks (2026-12-26)

![RDW-Hybrid upgrade benchmarks](https://huggingface.co/RDWLabz/RDW-Hybrid/resolve/main/assets/upgrade-benchmarks-2026-12-26.png)

All figures below are internal RDW Labz measurements recomputed from saved raw runs, not leaderboard submissions. Raw JSON and SHA-256 checksums are in GitHub [`docs/benchmarks-2026-12-26/`](https://github.com/RDW-Labz/rdw-nitro/tree/main/docs/benchmarks-2026-12-26).

| Upgrade area | Baseline (before) | Upgraded (now public) | Measured gain / gate |
|---|---:|---:|---|
| **Prefix cache v2 — warm TTFT** (`rdw-cuda` v2, now in `RDW-Hybrid/bin/`) | cache off, median warm TTFT 0.5212 s | cache on, median warm TTFT 0.2303 s | **3.69× median paired per-turn warm-TTFT speedup** (18 warm turns); **34/34 exact greedy token parity** |
| **Public router — SWE lane stability** (replay of 60 real SWE trajectories, 4,122 turn contexts) | pre-upgrade `router14.py`: **37/60** trajectories flip lanes; **2,036/4,122 (49.4%)** turns spill to `r11` | public router: **0/60** lane flips; **4,122/4,122 (100%)** turns on `python09` | 0 mid-trajectory lane flips; bank-keyed prefix cache stays on one bank |
| **Contract specialist `cuwarm1`** (warm-start LoRA r=32, alpha=64 from `cuad`) | `cuad`: **63.653% F1 / 46.058% EM** | `cuwarm1`: **67.733% F1 / 52.006% EM** | **+4.079 F1** (95% family-bootstrap CI **[+2.377, +5.836]**; 94W / 70L / 559T over 723 items, 55 families; 723/723 `X-Nitro-Adapter` headers verified per arm) |
| **Code specialist `pywarm1` candidate (not promoted)** | `python09`: **85.0%** (34/40) | `pywarm1`: **85.0%** (34/40) | 0.0 pp delta (1W / 1L / 38T) — strict gate **kept `python09`**; rejected from-scratch variants also not shipped as promoted banks |
| **Native engine exclusive throughput (RTX 5090)** | stock `UD-Q4_K_M` on llama.cpp `b13712` (with external `--ple` shard on CPU): **216.22 tok/s** wall median | RDW-Hybrid native: **380.03 tok/s** non-stream wall median, **401.76 tok/s** stream decode after TTFT | Stack-vs-stack on one 5090 (~1.8× wall); MTP `--spec 2` historical peak **420.9 tok/s**. External 820 tok/s single-stream claim **not** matched |
| **GPQA Diamond: base vs forced `all` (maj@8 control)** | `r11` base greedy **71.21%** / maj@8 **81.31%** | forced `all` greedy **75.25%** (149/198) / maj@8 **80.30%** | Greedy improves **+4.04 pp**, majority vote slightly lower (−1.01 pp) — base `r11` maj@8 remains the headline majority-vote row above |

**SWE-bench Verified (official Docker grading):** SWE-bench Verified (all 500 official `SWE-bench/SWE-bench_Verified` test IDs, dataset order SHA-256 `0821947fc741ed1c…`) scored **55.40% (277/500 resolved)** on the official `swebench` 5.0.2 Docker `run_evaluation` harness (H1 300 and H2 200 graded on VM100; full outcome breakdown: **277** resolved, **93** unresolved non-empty test-failed, **130** empty patches, **0** missing reports; **74.86%** pass rate on the `370` non-empty patches that reached test execution). Protocol caveat: this `best_nothink_v2` pass used `step_limit=100` (non-default speed protocol; mini-swe `swebench.yaml` default is `step_limit=250`) — empty patches are dominated by `LimitsExceeded` cutoffs, and empty-patch instances count unresolved in the `/500` denominator. Prediction protocol (`best_nothink_v2`): `enable_thinking=false`, `temperature=0.7`, `top_p=0.9`, `max_tokens=2048`, `context_window=32768`, `step_limit=100`, SWE lane pinned to `python09`. Endpoint & grading provenance: H1 (300 IDs) ran against the 5090 auto-router (`python09`); H2 (200 IDs) predictions are 190 clean trajectories from the Dev5 4090 replica with `specialist="python09"` forced via request body (verified 190/190 patch-identical to the Dev5 slice `preds.json`, byte-identical `python09` bank SHA-256 `e1068d3e…`) plus 10 remaining instances run fresh on VM100 against the 5090 canonical endpoint — all 500 instances graded in official Docker harness on VM100 (H1 300 + H2 snap 190 + H2 rem 10 over disjoint ID sets; `H2_200_OFFICIAL_SUMMARY.json` merged by disjoint `instance_id`). Scoring here is from disjoint per-instance `report.json` outcome sets merged by `instance_id`, not partial or `Submitted`-only samples.
Thinking-on Run 2 (`best_think_v1`, 2048-token thinking budget/turn, max_tokens 6144, temp 0.6, ctx 65k) is running / grading separately and will be added to a separate row once its full-500 Docker grade completes.

### Model benchmark results

These are RDW Labz internal runs from 24–25 December 2026 on the RDW Hybrid / rdwqwen4 production
serve, using RDW-Nitro-35B-A3B R11 (RTX 5090; MMLU-Pro thinking-on split across the 5090 and the
4090 replica; MMMU on the 4090 replica). They are not official leaderboard submissions.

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
| SWE-bench Verified | 500 | **55.40%** (277/500 resolved) | `python09` (pinned SWE lane) | thinking off, `step_limit=100` (non-default speed cap; default is 250), temp 0.7, top_p 0.9, max_tokens 2048, ctx 32k, official `swebench` Docker harness |
| AIME 2024 | 30 | **70.00%** | `r11` base (no specialist) | reasoning high |
| MMLU-Pro | 12,032 | 66.16% (custom-extract) | `r11` base (no specialist) | thinking off |
| AIME 2025 | 30 | **63.33%** | `r11` base (no specialist) | reasoning high |
| MMMU validation | 900 | **62.44%** | `detail09` + `lens09` vision specialist | thinking off |

See the [model card](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11#public-benchmark-results-full-sets) and the
[GitHub benchmark record](https://github.com/RDW-Labz/rdw-nitro#public-benchmark-results-full-sets)
for methods and base-control comparisons. SWE-bench Verified full-500 official results are in the table above. Terminal-Bench, HLE and the Artificial
Analysis Intelligence Index have no completed result published yet.

### SWE-bench Verified protocol & lane disclosure

SWE-bench Verified (all 500 official `SWE-bench/SWE-bench_Verified` test IDs, dataset order SHA-256 `0821947fc741ed1c…`) scored **55.40% (277/500 resolved)** on the official `swebench` 5.0.2 Docker `run_evaluation` harness (H1 300 graded on VM100, H2 200 graded on Dev5; full outcome breakdown: **277** resolved, **93** unresolved non-empty test-failed, **130** empty patches, **0** missing reports; **74.86%** pass rate on the `370` non-empty patches that reached test execution). Protocol caveat: this `best_nothink_v2` pass used `step_limit=100` (non-default speed protocol; mini-swe `swebench.yaml` default is `step_limit=250`) — empty patches are dominated by `LimitsExceeded` cutoffs, and empty-patch instances count unresolved in the `/500` denominator. Prediction protocol (`best_nothink_v2`): `enable_thinking=false`, `temperature=0.7`, `top_p=0.9`, `max_tokens=2048`, `context_window=32768`, `step_limit=100`, SWE lane pinned to `python09`. Endpoint & grading provenance: H1 (300 IDs) ran against the 5090 auto-router (`python09`); H2 (200 IDs) predictions are 190 clean trajectories from the Dev5 4090 replica with `specialist="python09"` forced via request body (verified 190/190 patch-identical to the Dev5 slice `preds.json`, byte-identical `python09` bank SHA-256 `e1068d3e…`) plus 10 remaining instances run fresh on VM100 against the 5090 canonical endpoint — all 500 instances graded in official Docker harness on VM100 (H1 300 + H2 snap 190 + H2 rem 10 over disjoint ID sets; `H2_200_OFFICIAL_SUMMARY.json` merged by disjoint `instance_id`). Scoring here is from disjoint per-instance `report.json` outcome sets merged by `instance_id`, not partial or `Submitted`-only samples.
Thinking-on Run 2 (`best_think_v1`, 2048-token thinking budget/turn, max_tokens 6144, temp 0.6, ctx 65k) is running / grading separately and will be added to a separate row once its full-500 Docker grade completes.

<!-- swe-bench-official-run1: 21a3d02d92f02f05 -->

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
- This repository hosts the compiled engine binaries `bin/rdw-cuda-sm120` and `bin/rdw-cuda-sm89`
  (the CUDA architectures targeted) and `bin/rdw-sampled`. CUDA 13 runtime libraries (`libcublas.so.13`,
  `libcublasLt.so.13`) are required on the host.
- The standalone `server/serve_openai.py` serves **text** lanes (`python09`, `cuwarm1`, `all`, `r11`, etc.)
  out of the box via `setup_stack.py` + `run_stack.py`. Vision input requires the full production vision
  pack (`vision.py` / `visual` lens assets), which is not part of the standalone text-server bootstrap.
- Model weights are not hosted here: `Nitro-35B-A3B-R11` provides tokenizer/weights and
  `Nitro-Specialists-R11` provides `native_banks/` — hence the 3-repo recommendation at the top.

## Licence and attribution

**RDW Commercial License 1.0.** Copyright 2026 RDW Labz (rDW, LLC). Free for research and for organizations under USD 10,000,000 annual revenue; a paid commercial license is required above that threshold or for hosted / model-as-a-service use. Contact RDW, LLC at jmacluer@gmail.com. Full terms: [`LICENSE`](https://huggingface.co/RDWLabz/RDW-Hybrid/blob/main/LICENSE).

Upstream portions remain Apache-2.0 — see [`LICENSE-APACHE-2.0`](https://huggingface.co/RDWLabz/RDW-Hybrid/blob/main/LICENSE-APACHE-2.0) and [`NOTICE`](https://huggingface.co/RDWLabz/RDW-Hybrid/blob/main/NOTICE).

Keep the upstream engine licence, model notices and integration requirements attached to their
respective artifacts. Model lineage: `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (Apache-2.0) ←
`Qwen4-35B-A3B` (Apache-2.0); DFlash2 head `Qwen4-35B-A3B-Dflash2` (Apache-2.0); teacher
`DeepSeek-V4.1-Flash-1214` (MIT). Upstream notices are in [`NOTICE`](https://huggingface.co/RDWLabz/RDW-Hybrid/blob/main/NOTICE); Apache-2.0 text
in [`LICENSE-APACHE-2.0`](https://huggingface.co/RDWLabz/RDW-Hybrid/blob/main/LICENSE-APACHE-2.0).

GitHub record: https://github.com/RDW-Labz/rdw-nitro
