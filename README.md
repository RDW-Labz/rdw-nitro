# RDW-Nitro-35B-A3B

![RDW-Nitro 35B-A3B R11](docs/assets/banner-nitro.gif)

[![licence](https://img.shields.io/badge/licence-RDW%20Commercial%201.0-3fb950?style=flat-square)](LICENSE)
[![params](https://img.shields.io/badge/params-35B%20total%20%C2%B7%203B%20active-58a6ff?style=flat-square)](#model-at-a-glance)
[![MATH-500](https://img.shields.io/badge/MATH--500-97.6%25-3fb950?style=flat-square)](#public-benchmark-results-full-sets)
[![HumanEval](https://img.shields.io/badge/HumanEval-93.9%25-3fb950?style=flat-square)](#public-benchmark-results-full-sets)
[![GPQA-D greedy](https://img.shields.io/badge/GPQA--D-71.2%25%20greedy%20%C2%B7%2081.3%25%20maj%408-58a6ff?style=flat-square)](#public-benchmark-results-full-sets)
[![MMLU-Pro](https://img.shields.io/badge/MMLU--Pro-81.2%25-3fb950?style=flat-square)](#public-benchmark-results-full-sets)
[![context](https://img.shields.io/badge/context-262%2C144-8b949e?style=flat-square)](#model-at-a-glance)
[![upstream](https://img.shields.io/badge/upstream-Apache--2.0-6e7781?style=flat-square)](LICENSE-APACHE-2.0)
[![SWE-bench Verified](https://img.shields.io/badge/SWE--bench%20Verified%20%28full%20500%29-86.20%25-3fb950?style=flat-square)](#swe-bench-verified--run-2-official-full-500-docker-result)

**RDW-Nitro-35B-A3B (R11)** is RDW Labz's fine-tune of
[Egzakta/Kvark-Sparkle-2.0-35B-A3B](https://huggingface.co/Egzakta/Kvark-Sparkle-2.0-35B-A3B)
(Apache-2.0) — a 35B-total / 3B-active sparse MoE Qwen4 model. The R11 checkpoint is the best
checkpoint of the RDW-Nitro line (`best_hf_final`).

This repository is the public record: the evaluation numbers, licence and attribution, serving notes,
and the artifact inventory. **Weights are not in this GitHub repository.** They are on Hugging Face:

- [`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11): R11 BF16 checkpoint (3 shards), R11 LoRA adapter (`adapter_r11/`), DFlash2 draft head (`dflash2/`), [GGUF builds](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/gguf) and [NVFP4 build](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/nvfp4)
- [`RDWLabz/Nitro-Specialists-R11`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11): 19 public specialist LoRA adapters under `adapters/` (incl. promoted `cuwarm1`) and prebuilt native engine banks under `native_banks/`
- [`RDWLabz/RDW-Hybrid`](https://huggingface.co/RDWLabz/RDW-Hybrid): prefix-cache-v2 compiled engine binaries under `bin/`, OpenAI server + public router under `server/`, and `setup_stack.py` / `run_stack.py`

## Try Live Spaces

| Space | What it does |
|---|---|
| [`RDWLabz/Nitro-Instant-App-Forge`](https://huggingface.co/spaces/RDWLabz/Nitro-Instant-App-Forge) | One-shot live HTML/Three.js apps & games powered by RDW-Nitro-35B-A3B |
| [`RDWLabz/Nitro-Robot-Studio`](https://huggingface.co/spaces/RDWLabz/Nitro-Robot-Studio) | AI robot/drone architect with 3D viewer, BoM, and URDF/USD export |
| [`RDWLabz/Nitro-Isaac-Sim-Copilot`](https://huggingface.co/spaces/RDWLabz/Nitro-Isaac-Sim-Copilot) | Natural language to URDF, OpenUSD, and NVIDIA Isaac Sim 5.1 scripts |
| [`RDWLabz/Nitro-35B-A3B-Demo`](https://huggingface.co/spaces/RDWLabz/Nitro-35B-A3B-Demo) | Live chat demo for RDW-Nitro-35B-A3B |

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
pip install -U "huggingface_hub>=0.30" jinja2 "tokenizers>=0.20,<1.0" numpy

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
`Nitro-Specialists-R11` stores 19 public specialist adapters under `adapters/` plus native engine bank files under `native_banks/`.
`RDW-Hybrid` stores `bin/rdw-cuda-sm120`, `bin/rdw-cuda-sm89` and `bin/rdw-sampled` (prefix-cache v2), `server/` (OpenAI server + public router) and the `setup_stack.py` / `run_stack.py` / `smoke_test.py` scripts.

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

---

## SWE-bench Verified — Run 2 official full-500 Docker result

**Score: 86.20% resolved (431 / 500)** on the official SWE-bench Verified 500-item set, graded with the official SWE-bench Docker test harness (`--timeout 1800`, exclusive grading runs).

| Outcome | Count | Share of 500 |
|---|---:|---:|
| **Resolved** | **431** | **86.20%** |
| Unresolved (non-empty patch, tests failed) | 56 | 11.20% |
| Empty patch | 13 | 2.60% |
| Missing report | 0 | 0.00% |
| Pass rate on the 487 non-empty patches | 431/487 | **88.50%** |

- **Model & serving:** Nitro R11 on the RDW-Hybrid native engine with explicit `specialist="python09"` pinned per trajectory (so bank swaps never changed mid-trajectory).
- **Exact agent & decoding protocol (disclosed in full):** `enable_thinking=true`, `reasoning_budget_tokens=2048` per turn, `max_tokens=6144` per turn, `temperature=0.6`, `top_p=0.95`, `context_window=65536`, **`step_limit=100`** (non-default mini-swe step cap, below the 250 default). Official `swebench` Docker harness (`--timeout 1800`) on archon, disjoint per-instance accounting over all 500 official IDs (`graded_at` 2026-12-27T06:10:19Z).
- **Status:** internal RDW Labz measurement, not an official SWE-bench leaderboard submission. Complete per-instance `resolved`/`unresolved`/`empty_patch` ID lists and protocol string: [`docs/benchmarks-2026-12-27/run2_full500_summary.json`](https://github.com/RDW-Labz/rdw-nitro/blob/main/docs/benchmarks-2026-12-27/run2_full500_summary.json).

## Public benchmark results (full sets)

![RDW-Nitro verified benchmarks](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/resolve/main/assets/nitro-benchmarks-2026-12-27.png)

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
| SWE-bench Verified | 500 | **86.2%** (431/500 resolved) | `python09` specialist on RDW-Hybrid | thinking on, full-500 official SWE-bench Docker grading; `step_limit=100` (non-default; default is 250), `max_tokens=6144`, temp 0.6, top_p 0.95, ctx 64k |
| AIME 2024 | 30 | **70.00%** | `r11` base (no specialist) | reasoning high |
| MMLU-Pro | 12,032 | 66.16% (custom-extract) | `r11` base (no specialist) | thinking off |
| AIME 2025 | 30 | **63.33%** | `r11` base (no specialist) | reasoning high |
| MMMU validation | 900 | **62.44%** | `detail09` + `lens09` vision specialist | thinking off |

SWE-bench Verified full-500 Run 2 (thinking on) Docker score: **86.2% (431/500 resolved)** across 500 disjoint IDs (13 empty patches), measured with `python09` on RDW-Hybrid (non-default `step_limit=100`). Internal RDW Labz measurement, not a leaderboard submission.

### Code Shootout — live default code lane (Dec 27, 2026)

Pokémon (`hs_poke_v1`) is the live default code lane on RDW Labz's hosted service. It scored **67.8% (280/413)** on the Code Shootout (413 clean items, 0 errors).

| Lane | Score |
|---|---:|
| `hs_poke_v1` (live default) | **67.8%** (280/413) |
| `python09` | 66.83% |
| Astra v1 | 66.34% |
| `r11` base | 65.38% |
| Kimi ultra | 63.92% |

The `hs_poke_v1` lead over Kimi ultra is statistically significant (p=0.00522). The downloadable public stack retains its documented `python09` code default. The SWE-bench Verified result was measured with `python09`.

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
| GPQA Diamond (majority@8) | 81.31% | forced `all` 80.30% | −1.01 (base better) |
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

### Verified upgrade benchmarks (2026-12-26)

![Nitro R11 verified upgrade benchmarks](docs/assets/upgrade-benchmarks-2026-12-26.png)

All figures below are internal RDW Labz measurements recomputed from saved raw runs, not leaderboard submissions. Raw JSON and SHA-256 checksums are in GitHub [`docs/benchmarks-2026-12-26/`](https://github.com/RDW-Labz/rdw-nitro/tree/main/docs/benchmarks-2026-12-26).

| Upgrade area | Baseline (before) | Upgraded (now public) | Measured gain / gate |
|---|---:|---:|---|
| **Prefix cache v2 — warm TTFT** (`rdw-cuda` v2, now in `RDW-Hybrid/bin/`) | cache off, median warm TTFT 0.5212 s | cache on, median warm TTFT 0.2303 s | **3.69× median paired per-turn warm-TTFT speedup** (18 warm turns); **34/34 exact greedy token parity** |
| **Public router — SWE lane stability** (replay of 60 real SWE trajectories, 4,122 turn contexts) | pre-upgrade `router14.py`: **37/60** trajectories flip lanes; **2,036/4,122 (49.4%)** turns spill to `r11` | public router: **0/60** lane flips; **4,122/4,122 (100%)** turns on `python09` | 0 mid-trajectory lane flips; bank-keyed prefix cache stays on one bank |
| **Contract specialist `cuwarm1`** (warm-start LoRA r=32, alpha=64 from `cuad`) | `cuad`: **63.653% F1 / 46.058% EM** | `cuwarm1`: **67.733% F1 / 52.006% EM** | **+4.079 F1** (95% family-bootstrap CI **[+2.377, +5.836]**; 94W / 70L / 559T over 723 items, 55 families; 723/723 `X-Nitro-Adapter` headers verified per arm) |
| **Code specialist `pywarm1` candidate (not promoted)** | `python09`: **85.0%** (34/40) | `pywarm1`: **85.0%** (34/40) | 0.0 pp delta (1W / 1L / 38T) — strict gate **kept `python09`**; rejected from-scratch variants also not shipped as promoted banks |
| **Native engine exclusive throughput (RTX 5090)** | stock `UD-Q4_K_M` on llama.cpp `b13712` (with external `--ple` shard on CPU): **216.22 tok/s** wall median | RDW-Hybrid native: **380.03 tok/s** non-stream wall median, **401.76 tok/s** stream decode after TTFT | Stack-vs-stack on one 5090 (~1.8× wall); MTP `--spec 2` historical peak **420.9 tok/s**. External 820 tok/s single-stream claim **not** matched |
| **GPQA Diamond: base vs forced `all` (maj@8 control)** | `r11` base greedy **71.21%** / maj@8 **81.31%** | forced `all` greedy **75.25%** (149/198) / maj@8 **80.30%** | Greedy improves **+4.04 pp**, majority vote slightly lower (−1.01 pp) — base `r11` maj@8 remains the headline majority-vote row above |

---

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
| [`gguf/special.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/special.gguf) | `python09` code-specialist-patched GGUF (patched from `python09` bank — not auto-routed) |
| [`gguf/Nitro-Strata-R11.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/Nitro-Strata-R11.gguf) | Single-GGUF R11 export |
| [`gguf/SHA256SUMS`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/SHA256SUMS) | SHA-256 checksums for the three GGUF files |

Each GGUF file is 16,728,177,792 bytes. `gguf/SHA256SUMS` uses clean filenames relative to `gguf/` — verify with `cd Nitro-35B-A3B-R11/gguf && sha256sum -c SHA256SUMS` (fixed 26 Dec 2026). The recommended runtime for full native routing and speed is the RDW-Hybrid engine stack at the top of this README. For stock llama.cpp **b13712** (not older `b12902`), pass `--ple <PLE-shard.gguf>` and `-ot per_layer_token_embd=CPU` because the hosted GGUFs omit the PLE tensor; Ollama/LM Studio lack `--ple` and need a single-file GGUF with PLE embedded.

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

---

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

The RDW-Nitro R11 branch is a LoRA-based fine-tune (rank 64, alpha 128) of the base
model's language trunk on verifier-checked reasoning and tool traces produced for the RDW-Nitro
line, including traces generated with the DeepSeek-V4.1-Flash-1214 teacher. All other tensors —
experts, routers, vision encoder, MTP head, PLE table — are carried from the base model.
R11 training meta (from the exported checkpoint): 160 steps, 5,477 dataset sequences, 57,016,320
trainable parameters, final train loss 0.1464.

The live specialist repository hosts 19 public LoRA adapters under `adapters/` (including promoted `cuwarm1`) including `switch`, `route`, `portable`, `cuad`, `cuwarm1`, and code, reasoning and vision lanes, plus prebuilt `native_banks/` for RDW-Hybrid. See [`RDWLabz/Nitro-Specialists-R11`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11).

### Serving speed

420.9 tok/s peak median decode (388.13 tok/s warm) was measured on one RTX 5090 with `gguf/all.gguf`, MTP `--spec 2`, and PLE in host RAM. Prefix-cache-v2 stack-vs-stack decode measured 380.03 tok/s wall median (401.76 tok/s stream) vs 216.22 tok/s stock llama.cpp — see the verified upgrade table above and `docs/serving.md`.

---

## Repository contents

| Path | What |
|---|---|
| `docs/serving.md` | How the model is served (engine flags, speed, context) |
| `model_cards/` | Published model card sources (`model_cards/hf/` for the live HF repos) |
| `tools/publish_hf_cards.py` | Pushes model cards + licence files to the live HF repos |
| `tools/create_hf_repos.py` | Creates HF repos (private) and uploads cards only — no weights |
| `model_cards/hf/` | Live HF cards for Nitro-35B-A3B-R11, Nitro-Specialists-R11, RDW-Hybrid |
| `stack/` | Canonical source of the 3-repo stack server (`server/`), `setup_stack.py`, `run_stack.py`, `smoke_test.py` — identical bytes to files hosted on `RDWLabz/RDW-Hybrid` |
| `docs/benchmarks-2026-12-26/` | Raw JSON artifacts, checksums and summary for the verified Dec 26 engine/cache/router/specialist upgrade benchmarks |

---

## Status

- 2026-12-24: BF16 checkpoint, R11 LoRA, DFlash2 draft head, specialist adapters and engine binaries published on the three public Hugging Face repos.
- 2026-12-25: full LiveCodeBench v5 result published: **57.50%** pass@1 (506/880); full-set MMLU-Pro thinking-on **81.20%** published.
- 2026-12-26: upgrade pass applied — prefix-cache-v2 binaries, public router and standalone server on `RDW-Hybrid`; promoted `cuwarm1` (+4.079 F1 on 723 CUAD items) and `native_banks/` on `Nitro-Specialists-R11`; `gguf/SHA256SUMS` fixed and `gguf/special.gguf` documented.
- 2026-12-26: public cards cleaned to current full-set benchmarks, verified upgrades and 3-repo stack usage; superseded Dec 18–24 internal calibration screens removed. Run 2 thinking-on official 500-item Docker result completed at **86.20% (431/500)** (`step_limit=100` disclosed below).
- 2026-12-27: Run 2 (thinking-on, `python09` specialist) official SWE-bench Verified full-500 Docker grading completed: **86.20% (431/500)** (56 unresolved non-empty, 13 empty patches, 0 missing reports; `step_limit=100` disclosed). Added clean full-set cards and new benchmark chart.
- 2026-12-27: remaining SWE-bench Verified table rows updated to the verified full-500 Run 2 score **86.2% (431/500)**; Code Shootout (Dec 27, 2026) published with live default `hs_poke_v1` at **67.8% (280/413)**. 

---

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
