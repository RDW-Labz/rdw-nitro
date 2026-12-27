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
[![adapters](https://img.shields.io/badge/PEFT%20adapters-19%20public-3fb950?style=flat-square)](#adapters-and-native-banks)
[![cuwarm1](https://img.shields.io/badge/cuwarm1-67.73%20F1%20%2B4.08-3fb950?style=flat-square)](#promoted-upgrade-cuwarm1)
[![banks](https://img.shields.io/badge/native__banks-16%20banks-58a6ff?style=flat-square)](#adapters-and-native-banks)
[![upstream](https://img.shields.io/badge/upstream-Apache--2.0-6e7781?style=flat-square)](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/LICENSE-APACHE-2.0)

The specialist layer for **RDW-Nitro-35B-A3B (R11)**, RDW Labz's fine-tune of
[`Egzakta/Kvark-Sparkle-2.0-35B-A3B`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.0-35B-A3B)
(Apache-2.0). This repository hosts **19 public specialist LoRA adapters** under `adapters/` (12 final adapters, 7 early
variants, including the promoted `cuwarm1` warm-start contract adapter) and, for direct RDW-Hybrid serving, the
prebuilt **native engine bank pack** under `native_banks/` (`base` R11 projections + 15 public lane bank files — 16 bank files + `SHA256SUMS`/`MANIFEST.json`/`layout.json`). Private training examples and
organization-specific adapters are not hosted here.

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
| Selection | Public specialist or task lane per request (auto-router or explicit `specialist`); `X-Nitro-Adapter` header reports the actual bank |

Read the engine record at [`RDWLabz/RDW-Hybrid`](https://huggingface.co/RDWLabz/RDW-Hybrid) and the
model card at [`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11).
Stock llama.cpp-family runtimes are a compatibility fallback for GGUF files only and do not load
these specialist banks or the tested vision path.

---

## Adapters and native banks

`adapters/` holds **19 public PEFT LoRA adapter directories**, each with `adapter_model.safetensors`, `adapter_config.json` and a README:

| Group | Adapter directories | Role |
|---|---|---|
| Contracts | `cuwarm1`, `cuad` | `cuwarm1` is the promoted contract specialist (+4.079 F1 over `cuad` on 723 items); `cuad` retained for comparison |
| Routing & tools | `portable`, `switch`, `route` | Tool selection, skill switching and request routing helper lanes |
| Code & reasoning | `python09`, `reason09` (+ `python09early`, `reason09early`) | Code generation/SWE and reasoning |
| Vision-language text lanes | `chrono09`, `detail09`, `fusion09`, `ground09` (+ `*early` variants) | Chronology, visual detail, comparison and grounding text lanes |
| Vision encoder projection | `lens09` (+ `lens09early`) | Vision encoder lens projection updates |

Seven base names (`chrono09`, `detail09`, `fusion09`, `ground09`, `lens09`, `python09`, `reason09`) have both an early and a final variant (14 directories), plus `cuad`, `cuwarm1`, `portable`, `switch`, `route` — **19 directories total**. These are checkpoints of specialist families, not 19 independent capabilities. All adapters target `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (rank/config metadata in each `adapter_config.json`).

`native_banks/` contains prebuilt engine bank files ready to load in `rdw-cuda` without converting PEFT adapters:
- **16 bank files:** `base` (unadapted R11 BF16 serving projections, served as lane `r11`) plus 15 public lane banks: `all`, `cuad`, `cuwarm1`, `python09`, `reason09`, `portable`, `switch`, `route`, `chrono09`, `detail09`, `detail09early`, `fusion09`, `fusion09early`, `ground09`, `ground09early`.
- **Metadata:** `layout.json`, `MANIFEST.json`, `SHA256SUMS` (pinned SHA-256 for every bank).
- To convert any PEFT adapter yourself: `python3 server/build_bank.py <adapter_dir> <out_bank>` from `RDW-Hybrid` (byte-verified against production banks).

### Promoted upgrade: cuwarm1

![Nitro specialist upgrade benchmarks](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/resolve/main/assets/upgrade-benchmarks-2026-12-26.png)

All figures below are internal RDW Labz measurements recomputed from saved raw runs, not leaderboard submissions. Raw JSON and SHA-256 checksums are in GitHub [`docs/benchmarks-2026-12-26/`](https://github.com/RDW-Labz/rdw-nitro/tree/main/docs/benchmarks-2026-12-26).

| Upgrade area | Baseline (before) | Upgraded (now public) | Measured gain / gate |
|---|---:|---:|---|
| **Prefix cache v2 — warm TTFT** (`rdw-cuda` v2, now in `RDW-Hybrid/bin/`) | cache off, median warm TTFT 0.5212 s | cache on, median warm TTFT 0.2303 s | **3.69× median paired per-turn warm-TTFT speedup** (18 warm turns); **34/34 exact greedy token parity** |
| **Public router — SWE lane stability** (replay of 60 real SWE trajectories, 4,122 turn contexts) | pre-upgrade `router14.py`: **37/60** trajectories flip lanes; **2,036/4,122 (49.4%)** turns spill to `r11` | public router: **0/60** lane flips; **4,122/4,122 (100%)** turns on `python09` | 0 mid-trajectory lane flips; bank-keyed prefix cache stays on one bank |
| **Contract specialist `cuwarm1`** (warm-start LoRA r=32, alpha=64 from `cuad`) | `cuad`: **63.653% F1 / 46.058% EM** | `cuwarm1`: **67.733% F1 / 52.006% EM** | **+4.079 F1** (95% family-bootstrap CI **[+2.377, +5.836]**; 94W / 70L / 559T over 723 items, 55 families; 723/723 `X-Nitro-Adapter` headers verified per arm) |
| **Code specialist `pywarm1` candidate (not promoted)** | `python09`: **85.0%** (34/40) | `pywarm1`: **85.0%** (34/40) | 0.0 pp delta (1W / 1L / 38T) — strict gate **kept `python09`**; rejected from-scratch variants also not shipped as promoted banks |
| **Native engine exclusive throughput (RTX 5090)** | stock `UD-Q4_K_M` on llama.cpp `b13712` (with external `--ple` shard on CPU): **216.22 tok/s** wall median | RDW-Hybrid native: **380.03 tok/s** non-stream wall median, **401.76 tok/s** stream decode after TTFT | Stack-vs-stack on one 5090 (~1.8× wall); MTP `--spec 2` historical peak **420.9 tok/s**. External 820 tok/s single-stream claim **not** matched |
| **GPQA Diamond: base vs forced `all` (maj@8 control)** | `r11` base greedy **71.21%** / maj@8 **81.31%** | forced `all` greedy **75.25%** (149/198) / maj@8 **80.30%** | Greedy improves **+4.04 pp**, majority vote slightly lower (−1.01 pp) — base `r11` maj@8 remains the headline majority-vote row above |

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

---

## Quickstart (PEFT reference)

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

These reference PEFT snippets load adapter weights only; lane numbers above were measured on the RDW-Hybrid native engine.

---

## Limitations

- All measurements are internal RDW Labz runs on the RDW-Hybrid engine, not leaderboard submissions; specialist gains depend on task match.
- Base `r11` outperforms specialists on several benchmarks (AIME, GSM8K, GPQA majority@8); use the auto-router or explicit `r11` when preferred.
- Specialists require matching base model, projection ordering and scaling metadata (`layout.json`).
- Stock llama.cpp, Ollama and LM Studio do not load native `banks` per request; use the 3-repo RDW-Hybrid stack for multi-lane routing.
- Custom organization-specific LoRAs are not part of this public repository or `native_banks/`.
- Run 2 thinking-on scored **86.2% (431/500 resolved)** on official Docker grading (non-default `step_limit=100`, see model card).

---

## Licence and attribution

**RDW Commercial License 1.0.** Copyright 2026 RDW Labz (rDW, LLC). Free for research and for organizations under USD 10,000,000 annual revenue; a paid commercial license is required above that threshold or for hosted / model-as-a-service use. Contact RDW, LLC at jmacluer@gmail.com. Full terms: [`LICENSE`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/LICENSE).

Upstream portions remain Apache-2.0 — see [`LICENSE-APACHE-2.0`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/LICENSE-APACHE-2.0) and [`NOTICE`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/NOTICE).

Derived from `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (Apache-2.0) ← `Qwen4-35B-A3B` (Apache-2.0);
teacher `DeepSeek-V4.1-Flash-1214` (MIT); DFlash2 head `Qwen4-35B-A3B-Dflash2` (Apache-2.0).
Upstream notices are reproduced in [`NOTICE`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/NOTICE); Apache-2.0 text in [`LICENSE-APACHE-2.0`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/LICENSE-APACHE-2.0).

GitHub record: https://github.com/RDW-Labz/rdw-nitro
