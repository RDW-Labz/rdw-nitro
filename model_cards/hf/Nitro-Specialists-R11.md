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
(Apache-2.0). This repository hosts **19 public specialist LoRA adapters** under `adapters/` (12 final adapters, 7 early
variants, including the promoted `cuwarm1` warm-start contract adapter) and, for direct RDW-Hybrid serving, the
prebuilt **native engine bank pack** under `native_banks/` (`base` R11 projections plus 14 public lane bank files —
15 bank files + `SHA256SUMS`/`MANIFEST.json`/`layout.json`, public banks only). Private training examples and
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

## Repository contents

`adapters/` holds the adapter weights (`adapter_model.safetensors` + `adapter_config.json` + README
per lane). All **19 public PEFT adapter directories** present in this repository:
`cuwarm1` (promoted contract specialist), `python09` (code), `switch`, `route`, `portable`,
`cuad` (previous contract generation, retained for comparison), `reason09`, `chrono09`, `detail09`,
`fusion09`, `ground09`, `lens09`, and the seven `*early` variants (`chrono09early`, `detail09early`,
`fusion09early`, `ground09early`, `lens09early`, `python09early`, `reason09early`). Custom organization-specific
LoRAs are a separate RDW Labz service and are not part of this public release.

`native_banks/` holds ready-to-load RDW-Hybrid engine bank files — the exact format loaded by `rdw-cuda` —
so users running the 3-repo native stack do not need to convert PEFT adapters themselves. Included banks:
`all`, `python09`, `cuwarm1`, `portable`, `switch`, `route`, `reason09`, `chrono09`, `detail09`,
`detail09early`, `fusion09`, `fusion09early`, `ground09`, `ground09early`, and the required `base` file
(R11 BF16 base projections; `r11` lane serves `base` unmodified). Every bank has a pinned SHA-256 in
`native_banks/SHA256SUMS` and `native_banks/MANIFEST.json`. To convert any PEFT adapter yourself, run
`python3 server/build_bank.py <adapter_dir> <out_bank>` from `RDW-Hybrid` (verified byte-for-byte against
production native banks).

## Contents

The release inventory distinguishes trained adapter families, early checkpoints, combinations and
executable routes. Counts depend on which of these is being measured.

| Group | Checkpoints | Role |
|---|---|---|
| Core routing & contracts | `portable`, `switch`, `route`, `cuad`, `cuwarm1` | Tool selection, skill switching, routing, and contract extraction (`cuwarm1` promoted) |
| Additional text | `python09`, `reason09` | Code and reasoning |
| Visual reasoning on the text side | `chrono09`, `detail09`, `fusion09`, `ground09` | Time, detail, comparison and grounding |
| Visual encoder | `lens09` | Vision projection changes |

Seven adapter names (`chrono09`, `detail09`, `fusion09`, `ground09`, `lens09`, `python09`,
`reason09`) each have early and final variants (14 variants), alongside `cuad`, `cuwarm1`,
`portable`, `switch` and `route` — 19 adapter directories in total. These checkpoints do not
represent 19 independent capabilities.

The R11 control uses unadapted serving projections; prebuilt native bank files for public lanes
are in `native_banks/`. Custom organization-specific LoRAs are provided as a separate service.

A request may name an explicit specialist or use a named task lane. Adapter compatibility
requires the matching base model, projection ordering and scaling metadata.

### Promoted 2026-12-26 upgrade: `cuwarm1` (and public `native_banks/`)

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

**SWE-bench Verified (official Docker grading):** SWE-bench Verified (all 500 official `SWE-bench/SWE-bench_Verified` test IDs, dataset order SHA-256 `0821947fc741ed1c…`) scored **55.40% (277/500 resolved)** on the official `swebench` 5.0.2 Docker `run_evaluation` harness (H1 300 and H2 200 graded on VM100; full outcome breakdown: **277** resolved, **93** unresolved non-empty test-failed, **130** empty patches, **0** missing reports; **74.86%** pass rate on the `370` non-empty patches that reached test execution). Protocol caveat: this `best_nothink_v2` pass used `step_limit=100` (non-default speed protocol; mini-swe `swebench.yaml` default is `step_limit=250`) — empty patches are dominated by `LimitsExceeded` cutoffs, and empty-patch instances count unresolved in the `/500` denominator. Prediction protocol (`best_nothink_v2`): `enable_thinking=false`, `temperature=0.7`, `top_p=0.9`, `max_tokens=2048`, `context_window=32768`, `step_limit=100`, SWE lane pinned to `python09`. Endpoint & grading provenance: H1 (300 IDs) ran against the 5090 auto-router (`python09`); H2 (200 IDs) predictions are 190 clean trajectories from the Dev5 4090 replica with `specialist="python09"` forced via request body (verified 190/190 patch-identical to the Dev5 slice `preds.json`, byte-identical `python09` bank SHA-256 `e1068d3e…`) plus 10 remaining instances run fresh on VM100 against the 5090 canonical endpoint — all 500 instances graded in official Docker harness on VM100 (H1 300 + H2 snap 190 + H2 rem 10 over disjoint ID sets; `H2_200_OFFICIAL_SUMMARY.json` merged by disjoint `instance_id`). Scoring here is from disjoint per-instance `report.json` outcome sets merged by `instance_id`, not partial or `Submitted`-only samples.
Thinking-on Run 2 (`best_think_v1`, 2048-token thinking budget/turn, max_tokens 6144, temp 0.6, ctx 65k) is running / grading separately and will be added to a separate row once its full-500 Docker grade completes.

## Routing and results · 18 December 2026

We completed 620 forced evaluations across 14 variants and replayed 450 automatic requests. The
production selector uses the five-adapter merged bank for high-effort math and R11 for
multiple-choice science. It selected the intended bank for 30/30 and 40/40 prompts respectively.
The in-process selection step took 1.38 microseconds median and 19.47 microseconds at p95 on the
replay, excluding model work and adapter application.

On 20 sampled-video cases, `fusion09` with `lens09` scored 10/20 and `lens09` alone scored 8/20.
General video now uses `fusion09`; explicit chronological prompts retain `chrono09`. The live 450-case run scored 5/10 on sampled video and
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

Note: the 64.45 CUAD figure below is the 48-case 18 December screen; the full 723-item held-out paired evaluation of `cuad` vs `cuwarm1` is **63.653 vs 67.733 F1** in the upgrade table above.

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
- Internal directory/custom-domain LoRAs are not part of the public router or `native_banks/` pack.
- Vision specialists are lightly evaluated: sampled video and still images each scored 5/10 in the
  450-case live run.
- Specialist effects depend on the RDW Strata engine and the matching base/projection metadata.
- `adapters/` hosts 19 public LoRA adapters (~1.03 GB total); `native_banks/`
  hosts the prebuilt native engine bank files (~3.7 GB total). Private training examples are not included.

## Licence and attribution

**RDW Commercial License 1.0.** Copyright 2026 RDW Labz (rDW, LLC). Free for research and for organizations under USD 10,000,000 annual revenue; a paid commercial license is required above that threshold or for hosted / model-as-a-service use. Contact RDW, LLC at jmacluer@gmail.com. Full terms: [`LICENSE`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/LICENSE).

Upstream portions remain Apache-2.0 — see [`LICENSE-APACHE-2.0`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/LICENSE-APACHE-2.0) and [`NOTICE`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/NOTICE).

Derived from `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (Apache-2.0) ← `Qwen4-35B-A3B` (Apache-2.0);
teacher `DeepSeek-V4.1-Flash-1214` (MIT); DFlash2 head `Qwen4-35B-A3B-Dflash2` (Apache-2.0).
Upstream notices are reproduced in [`NOTICE`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/NOTICE); Apache-2.0 text in [`LICENSE-APACHE-2.0`](https://huggingface.co/RDWLabz/Nitro-Specialists-R11/blob/main/LICENSE-APACHE-2.0).

GitHub record: https://github.com/RDW-Labz/rdw-nitro
