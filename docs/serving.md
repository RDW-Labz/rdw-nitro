# Serving notes — RDW-Nitro-35B-A3B on one RTX 5090

> Measured on a single NVIDIA GeForce RTX 5090 (32 GB) with RDW Labz's Strata native engine
> (2026-12-22 retest). These are internal single-machine numbers.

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

## Measured performance

| Metric | Value |
|---|---|
| Decode, single stream | 420.9 tok/s (peak median of three 256-token runs) |
| Decode, warm run | 388.13 tok/s (ten 256-token responses after warmup, 18 December 2026) |
| Context window | 262,144 tokens |

**420.9 tok/s** is the peak median of three 256-token single-stream runs on one RTX 5090 (32 GB); the warm run was **388.13 tok/s** over ten 256-token responses (18 December 2026). That measurement used the quantized `native5/all.gguf` build with MTP drafting (`--spec 2`), the base MTP head, and the PLE table in host RAM. The engine has no continuous batching: it generates one request at a time in a serial queue. The BF16 safetensors checkpoint (3 shards), the R11 LoRA adapter and the DFlash2 draft head are public on [`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11). The quantized [GGUF builds](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/gguf) and [NVFP4 build](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/nvfp4) are public on the same model repository. The timed `native5/all.gguf` build is public as [`gguf/all.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/all.gguf), which matches the SHA-256 recorded for `native5/all.gguf` in [`gguf/SHA256SUMS`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/SHA256SUMS). Reproducing the 420.9 tok/s figure also requires the RDW Strata engine and the base-model companion files. The BF16 checkpoint is not the artifact that was timed. The recommended Hybrid runtime can use the DFlash2 draft head; this 420.9 tok/s figure is an MTP measurement, not a DFlash2 measurement.

The model is a 35B-total / 3B-active MoE, so it fits one 32 GB consumer GPU in the native GGUF
build (`native5/all.gguf`, public as [`gguf/all.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/all.gguf)): expert blocks are streamed from a host-side cache, the 20.5B-parameter PLE (n-gram
embedding) table is kept in host RAM, and multi-token prediction (MTP) speculation is enabled.

## Engine configuration (as served)

- Engine: RDW Strata native engine (`engine-q4lite-0.1.75.1`), `strata serve --profile <profile>`.
- Native weights: `native5/all.gguf` (16,728,177,792 B), public as [`gguf/all.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/all.gguf) — R11 trunk in the `native5` GGUF layout.
- Base components from `Qwen4-35B-A3B-UD-IQ3_XXS` (expert pack + PLE GGUF, 11,520,258,240 B
  second shard) and the base MTP head (`/srv/strata/mtp-qwen4/rt`, 296,026,131 B).
- Flags: `--max-context 262144`, `--kv int8`, `--kv-resident 32768`, `--spec 2` (MTP drafting),
  `--expert-cache auto`, `--ple-io ram`, `--vision`, conversation cache 16,384 MiB.
- Vision: the 27-layer vision encoder from the base model is wired in; image/video tokens are
  supported (image token id 248056, video token ids in `config.json`).

## Notes for re-servers

- Turnkey native serving is now public via the 3-repo stack at the top of this page (or `python3 setup_stack.py`
  from `RDWLabz/RDW-Hybrid`). Historical production flags above describe the live measurement environment; the
  standalone public server uses `rdw-sampled` + `server/serve_openai.py` with `native_banks/` from the Specialists repo.
  This standalone text server serves text specialist lanes; vision prompts require the full production vision pack.
- The quantized `native5` GGUF is the portable form of the same checkpoint and is public as [`gguf/all.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/all.gguf).
  See the [quantized builds](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11#quantized-builds) for all GGUF files and the public NVFP4 build.
  The base PLE GGUF and MTP draft files are base-model components required alongside it.
- Context 262,144 is the configured window.
