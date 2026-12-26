# Serving notes — RDW-Nitro-35B-A3B on one RTX 5090

> Measured on a single NVIDIA GeForce RTX 5090 (32 GB) with RDW Labz's Strata native engine
> (2026-12-22 retest). These are internal single-machine numbers.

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

- The engine, pack layout and profile are RDW Labz internal components and are not part of this
  repository; the numbers above describe what was measured, not a turnkey install.
- The quantized `native5` GGUF is the portable form of the same checkpoint and is public as [`gguf/all.gguf`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/blob/main/gguf/all.gguf).
  See the [quantized builds](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11#quantized-builds) for all GGUF files and the public NVFP4 build.
  The base PLE GGUF and MTP draft files are base-model components required alongside it.
- Context 262,144 is the configured window.
