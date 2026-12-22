# Serving notes — RDW-Nitro-35B-A3B on one RTX 5090

> Measured on a single NVIDIA GeForce RTX 5090 (32 GB) with RDW Labz's Strata native engine
> (2026-12-22 retest). These are internal single-machine numbers.

## Measured performance

| Metric | Value |
|---|---|
| Decode, single stream | 420.9 tok/s |
| Context window | 262,144 tokens |

The model is a 35B-total / 3B-active MoE, so it fits one 32 GB consumer GPU in the native GGUF
build: expert blocks are streamed from a host-side cache, the 20.5B-parameter PLE (n-gram
embedding) table is kept in host RAM, and multi-token prediction (MTP) speculation is enabled.

## Engine configuration (as served)

- Engine: RDW Strata native engine (`engine-q4lite-0.1.75.1`), `strata serve --profile <profile>`.
- Native weights: `native5/all.gguf` (16,728,177,792 B) — R11 trunk in the `native5` GGUF layout.
- Base components from `Qwen4-35B-A3B-UD-IQ3_XXS` (expert pack + PLE GGUF, 11,520,258,240 B
  second shard) and the base MTP head (`/srv/strata/mtp-qwen4/rt`, 296,026,131 B).
- Flags: `--max-context 262144`, `--kv int8`, `--kv-resident 32768`, `--spec 2` (MTP drafting),
  `--expert-cache auto`, `--ple-io ram`, `--vision`, conversation cache 16,384 MiB.
- Vision: the 27-layer vision encoder from the base model is wired in; image/video tokens are
  supported (image token id 248056, video token ids in `config.json`).

## Notes for re-servers

- The engine, pack layout and profile are RDW Labz internal components and are not part of this
  repository; the numbers above describe what was measured, not a turnkey install.
- The GGUF release artifact is the portable form of the same checkpoint; the base PLE GGUF and
  MTP draft files are base-model components required alongside it.
- Context 262,144 is the configured window.
