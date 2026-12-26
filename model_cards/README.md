# Hugging Face model cards

The live public Hugging Face repositories are `RDWLabz/Nitro-35B-A3B-R11`,
`RDWLabz/Nitro-Specialists-R11` and `RDWLabz/RDW-Hybrid`. Their cards are in `model_cards/hf/`.
The quantized [GGUF builds](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/gguf) and [NVFP4 build](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/nvfp4) are public on [`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11).
The four cards listed below are an earlier staging layout. The separate staging repositories they
name are not the live public uploads.
**No weights are uploaded by this GitHub repository.**

| Target repo | Card file | Local artifact |
|---|---|---|
| `RDWLabz/rdw-nitro-35b-a3b` | `rdw-nitro-35b-a3b.md` | BF16 `best_hf_final` (5090, 111,934,559,562 B) |
| `RDWLabz/rdw-nitro-35b-a3b-GGUF` | `rdw-nitro-35b-a3b-GGUF.md` | `native5/all.gguf`, `native5/special.gguf`, `Nitro-Strata-R11.gguf` |
| `RDWLabz/rdw-nitro-35b-a3b-NVFP4` | `rdw-nitro-35b-a3b-NVFP4.md` | `RDW-Nitro-35B-A3B-5090-NVFP4` (64,240,501,733 B) |
| `RDWLabz/rdw-nitro-35b-a3b-adapters` | `rdw-nitro-35b-a3b-adapters.md` | `hf_adapter_r11` + `specialists/*_final/*.adapter` |

Every card leads with the recommendation to **run all three live repos together** on the RDW-Hybrid native
engine (see the top "Recommended: run all 3 Nitro repos together" section), carries the **RDW Commercial License
1.0** for RDW modifications with upstream Apache-2.0 attribution and notices (`LICENSE`, `LICENSE-APACHE-2.0`, `NOTICE`),
and carries the same verified public and upgrade benchmark tables.

Evaluation figures are internal RDW Labz measurements: the 2026-12-22 `eval150` retest
(67.21% weighted, 99/150), the specialist evaluations, 420.9 tok/s peak median (388.13 tok/s warm)
on one RTX 5090 with quantized `native5/all.gguf` in a serial queue, and the 2026-12-24 internal
28-task `bench2` screen. They are not public-leaderboard results. The quantized GGUF and NVFP4
builds are public on [`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11) under [GGUF builds](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/gguf) and [NVFP4 build](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11/tree/main/nvfp4).

`tools/create_hf_repos.py` creates repos private and uploads only a card; it is kept as a record
of the initial repository setup.
