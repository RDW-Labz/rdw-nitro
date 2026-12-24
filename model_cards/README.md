# Hugging Face model cards

These cards are the exact `README.md` for the four RDW-Nitro model repositories on Hugging Face.
**No weights are uploaded by this repository.**

| Target repo | Card file | Local artifact |
|---|---|---|
| `RDWLabz/rdw-nitro-35b-a3b` | `rdw-nitro-35b-a3b.md` | BF16 `best_hf_final` (5090, 111,934,559,562 B) |
| `RDWLabz/rdw-nitro-35b-a3b-GGUF` | `rdw-nitro-35b-a3b-GGUF.md` | `native5/all.gguf`, `native5/special.gguf`, `Nitro-Strata-R11.gguf` |
| `RDWLabz/rdw-nitro-35b-a3b-NVFP4` | `rdw-nitro-35b-a3b-NVFP4.md` | `RDW-Nitro-35B-A3B-5090-NVFP4` (64,240,501,733 B) |
| `RDWLabz/rdw-nitro-35b-a3b-adapters` | `rdw-nitro-35b-a3b-adapters.md` | `hf_adapter_r11` + `specialists/*_final/*.adapter` |

Every card recommends the RDW Strata native Rust engine (`rdwqwen4`) with the vision encoder and
the task-specialist banks loaded (see each card's "Recommended runtime" section), and carries the
Apache-2.0 licence and attribution chain.

Evaluation figures are internal RDW Labz measurements: the 2026-12-22 `eval150` retest
(67.21% weighted, 99/150), the specialist evaluations, 420.9 tok/s on one RTX 5090, and the
2026-12-24 internal 28-task `bench2` screen. They are not public-leaderboard results.

`tools/create_hf_repos.py` creates repos private and uploads only a card; it is kept as a record
of the initial repository setup.
