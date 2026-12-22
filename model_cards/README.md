# Hugging Face model cards (staged, not yet uploaded)

These cards are the exact `README.md` for four model repositories. **No weights are uploaded by
this repository.**

| Target repo | Card file | Local artifact | State |
|---|---|---|---|
| `RDWLabz/rdw-nitro-35b-a3b` | `rdw-nitro-35b-a3b.md` | BF16 `best_hf_final` (5090, 111,934,559,562 B) | staged |
| `RDWLabz/rdw-nitro-35b-a3b-GGUF` | `rdw-nitro-35b-a3b-GGUF.md` | `native5/all.gguf`, `native5/special.gguf`, `Nitro-Strata-R11.gguf` | staged — release format |
| `RDWLabz/rdw-nitro-35b-a3b-NVFP4` | `rdw-nitro-35b-a3b-NVFP4.md` | `RDW-Nitro-35B-A3B-5090-NVFP4` (64,240,501,733 B) | staged — licence notice must be resolved first; not part of this release |
| `RDWLabz/rdw-nitro-35b-a3b-adapters` | `rdw-nitro-35b-a3b-adapters.md` | `hf_adapter_r11` + `specialists/*_final/*.adapter` | staged |

Run `tools/create_hf_repos.py` once an HF token with `write` scope is available (`hf auth login`
or `HF_TOKEN` in the environment). It creates each repo **private**, uploads **only** the card,
and prints the URLs. It refuses to upload any `.safetensors`, `.gguf` or `.bin` file.

All evaluation figures on these cards are from the 2026-12-22 `eval150` retest and are labelled
internal.
