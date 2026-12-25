# RDW-Nitro-35B-A3B — R11 internal scoreboard

> **Internal evaluation.** These numbers come from the RDW-Nitro internal eval150 harness
> (150 items). They are not public-leaderboard scores and are not directly comparable to any
> third-party benchmark table.

## R11 (checkpoint `best_hf_final`, live serve on one RTX 5090)

Retest 2026-12-22, temp 0, pure R11 lane; deterministic (byte-identical to the 2026-12-19 run).

| Task | Score |
|---|---|
| **Composite (weighted)** | **67.21%** |
| Unweighted | 99/150 (66.00%) |
| SWE | 85.0 |
| GPQA | 87.5 |
| AIME | 56.7 |
| Vision image | 40.0 |
| Vision video | 25.0 |

Harness: 150 items, same verifier; composite weights SWE .30, GPQA .25, AIME .20, vision image
.15, vision video .10.

## Same-harness comparison

Qwen4-35B-A3B stock, same harness: **67.50%** weighted, **99/150** unweighted — a tie at this
size. Nitro leads on AIME (+6.67) and GPQA (+2.50), trails on SWE (-5.00) and vision image
(-5.00), vision video tied. The story is speed and the specialists.

## Specialist evaluations (paired internal)

| Specialist | Result |
|---|---|
| switch | 99.29% |
| route | +58.7 points |
| portable | 97.62% |
| contracts / CUAD | +32.1 points |

## Routed system ("Deepcheck")

A routed system that dispatches to the task specialists scores **74.08%** on the same internal
harness, against R11 at **67.21%**.

The 74.08% routed figure is internal and is not a broad win over the teacher model. An internal review of this harness found the gain came largely from AIME math (10/30 to 20/30), scored with 5 thinking samples on reused items. On the 90-case peer scorecard, DeepSeek-V4.1-Flash-1214 scores 93.89 against Nitro R11 Hybrid at 91.11. On a separate 300-item knowledge test, DeepSeek recorded 66 fully correct responses versus 49 for Nitro.

## Notes on reading these numbers

- The routed 74.08% figure requires the specialist adapters and a router; it is not the base
  R11 checkpoint's score.
- No public leaderboard result is claimed for RDW-Nitro-35B-A3B.
