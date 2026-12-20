# RDW-Nitro-35B-A3B — R11 internal scoreboard

> **Internal evaluation.** These numbers come from the RDW-Nitro internal evaluation harness
> (N=150). They are not public-leaderboard scores and are not directly comparable to any
> third-party benchmark table.

## R11 greedy (checkpoint `best_hf_final`)

| Task | Score |
|---|---|
| **Overall** | **67.42%** |
| SWE | 87.5 |
| GPQA | 90.0 |
| AIME | 33.3 |
| vimg | 60.0 |
| vvid | 30.0 |

Harness: N=150 items, greedy decoding, RDW-Nitro internal task suite.

## Routed system ("Deepcheck")

A routed system that dispatches to the task specialists (see `docs/suite5.md`) scores
**74.08%** on the same internal harness, against R11 greedy at **67.42%** (+6.66 points).

## Notes on reading these numbers

- Overall 67.42% is the overall result reported by the N=150 harness; the per-task rows are the
  task sub-scores.
- The routed 74.08% figure requires the specialist adapters and a router; it is not the base
  R11 checkpoint's score.
- No public leaderboard result is claimed for RDW-Nitro-35B-A3B.
