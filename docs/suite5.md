# suite5 — 750-item internal mixed suite

> **Internal evaluation.** suite5 is an RDW Labz internal 750-item mixed suite over five task
> families (switch, route, portable, cuad, company). Prompts are not redistributed. Aggregate
> results only are in `docs/evidence/summary5.json`.

## Headline

| Build | suite5 score (n=750) |
|---|---|
| **Specialist build** | **0.8636** |
| **Base** (Kvark-Sparkle-2.0-35B-A3B) | **0.4158** |

## Per-suite, specialist build

| Suite | Specialist build |
|---|---|
| switch | 0.996 |
| route | 0.900 |
| portable | 0.946 |
| cuad | 0.612 |
| company | 0.286 |

## Paired specialist evaluations (internal)

| Specialist | Paired result |
|---|---|
| switch | 99.29% vs. base 19.11% |
| portable | 97.62% |
| route | +58.7 points over base |
| CUAD | F1 gains over base |

## Compliance

- Scores are the internal grader's scores on the suite; no leaderboard or third-party
  comparison is claimed.
- The specialist build is R11 + per-task LoRA adapters (and, for the routed variant, a router);
  it is reported separately from the single-checkpoint R11 scoreboard.
