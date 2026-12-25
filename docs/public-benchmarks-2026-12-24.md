# RDW-Nitro R11 — public benchmark results (2026-12-24)

Full public test sets run against the production RDW Hybrid / rdwqwen4 serve (one RTX 5090) with
specialist routing active, using EleutherAI lm-evaluation-harness 0.4.13, temperature 0, single
greedy run. These are internal runs, not official leaderboard submissions.

| Benchmark | Full set | Score | Setting |
|---|---:|---:|---|
| MATH-500 | 500 | **97.6%** (math_verify) | reasoning high |
| GSM8K | 1,319 | **96.36%** (strict match) | reasoning high |
| HumanEval | 164 | **93.90%** pass@1 (instruct, code executed) | thinking off |
| IFEval | 541 | **80.22%** prompt-strict / **86.21%** inst-strict | thinking off |
| MBPP | 500 | **80.20%** pass@1 (instruct, code executed) | thinking off |
| MMLU-Pro | 12,032 | **66.16%** (custom-extract) | thinking off |
| AIME 2024 | 30 | **63.33%** | reasoning high |
| GPQA Diamond | 198 | **81.31%** majority@8 (avg@8 71.65%) | reasoning xhigh, temp 0.7 |
| AIME 2025 | 30 | **46.67%** | reasoning high |

## Method

- reasoning high = `reasoning_effort=high` + `enable_thinking=true`; thinking off = `enable_thinking=false`. Temperature 0 everywhere.
- Specialist routing ran on the endpoint for every request; code tasks ran on the `python09` lane.
- GPQA Diamond uses the public `losercheers/gpqa_diamond` mirror (198 items, same fields as the gated `Idavidrein/gpqa` dataset). The headline 71.21% (141/198) is a greedy run at reasoning xhigh with a prompt that asks for the final line "The answer is (X)"; the lm-eval CoT prompt with flexible-extract scored 62.12% (strict regex 0.0 because answers did not use the harness phrase).
- AIME 2024/2025 average over the 30 problems in each year's set. MATH-500 uses `math_verify`. IFEval reports prompt-level strict and instruction-level strict. HumanEval/MBPP use the instruct tasks with code executed by the harness.
- Harness logic: `tools/eval_public_bench.py`; raw result JSON: `docs/public-benchmarks-2026-12-24.json`.

![public benchmarks](assets/public-benchmarks.gif)
