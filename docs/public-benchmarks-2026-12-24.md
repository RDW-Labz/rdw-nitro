# RDW-Nitro R11 — public benchmark results (2026-12-24)

## Public benchmark results (full sets)

Run 2026-12-24/25 on the RDW Hybrid / rdwqwen4 production serve (5090; MMLU-Pro thinking-on split
across the 5090 and the 4090 replica; MMMU on the 4090 replica)
using EleutherAI lm-evaluation-harness 0.4.13 (LiveCodeBench uses the official `lcb_runner`), temperature 0, single greedy run unless stated. No
subsets or re-sampling. These are internal runs, not official leaderboard submissions. The engine
auto-routes each request and reports the lane in the `x-nitro-adapter` header; the **Lane** column
records what the reported score actually ran on.

![public benchmarks](assets/public-benchmarks.gif)

The chart plots GPQA Diamond as majority@8 (81.3%). The table headlines the greedy single-sample
score, **71.21%** (141/198), and also reports majority@8 **81.31%** (161/198) and avg@8 71.65%.

| Benchmark | Full set | Score | Lane | Setting |
|---|---:|---:|---|---|
| MATH-500 | 500 | **97.60%** (math_verify) | `all` specialist bank | reasoning high |
| GSM8K | 1,319 | **96.97%** (strict match) | `r11` base (no specialist) | reasoning high |
| HumanEval | 164 | **93.90%** pass@1 (instruct, code executed) | `python09` specialist | thinking off |
| IFEval | 541 | **80.22%** prompt-strict / **86.21%** inst-strict | `r11` base (no specialist) | thinking off |
| GPQA Diamond | 198 | **71.21%** greedy, single sample (141/198) | `r11` base (no specialist) | reasoning xhigh, temp 0 |
| GPQA Diamond | 198 | 81.31% majority@8 (161/198); avg@8 71.65% | `r11` base (no specialist) | reasoning xhigh, temp 0.7, top_p 0.95 |
| MMLU-Pro | 12,032 | **81.20%** (custom-extract, 9,770/12,032) | `r11` base (no specialist) | reasoning high (thinking on) |
| MBPP | 500 | **80.20%** pass@1 (instruct, code executed) | `python09` specialist | thinking off |
| LiveCodeBench v5 | 880 | **57.50%** pass@1 (506/880) | auto-routed `python09` mix (`r11` base also 57.50%) | thinking off, temp 0 |
| SWE-bench Verified | 500 | **55.40%** (277/500 resolved) | `python09` (pinned SWE lane) | thinking off, `step_limit=100` (non-default speed cap; default is 250), temp 0.7, top_p 0.9, max_tokens 2048, ctx 32k, official `swebench` Docker harness |
| AIME 2024 | 30 | **70.00%** | `r11` base (no specialist) | reasoning high |
| MMLU-Pro | 12,032 | 66.16% (custom-extract) | `r11` base (no specialist) | thinking off |
| AIME 2025 | 30 | **63.33%** | `r11` base (no specialist) | reasoning high |
| MMMU validation | 900 | **62.44%** | `detail09` + `lens09` vision specialist | thinking off |

SWE-bench Verified (all 500 official `SWE-bench/SWE-bench_Verified` test IDs, dataset order SHA-256 `0821947fc741ed1c…`) scored **55.40% (277/500 resolved)** on the official `swebench` 5.0.2 Docker `run_evaluation` harness (H1 300 graded on VM100, H2 200 graded on Dev5; full outcome breakdown: **277** resolved, **93** unresolved non-empty test-failed, **130** empty patches, **0** missing reports; **74.86%** pass rate on the `370` non-empty patches that reached test execution). Protocol caveat: this `best_nothink_v2` pass used `step_limit=100` (non-default speed protocol; mini-swe `swebench.yaml` default is `step_limit=250`) — empty patches are dominated by `LimitsExceeded` cutoffs, and empty-patch instances count unresolved in the `/500` denominator. Prediction protocol (`best_nothink_v2`): `enable_thinking=false`, `temperature=0.7`, `top_p=0.9`, `max_tokens=2048`, `context_window=32768`, `step_limit=100`, SWE lane pinned to `python09`. Endpoint & grading provenance: H1 (300 IDs) ran against the 5090 auto-router (`python09`); H2 (200 IDs) predictions are 190 clean trajectories from the Dev5 4090 replica with `specialist="python09"` forced via request body (verified 190/190 patch-identical to the Dev5 slice `preds.json`, byte-identical `python09` bank SHA-256 `e1068d3e…`) plus 10 remaining instances run fresh on VM100 against the 5090 canonical endpoint — all 500 instances graded in official Docker harness on VM100 (H1 300 + H2 snap 190 + H2 rem 10 over disjoint ID sets; `H2_200_OFFICIAL_SUMMARY.json` merged by disjoint `instance_id`). Scoring here is from disjoint per-instance `report.json` outcome sets merged by `instance_id`, not partial or `Submitted`-only samples.
Thinking-on Run 2 (`best_think_v1`, 2048-token thinking budget/turn, max_tokens 6144, temp 0.6, ctx 65k) is running / grading separately and will be added to a separate row once its full-500 Docker grade completes.

<!-- swe-bench-official-run1: 21a3d02d92f02f05 -->

### Specialist vs base control

The same benchmarks were run with the base control lane forced (`X-RDW-Specialist: r11`) where a
specialist lane was involved, so the specialist contribution is visible rather than assumed:

| Benchmark | Base `r11` (no specialist) | Specialist lane | Specialist delta |
|---|---:|---:|---:|
| MATH-500 | 95.60% | `all` bank 97.60% | **+2.00** |
| GSM8K | 96.97% | auto 96.36% | −0.61 (base better) |
| HumanEval | 93.29% | `python09` 93.90% | **+0.61** |
| MBPP | 79.60% | `python09` 80.20% | **+0.60** |
| AIME 2024 | 70.00% | `all` bank 63.33% | −6.67 (base better) |
| AIME 2025 | 63.33% | `all` bank 46.67% | −16.66 (base better) |
| GPQA Diamond (greedy xhigh) | 71.21% | forced `all` 75.25% | **+4.04** |
| GPQA Diamond (majority@8) | 81.31% | forced `all` 80.30% | −1.01 (base better) |
| MMLU-Pro | 66.16% thinking off / 81.20% thinking on | not run with a specialist lane | — |
| IFEval | 80.22 / 86.21% | not run with a specialist lane | — |
| LiveCodeBench v5 | 57.50% | auto `python09` mix 57.50% | 0.00 (same total, different difficulty mix) |
| MMMU | — | `detail09` + `lens09` 62.44% | vision requires the lens |

Specialist lanes are not uniformly better: they help MATH-500, code, and GPQA greedy, while the
base control wins on GSM8K and AIME. Where a specialist lane scored higher, the table above reports
that lane and names it; both sides are disclosed here. The auto-router also chooses per prompt, so a single run can mix lanes.

Method notes: reasoning high = `reasoning_effort=high` + `enable_thinking=true`; thinking off =
`enable_thinking=false`. GPQA Diamond uses the public `losercheers/gpqa_diamond` mirror (198 items,
same fields) because `Idavidrein/gpqa` is gated. The headline is greedy xhigh **71.21%** (141/198)
at temperature 0. Majority vote over 8 samples at temperature 0.7 / top_p 0.95 is **81.31%**
(161/198); avg@8 is 71.65%. Those sampled runs used a prompt that asks for the final line "The answer
is (X)". The lm-eval CoT prompt with flexible-extract scored 62.12% (strict 0.0 because answers did
not use the harness phrase).
AIME averages over each year's 30 problems; MATH-500 uses `math_verify`; IFEval reports prompt-level
and instruction-level strict. MMLU-Pro is the full 12,032-item test set (lm-eval `mmlu_pro`,
custom-extract exact match): **81.20%** (9,770/12,032; 80.86% macro over the 14 subjects) with
reasoning high / thinking on, split across the 5090 (10 subjects, 8,157 items) and the 4090 replica
(4 subjects, 3,875 items), and 66.16% thinking off. MMMU validation is all 900 items across 30 subjects
(lm-eval prompt/eval utils, vision attached); it ran on the 4090 replica (sm_89 build) while the
5090 was free. LiveCodeBench release_v5 (official `lcb_runner`, `--scenario codegeneration`, 880
problems, n=1, temperature 0, max_tokens 2048, `enable_thinking=false`) scored **57.50%** pass@1
(506/880) on both auto-routed `python09` (4090 replica: easy 253/279 = 90.68%, medium 196/331 =
59.21%, hard 57/270 = 21.11%) and forced `r11` base (5090: easy 251/279 = 89.96%, medium 203/331 =
61.33%, hard 52/270 = 19.26%) — identical total, slightly different difficulty mix. Harness and raw JSON: `tools/eval_public_bench.py` and
`docs/public-benchmarks-2026-12-24.md` in the [GitHub record](https://github.com/RDW-Labz/rdw-nitro).

## Verified upgrade benchmarks (2026-12-26)

![Nitro R11 verified upgrade benchmarks](assets/upgrade-benchmarks-2026-12-26.png)

All figures below are internal RDW Labz measurements recomputed from saved raw runs, not leaderboard submissions. Raw JSON and SHA-256 checksums are in GitHub [`docs/benchmarks-2026-12-26/`](https://github.com/RDW-Labz/rdw-nitro/tree/main/docs/benchmarks-2026-12-26).

| Upgrade area | Baseline (before) | Upgraded (now public) | Measured gain / gate |
|---|---:|---:|---|
| **Prefix cache v2 — warm TTFT** (`rdw-cuda` v2, now in `RDW-Hybrid/bin/`) | cache off, median warm TTFT 0.5212 s | cache on, median warm TTFT 0.2303 s | **3.69× median paired per-turn warm-TTFT speedup** (18 warm turns); **34/34 exact greedy token parity** |
| **Public router — SWE lane stability** (replay of 60 real SWE trajectories, 4,122 turn contexts) | pre-upgrade `router14.py`: **37/60** trajectories flip lanes; **2,036/4,122 (49.4%)** turns spill to `r11` | public router: **0/60** lane flips; **4,122/4,122 (100%)** turns on `python09` | 0 mid-trajectory lane flips; bank-keyed prefix cache stays on one bank |
| **Contract specialist `cuwarm1`** (warm-start LoRA r=32, alpha=64 from `cuad`) | `cuad`: **63.653% F1 / 46.058% EM** | `cuwarm1`: **67.733% F1 / 52.006% EM** | **+4.079 F1** (95% family-bootstrap CI **[+2.377, +5.836]**; 94W / 70L / 559T over 723 items, 55 families; 723/723 `X-Nitro-Adapter` headers verified per arm) |
| **Code specialist `pywarm1` candidate (not promoted)** | `python09`: **85.0%** (34/40) | `pywarm1`: **85.0%** (34/40) | 0.0 pp delta (1W / 1L / 38T) — strict gate **kept `python09`**; rejected from-scratch variants also not shipped as promoted banks |
| **Native engine exclusive throughput (RTX 5090)** | stock `UD-Q4_K_M` on llama.cpp `b13712` (with external `--ple` shard on CPU): **216.22 tok/s** wall median | RDW-Hybrid native: **380.03 tok/s** non-stream wall median, **401.76 tok/s** stream decode after TTFT | Stack-vs-stack on one 5090 (~1.8× wall); MTP `--spec 2` historical peak **420.9 tok/s**. External 820 tok/s single-stream claim **not** matched |
| **GPQA Diamond: base vs forced `all` (maj@8 control)** | `r11` base greedy **71.21%** / maj@8 **81.31%** | forced `all` greedy **75.25%** (149/198) / maj@8 **80.30%** | Greedy improves **+4.04 pp**, majority vote slightly lower (−1.01 pp) — base `r11` maj@8 remains the headline majority-vote row above |

**SWE-bench Verified (official Docker grading):** SWE-bench Verified (all 500 official `SWE-bench/SWE-bench_Verified` test IDs, dataset order SHA-256 `0821947fc741ed1c…`) scored **55.40% (277/500 resolved)** on the official `swebench` 5.0.2 Docker `run_evaluation` harness (H1 300 graded on VM100, H2 200 graded on Dev5; full outcome breakdown: **277** resolved, **93** unresolved non-empty test-failed, **130** empty patches, **0** missing reports; **74.86%** pass rate on the `370` non-empty patches that reached test execution). Protocol caveat: this `best_nothink_v2` pass used `step_limit=100` (non-default speed protocol; mini-swe `swebench.yaml` default is `step_limit=250`) — empty patches are dominated by `LimitsExceeded` cutoffs, and empty-patch instances count unresolved in the `/500` denominator. Prediction protocol (`best_nothink_v2`): `enable_thinking=false`, `temperature=0.7`, `top_p=0.9`, `max_tokens=2048`, `context_window=32768`, `step_limit=100`, SWE lane pinned to `python09`. Endpoint & grading provenance: H1 (300 IDs) ran against the 5090 auto-router (`python09`); H2 (200 IDs) predictions are 190 clean trajectories from the Dev5 4090 replica with `specialist="python09"` forced via request body (verified 190/190 patch-identical to the Dev5 slice `preds.json`, byte-identical `python09` bank SHA-256 `e1068d3e…`) plus 10 remaining instances run fresh on VM100 against the 5090 canonical endpoint — all 500 instances graded in official Docker harness on VM100 (H1 300 + H2 snap 190 + H2 rem 10 over disjoint ID sets; `H2_200_OFFICIAL_SUMMARY.json` merged by disjoint `instance_id`). Scoring here is from disjoint per-instance `report.json` outcome sets merged by `instance_id`, not partial or `Submitted`-only samples.
Thinking-on Run 2 (`best_think_v1`, 2048-token thinking budget/turn, max_tokens 6144, temp 0.6, ctx 65k) is running / grading separately and will be added to a separate row once its full-500 Docker grade completes.

## Benchmark coverage

Completed full public suites: GPQA Diamond, AIME 2024, AIME 2025, MATH-500, GSM8K, HumanEval, MBPP,
IFEval, MMLU-Pro (12,032), MMMU validation (900), LiveCodeBench release_v5 (880), and SWE-bench Verified (500). On the suites that overlap with the stock
Qwen4-35B-A3B card, Nitro is at or above the stock model on MATH-500, GSM8K, HumanEval, IFEval and
AIME 2025, and below it on AIME 2024 and GPQA majority-vote comparison; MMLU-Pro was run both
thinking off (66.16%) and thinking on (81.20%). Terminal-Bench, HLE and the Artificial Analysis Intelligence Index have not been run. Those gaps are the next
runs, not hidden numbers.

