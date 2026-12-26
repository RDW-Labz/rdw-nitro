# Nitro SWE-bench Verified Live Status & `pyself1` Upgrade A/B — 2026-12-26T21:07:26Z

## Official full /500 reference (complete)
- **Run 1 `best_nothink_v2` (thinking off, `step_limit=100`): `277/500` = `55.4%`** (`93` non-empty unresolved, `130` empty from step cap, `0` missing; non-empty patches pass `277/370` = `74.86%`).

## Run 2 thinking (`best_think_v1`) — IN PROGRESS (partial numbers are NOT `/500`)
- **Predictions completed: `176/500`** (`175` non-empty = **`99.4%` non-empty**; breakdown H1 `109`, H2 `67`).
- **Official Docker pre-graded so far on `archon` (partial early subset, `162` disjoint IDs):**
  **`140/162` = `86.42%`** (`21` non-empty unresolved, `1` empty, `0` missing).
- **Paired vs Run 1 on the identical `105` overlapping H1 items:** Run 2 thinking **`91/105` (`86.67%`)** vs Run 1 non-thinking **`60/105` (`57.14%`)** (`+29.5 pp` on identical items; partial early-completed non-random slice).
- Protocol: `enable_thinking=true`, `reasoning_budget_tokens=2048`, `temperature=0.6`, `max_tokens=6144`, `step_limit=100`, `specialist=python09` (pinned). Official grading `timeout_s=1800` on `archon`.
- Endpoint split: first `164` on 5090 canonical; middle segment on Dev5 4090 replica (byte-identical `python09` bank SHA `e1068d3e…`) during 5090 training window; remainder back on 5090 canonical.

## Fair 250 non-thinking (`step_limit=250`) — IN PROGRESS (partial numbers are NOT `/500`)
- **Predictions completed: `19/500`** — **all `19/19` non-empty (`100.0%` non-empty; `0` empty patches so far)** (`step_limit=250` removed non-thinking step-cap starvation observed in Run 1).
- **Early official Docker pre-grade on `archon` (`fair_early_1`, 18 completions):** `12/18` (`66.67%`) resolved, `6` non-empty unresolved, `0` empty, `0` missing — **tiny partial early slice, NOT `/500`**.
- Protocol: `step_limit=250`, non-thinking, `specialist=python09`, running on Dev5 4090 replica (byte-identical `python09` bank SHA `e1068d3e…`), graded on `archon` with `timeout_s=1800`.

## LoRA bank upgrade candidate `pyself1` vs `python09` — A/B complete, NOT promoted
- Warm-start r8/a16 from `python09` on `1,254` verified clean rows (`1,034` execution-verified STaR self-traces + clean `domain='code'` replay; loss `3.145 → 2.567`).
- HumanEval frozen holdout (`n=159`, `temp=0`): **`pyself1` `141/159` (`88.68%`)** vs **`python09` `137/159` (`86.16%`)** vs **`r11` `143/159` (`89.94%`)**.
  - Paired `pyself1` vs `python09`: `+2.52 pp`, **`7W / 3L` / `149T`**, CI95 `[-1.26, +6.29]`, McNemar exact `p=0.344`.
- Secondary 40-item slice: `pyself1` `35/40` (`87.5%`) vs `python09` `34/40` (`85.0%`).
- **Gate decision: NOT promoted** (CI crossed 0, `p=0.344` not `<0.05`, and below `r11` base on HumanEval). `python09` remains live and was verified live via `X-Nitro-Adapter: python09`.

