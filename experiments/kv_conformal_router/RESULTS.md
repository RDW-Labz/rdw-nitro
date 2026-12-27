# KV-Aware Conformal Lane Router — Staged Default-Off Experiment & Offline Replay Results

## Status & safety
- **Default OFF:** staged patches in `integration/` gate all routing changes behind `NITRO_KV_CONFORMAL_ROUTER == '1'`. With the flag unset or `'0'`, `choose()` is byte-identical to baseline.
- **Staged only:** no live Nitro files on 5090 (`routing.py`, `hybrid.py`, `banks/`), no systemd units, and no model cards were modified by this branch. Unmerged branch on canonical CT110 git (`RDW-Labz/rdw-nitro` `feat/kv-conformal-router`).
- **Staged calibrator defaults to UNCALIBRATED (`ready=False`)** so when enabled without a calibrated JSON snapshot it **fails closed to frontier `r11`** rather than routing traffic to a fast specialist blindly.

## Pure-Python router package (`experiments/kv_conformal_router/`, stdlib only)
- `conformal.py`: Split-conformal calibration `calibrate(scores, risk_alpha)` (k-th order statistic `ceil((n+1)*(1-alpha))` over sorted scores; strict quantile `q_hat` such that `score < q_hat` routes fast; NaN/Inf/non-(0,1) alpha rejected with `ValueError`) and Conformal Risk Control `calibrate_risk_control(samples, alpha)` returning `Calibrator(ready, unbounded, q_hat, ...)`.
- `affinity.py` / `router.py`: `KVConformalLaneRouter` with per-session bank stickiness / cooldown / hysteresis, KV-rehydration penalty accounting, explicit-specialist pass-through, and `compute_allowed_banks` allowlist enforcement (`control` never returned unless explicitly allowed; private `company*` bank prefixes excluded from allowed fallback).
- `router.py` supports `sticky_only=True` (`NITRO_KV_CONFORMAL_STICKY_ONLY=1`) to follow initial base bank assignment without mid-trajectory bank flips.

## Staged parity (offline, zero GPU/network)
- **1,000 committed synthetic prefixes** (100% synthetic templates in `fixtures/make_synthetic_prefixes.py`; **no real prompts are committed**) against `stack/server/routing_public.py` + `nitro_hybrid_r11_kv_router_public.patch` and against a sanitized live-router fixture + `nitro_hybrid_r11_kv_router.patch`:
  - Flag unset parity: **1,000/1,000 exact equal**; flag `'0'` parity: **1,000/1,000 exact equal**.
- **1,000 local-only real archived prefixes** (kept OUT of git in local workspace; verified via `NITRO_REAL_PREFIXES_FIXTURE`): **1,000/1,000 exact equal** flag unset and flag `'0'` on both patches, flag-on 100% within allowed banks and never `control`.
- Exact live 5090 `routing.py` byte check (`sha256 70a1e572bfe36584...`, identical to live `/home/cluer/nitro-hybrid-r11.yPK3Pf/routing.py`): **1,000/1,000 exact parity** flag unset and `'0'`. Both patch files verified reproducible byte-identical via `python3 integration/build_patches.py`.

## Offline conformal risk-control evaluation (real paired Docker grades)
- Data files in `replay/`: `paired_primary_non_empty.json` (primary non-empty patch policy), `paired_primary_all_graded_sensitivity.json` (all-graded sensitivity), `paired_small_fair_non_empty.json` (small fair-set contrast). Scores are first-user-message character-length/1000 proxy (labelled heuristic — weak correlation with quality drops, see `score_label_association` in `offline_replay.json`); quality-drop labels come from real official Docker SWE grades paired by `(instance_id, sha256(model_patch))` (`provenance_manifest.json`).
- 200 seeded 50/50 cal/test random splits per policy at `alpha in {0.05, 0.10, 0.20}` (`n_paired` in each policy: see `offline_replay.json`).

| Policy | alpha | cal half n | splits ready | mean marginal joint risk (P(routed_fast AND dropped)) | p95 joint risk | mean routed-fast fraction | zero-drop exact min cal n |
|---|---|---|---|---|---|---|---|
| primary_non_empty_policy | 0.05 | 73 | 200/200 | 0.0442 | 0.1081 | 0.3487 | 19 |
| primary_non_empty_policy | 0.1 | 73 | 200/200 | 0.0970 | 0.1757 | 0.7470 | 9 |
| primary_non_empty_policy | 0.2 | 73 | 200/200 | 0.1498 | 0.2027 | 0.9829 | 4 |
| primary_all_graded_sensitivity_policy | 0.05 | 102 | 200/200 | 0.0456 | 0.0882 | 0.1477 | 19 |
| primary_all_graded_sensitivity_policy | 0.1 | 102 | 200/200 | 0.0935 | 0.1765 | 0.3204 | 9 |
| primary_all_graded_sensitivity_policy | 0.2 | 102 | 200/200 | 0.1870 | 0.2745 | 0.5950 | 4 |
| small_fair_contrast_non_empty_policy | 0.05 | 10 | 0/200 | 0.0000 | 0.0000 | 0.0000 | 19 |
| small_fair_contrast_non_empty_policy | 0.1 | 10 | 200/200 | 0.0405 | 0.1000 | 0.8840 | 9 |
| small_fair_contrast_non_empty_policy | 0.2 | 10 | 200/200 | 0.0405 | 0.1000 | 0.8940 | 4 |

Note the finite-sample conformal math: guaranteeing zero expected loss on marginal joint risk under small/zero-drop calibration sets requires `floor(alpha*(n+1)-1) >= 0` (at alpha=0.05 that is `n >= 19` even with zero calibration drops; with non-zero calibration drop rates or small cal halves, `unbounded` / `ready=False` fail-closed cases increase). Conditional `P(drop | routed_fast)` is reported separately from marginal joint risk — they are NOT the same quantity.

## Prefix replay on real archived trajectories (read-only corpus)
- **Corpus:** `1313` staged `.traj.json` files read-only; **0** unreadable; **1300** trajectories with ≥1 model-request prefix; **51,526** total model-request prefixes replayed.
- **Replay allowlist:** `PUBLIC_BANKS` from `stack/server/routing_public.py` (15 public auto-routing banks) **plus** live 5090's current `PY_BANK` (`poke`) so the simulated sticky/conformal router competes on the same bank pool as live `choose()`; private `company*` banks and experimental-only candidate bank names are excluded from `allowed_banks` (`allowed_banks_count = 16`). Every arm reports `all_returned_banks_in_allowed_banks = True`.
- **Streaming optimization note:** parent agent replaced holding all cumulative rendered prompt strings of all trajectories in RAM (which grew to **~4.3 GB RSS** and got cut off mid-run) with a streaming `ArmRunner` design that keeps persistent per-arm routers/clocks (identical call/clock sequence) and releases each trajectory's strings after feeding all arms. Output on a 30-trajectory cross-run sample was verified **dict-identical (`old == new == True`)** to the unmodified original algorithm. Full 1,300-trajectory replay now completes in **117.236s wall** at **66.36 MB peak RSS** (os.wait4 `ru_maxrss`).

### Live baseline (exact live `choose()`, `routing.py` sha256 `70a1e572bfe36584...`)
Live `routing.py` currently has `PY_BANK = 'poke'` (5090's active SWE pin bank) and `is_swe_context -> PY_BANK` pinning:
- `baseline_live_choose`: N_traj=1300, flip_traj=0 (0.00%), turn_switches=0/50226 (0.0000%), cross_bank_cold_prefill_chars=0
- `sticky_router` (`sticky_only=True`): N_traj=1300, flip_traj=0 (0.00%), turn_switches=0/50226 (0.0000%), cross_bank_cold_prefill_chars=0
- `full_kv_conformal_router` (`sticky_only=False`): N_traj=1300, flip_traj=226 (17.38%), turn_switches=226/50226 (0.4500%), cross_bank_cold_prefill_chars=8,035,210

### Diagnostic ablation (`is_swe_context` pin disabled in-memory ONLY — NOT live `choose()`)
- `ablation_baseline_choose` (keyword router without SWE pin): N_traj=1300, flip_traj=36 (2.77%), turn_switches=36/50226 (0.0717%), cross_bank_cold_prefill_chars=2,973,103
- `sticky_router` on ablation base: N_traj=1300, flip_traj=0 (0.00%), turn_switches=0/50226 (0.0000%), cross_bank_cold_prefill_chars=0
- `full_kv_conformal_router` on ablation base: N_traj=1300, flip_traj=226 (17.38%), turn_switches=226/50226 (0.4500%), cross_bank_cold_prefill_chars=8,035,210

## Headline engineering conclusion (honest)
1. **Live SWE pin + sticky affinity eliminate mid-trajectory bank flips (`0/1,300` trajectories, `0` cross-bank cold-prefill chars)** — both on live's pin and on unpinned keyword routing in sticky mode (`0` flips vs `36` flip trajectories for unpinned keyword baseline).
2. **Aggressive score-based `full_kv_conformal` bank switching WITHOUT sticky-only flips 226/1,300 (17.38%) trajectories and causes ~8.04M chars of cross-bank cold prefill** where sticky causes **0** — despite its raw turn switch rate being only 0.45%. Because Nitro's prefix cache v2 is **bank-keyed (`specialist`)**, mid-trajectory bank flips convert shared KV prefix into cold cross-bank prefill. Therefore:
   - Keep production **default-off** (`NITRO_KV_CONFORMAL_ROUTER` unset).
   - If staged experimentally, prefer **`sticky_only=True` / `NITRO_KV_CONFORMAL_STICKY_ONLY=1`** for SWE/long-trajectory workloads (pins session bank, uses conformal gate only where session hasn't committed to a bank) and keep free bank-flipping (`sticky_only=False`) restricted to offline analysis until a calibrated risk gate proves net prefill/quality win on the actual target distribution.
3. **Live-vs-public `PY_BANK` discrepancy noted:** live 5090 `routing.py` currently pins SWE to `'poke'`, while public `stack/server/routing_public.py` has `PY_BANK = 'python09'`. We never modified live `routing.py` — promoting or changing live router policy is a separate explicit owner decision.

## Reproduce offline checks (no GPU/network needed)
```bash
python3 -m pytest experiments/kv_conformal_router/tests/ -q
python3 integration/run_staged_offline_check.py --count 1000
python3 experiments/kv_conformal_router/replay/run_offline_replay.py   # conformal 200-split section without corpus
```
