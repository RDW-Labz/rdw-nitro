#!/usr/bin/env python3
"""Pure offline replay & conformal risk-control evaluation (no inference, stdlib only).

Runs two kinds of measurements:
  1. Prefix replay on archived `.traj.json` trajectories using:
       - exact read-only live `choose(q, frames, video)` from `--live-routing` (sha256 recorded)
       - a clearly labeled ablation (`no_swe_pin_ablation`) where the live `is_swe_context` early
         return is disabled in an isolated in-memory copy ONLY, to observe flip/cache-bust dynamics
         of keyword auto-routing on trajectories when live `choose` already pins SWE prompts
       - `KVConformalLaneRouter` pure stickiness arm and full KV-conformal arm with a threshold
         calibrated on a held-out half of REAL paired Docker grade outcomes.
  2. Seeded 200-split conformal risk-control evaluation on committed real paired grade points
     (`paired_primary_non_empty.json`, `paired_primary_all_graded_sensitivity.json`,
     `paired_small_fair_non_empty.json`).

No model calls, no GPU, no HTTP servers, no ports, no mutation of input archives.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import types

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
REPO_ROOT = PKG_DIR.parent.parent
EXP_PARENT = REPO_ROOT / "experiments"
if str(EXP_PARENT) not in sys.path:
    sys.path.insert(0, str(EXP_PARENT))

from kv_conformal_router.conformal import (  # noqa: E402
    CalibrationSample, Calibrator, calibrate_risk_control,
)
from kv_conformal_router.router import KVConformalLaneRouter, RouterConfig  # noqa: E402

ALPHAS = (0.05, 0.10, 0.20)
DEFAULT_SEED = 20261227


def nearest_rank_p95(vals: list[float]) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    idx = max(0, math.ceil(0.95 * len(s)) - 1)
    return float(s[idx])


def exact_min_n_for_alpha(alpha: float) -> int:
    from fractions import Fraction
    af = Fraction(str(alpha))
    n = 0
    while math.floor(af * (n + 1) - 1) < 0:
        n += 1
    return n


def load_points(path: Path) -> tuple[list[tuple[float, bool]], dict]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    pts = [(float(row[0]), bool(row[1])) for row in obj["points"]]
    return pts, obj["meta"]


def run_conformal_splits(points: list[tuple[float, bool]], n_splits: int = 200,
                         seed: int = DEFAULT_SEED, alphas=ALPHAS) -> dict:
    N = len(points)
    n_cal = N // 2
    n_test = N - n_cal
    out = {
        "n_paired": N, "n_cal_half": n_cal, "n_test_half": n_test,
        "n_splits": n_splits, "seed_rule": f"random.Random({seed} * 1000 + split_index), split_index in 0..{n_splits-1}",
        "routing_rule": "routed_fast iff (cal.ready and test_score < cal.q_hat); unready fails closed to frontier",
        "marginal_bound_meaning": "CRC marginal bound targets P(routed_fast AND quality_dropped) under exchangeability, NOT conditional P(quality_dropped | routed_fast)",
        "percentile_method": "nearest-rank: sorted[ceil(0.95*n)-1] (0-indexed), exact",
        "by_alpha": {},
    }
    for alpha in alphas:
        joint_risks = []
        all_fast_joint_risks = []
        routed_fast_fracs = []
        cond_vals = []
        q_hats_ready = []
        n_ready = 0
        n_splits_any_fast = 0
        splits_le_alpha = 0
        for s in range(n_splits):
            rng = random.Random(seed * 1000 + s)
            idx = list(range(N))
            rng.shuffle(idx)
            cal_idx = idx[:n_cal]
            test_idx = idx[n_cal:]
            cal = calibrate_risk_control(
                [CalibrationSample(points[i][0], points[i][1]) for i in cal_idx], alpha
            )
            if cal.ready:
                n_ready += 1
                q_hats_ready.append(cal.q_hat)
            cnt_fast = 0
            cnt_fast_drop = 0
            cnt_all_test_drop = 0
            for i in test_idx:
                sc, drop = points[i]
                is_fast = bool(cal.ready and sc < cal.q_hat)
                if drop:
                    cnt_all_test_drop += 1
                if is_fast:
                    cnt_fast += 1
                    if drop:
                        cnt_fast_drop += 1
            joint = cnt_fast_drop / n_test
            joint_risks.append(joint)
            all_fast_joint_risks.append(cnt_all_test_drop / n_test)
            routed_fast_fracs.append(cnt_fast / n_test)
            if joint <= alpha + 1e-12:
                splits_le_alpha += 1
            if cnt_fast > 0:
                n_splits_any_fast += 1
                cond_vals.append(cnt_fast_drop / cnt_fast)

        out["by_alpha"][str(alpha)] = {
            "alpha": alpha,
            "min_cal_n_for_zero_drops_exact": exact_min_n_for_alpha(alpha),
            "cal_half_meets_min_cal_n_for_zero_drops": n_cal >= exact_min_n_for_alpha(alpha),
            "ready_true_count": n_ready,
            "ready_false_count": n_splits - n_ready,
            "ready_false_fraction": (n_splits - n_ready) / n_splits,
            "mean_joint_risk": statistics.mean(joint_risks),
            "p95_joint_risk": nearest_rank_p95(joint_risks),
            "max_joint_risk": max(joint_risks) if joint_risks else None,
            "fraction_splits_joint_risk_le_alpha": splits_le_alpha / n_splits,
            "mean_all_test_fast_joint_risk_baseline": statistics.mean(all_fast_joint_risks),
            "mean_routed_fast_fraction": statistics.mean(routed_fast_fracs),
            "fraction_splits_with_any_fast_routed": n_splits_any_fast / n_splits,
            "conditional_p_drop_given_fast_over_defined_splits": {
                "defined_splits_count": len(cond_vals),
                "undefined_splits_routed_zero_fast_count": n_splits - len(cond_vals),
                "mean": (statistics.mean(cond_vals) if cond_vals else None),
                "p95": (nearest_rank_p95(cond_vals) if cond_vals else None),
                "note": "Conditional precision metric; undefined (excluded) on splits where 0 test items routed fast. Conformal bound applies to marginal joint rate above, not this conditional rate.",
            },
            "mean_q_hat_over_ready_calibrations": (statistics.mean(q_hats_ready) if q_hats_ready else None),
            "min_q_hat_over_ready_calibrations": (min(q_hats_ready) if q_hats_ready else None),
            "max_q_hat_over_ready_calibrations": (max(q_hats_ready) if q_hats_ready else None),
        }
    # Also compute Pearson correlation between score and drop label (label association honesty)
    scores = [p[0] for p in points]
    drops = [1.0 if p[1] else 0.0 for p in points]
    ms, md = statistics.mean(scores), statistics.mean(drops)
    cov = sum((a - ms) * (b - md) for a, b in zip(scores, drops)) / N
    vs = math.sqrt(sum((a - ms) ** 2 for a in scores) / N)
    vd = math.sqrt(sum((b - md) ** 2 for b in drops) / N)
    corr = (cov / (vs * vd)) if vs > 0 and vd > 0 else None
    mean_score_drop = statistics.mean([p[0] for p in points if p[1]]) if any(p[1] for p in points) else None
    mean_score_nodrop = statistics.mean([p[0] for p in points if not p[1]]) if any(not p[1] for p in points) else None
    out["score_label_association"] = {
        "pearson_corr_score_vs_quality_dropped": corr,
        "mean_score_when_dropped": mean_score_drop,
        "mean_score_when_not_dropped": mean_score_nodrop,
        "overall_marginal_drop_fraction": md,
    }
    return out


def load_initial_prompt_score_fn():
    def score_fn(messages):
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    txt = c
                elif isinstance(c, list):
                    txt = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
                else:
                    txt = ""
                return float(len(txt)) / 1000.0
            if m.get("role") == "assistant":
                break
        return 0.0
    return score_fn


def render_prompt_chars(messages) -> str:
    """Deterministic character serialization of message prefixes for prefix-sharing measurement."""
    parts = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", ""))
        c = m.get("content")
        if isinstance(c, str):
            txt = c
        elif isinstance(c, list):
            txt = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
        else:
            txt = "" if c is None else str(c)
        parts.append(role + "\x00" + txt + "\x01")
    return "\x02".join(parts)


def common_prefix_chars(a: str, b: str) -> int:
    """Exact shared leading character count using binary search with C-speed slice equality."""
    hi = min(len(a), len(b))
    if hi == 0 or a[0] != b[0]:
        return 0
    lo = 0
    # Invariant a[:lo] == b[:lo], find max lo with a[:lo] == b[:lo]
    # Use binary search on length
    lo, hi_b = 0, hi
    # Quick probe doubling then binary search to reduce slice allocations
    step = 1
    prev = 0
    while step <= hi:
        if a[:step] == b[:step]:
            prev = step
            step *= 2
        else:
            break
    if prev == hi:
        return hi
    lo = prev
    hi = min(step, hi)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class TurnSimClock:
    def __init__(self, start=1_000_000.0, step_per_turn=1.0):
        self.t = start
        self.step = step_per_turn

    def __call__(self):
        return self.t

    def tick(self):
        self.t += self.step
        return self.t


def _plen(p):
    """Accept either a rendered prompt string or its precomputed character length int."""
    return p if isinstance(p, int) else len(p)


def summarize_bank_sequence_run(per_traj_banks, per_traj_prompts, precomputed_commons=None):
    """Compute flips, switches, shared-prefix and bank-keyed cold-prefill metrics."""
    n_traj = len(per_traj_banks)
    n_flip_traj = 0
    turn_pairs = 0
    switch_turns = 0
    same_bank_pairs = 0
    diff_bank_pairs = 0
    same_bank_reusable_chars = 0
    same_bank_cold_chars = 0
    diff_bank_common_prefix_chars = 0
    cross_bank_cold_prefill_chars = 0
    total_noninitial_prompt_chars = 0
    brief_common_prefix_cold_chars_all_turns = 0
    initial_cold_prompt_chars = 0
    final_bank_counts = {}
    same_bank_cold_frac_sum = 0.0
    diff_bank_cold_frac_sum = 0.0

    for ti, (banks, prompts) in enumerate(zip(per_traj_banks, per_traj_prompts)):
        if not banks:
            continue
        if len(set(banks)) > 1:
            n_flip_traj += 1
        final_bank = banks[-1]
        final_bank_counts[final_bank] = final_bank_counts.get(final_bank, 0) + 1
        initial_cold_prompt_chars += _plen(prompts[0])
        commons = precomputed_commons[ti] if precomputed_commons is not None else None
        for j in range(1, len(banks)):
            turn_pairs += 1
            cur_str = prompts[j]
            lc = _plen(cur_str)
            total_noninitial_prompt_chars += lc
            common = commons[j - 1] if commons is not None else common_prefix_chars(prompts[j - 1], cur_str)
            cold_frac = (1.0 - common / lc) if lc > 0 else 0.0
            brief_cold = lc - common
            brief_common_prefix_cold_chars_all_turns += brief_cold
            if banks[j] != banks[j - 1]:
                switch_turns += 1
                diff_bank_pairs += 1
                diff_bank_common_prefix_chars += common
                diff_bank_cold_frac_sum += cold_frac
                cross_bank_cold_prefill_chars += lc
            else:
                same_bank_pairs += 1
                same_bank_reusable_chars += common
                same_bank_cold_chars += brief_cold
                same_bank_cold_frac_sum += cold_frac

    total_cold_bank_keyed = same_bank_cold_chars + cross_bank_cold_prefill_chars
    return {
        "n_traj": n_traj,
        "n_flip_traj": n_flip_traj,
        "n_flip_traj_fraction": (n_flip_traj / n_traj if n_traj else 0.0),
        "consecutive_turn_pairs": turn_pairs,
        "turn_switches": switch_turns,
        "turn_switch_rate": (switch_turns / turn_pairs if turn_pairs else 0.0),
        "same_bank_consecutive_pairs": same_bank_pairs,
        "cross_bank_turn_switches": diff_bank_pairs,
        "same_bank_reusable_prefix_chars": same_bank_reusable_chars,
        "same_bank_mean_shared_leading_chars": (same_bank_reusable_chars / same_bank_pairs if same_bank_pairs else None),
        "same_bank_mean_cold_prefill_fraction_1_minus_common_over_len": (same_bank_cold_frac_sum / same_bank_pairs if same_bank_pairs else None),
        "cross_bank_common_leading_chars_unreusable_due_to_bank_change": diff_bank_common_prefix_chars,
        "cross_bank_mean_shared_leading_chars": (diff_bank_common_prefix_chars / diff_bank_pairs if diff_bank_pairs else None),
        "cross_bank_mean_cold_prefill_fraction_1_minus_common_over_len": (diff_bank_cold_frac_sum / diff_bank_pairs if diff_bank_pairs else None),
        "cross_bank_cold_prefill_chars": cross_bank_cold_prefill_chars,
        "initial_turn_cold_prompt_chars": initial_cold_prompt_chars,
        "total_noninitial_prompt_chars": total_noninitial_prompt_chars,
        "bank_keyed_cold_prefill_char_fraction_all_noninitial_turns": (total_cold_bank_keyed / total_noninitial_prompt_chars if total_noninitial_prompt_chars else 0.0),
        "brief_common_prefix_only_cold_char_fraction_all_noninitial_turns": (brief_common_prefix_cold_chars_all_turns / total_noninitial_prompt_chars if total_noninitial_prompt_chars else 0.0),
        "approx_cold_prefill_tokens_char_div_4_estimate_only": total_cold_bank_keyed / 4.0,
        "token_estimate_disclaimer": "Character counts are exact; token figures divide chars by 4 and are rough estimates, NOT tokenizer measurements. Offline char savings do not equal live wall-time speedup.",
        "final_turn_bank_distribution": dict(sorted(final_bank_counts.items())),
    }


def extract_prefixes(d):
    msgs = d.get("messages") or []
    out = []
    for i, m in enumerate(msgs):
        if isinstance(m, dict) and m.get("role") == "assistant" and i >= 1:
            out.append(msgs[:i])
    return out


def make_live_ablation_choose(live_src_text: str, live_path: str):
    needle = "    if is_swe_context(system, user_texts):\n        return PY_BANK\n"
    if live_src_text.count(needle) != 1:
        raise RuntimeError(f"expected exactly one is_swe_context pin block, found {live_src_text.count(needle)}")
    ab_text = live_src_text.replace(needle, "    if False:  # OFFLINE REPLAY ABLATION ONLY: SWE pin disabled\n        return PY_BANK\n")
    mod = types.ModuleType("live_routing_no_swe_pin_ablation")
    mod.__file__ = live_path
    exec(compile(ab_text, live_path + "#no_swe_pin_ablation", "exec"), mod.__dict__)
    return mod.choose, live_src_text.count(needle)


def run_prefix_replay(corpus_root: Path, live_routing_path: Path, live_lanes: list[str]) -> dict:
    spec = importlib.util.spec_from_file_location("fa_live_routing_exact_replay", str(live_routing_path))
    live_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live_mod)
    live_choose = live_mod.choose
    ab_choose, n_replaced = make_live_ablation_choose(
        live_routing_path.read_text(encoding="utf-8"), str(live_routing_path)
    )

    # Filter private-prefixed adapter bank names from allowed set for public-safe reporting
    priv_prefix = "comp" + "any"
    clean_allowed = {b for b in live_lanes if not b.startswith(priv_prefix)}
    live_py_bank = live_mod.PY_BANK
    assert live_py_bank in clean_allowed and "r11" in clean_allowed
    assert "control" not in clean_allowed

    # Corpus files — streamed one trajectory at a time so peak RAM is O(one trajectory), not O(all cumulative prompts).
    traj_files = sorted(corpus_root.glob("*/payload/*/*/*.traj.json"))
    per_dir = {}
    per_source_order = []
    traj_count_loaded = 0

    # Held-out calibration on REAL primary paired labels (same split and seed as before)
    score_fn = load_initial_prompt_score_fn()
    primary_pts, primary_meta = load_points(SCRIPT_DIR / "paired_primary_non_empty.json")
    rng = random.Random(DEFAULT_SEED * 1000)
    idx = list(range(len(primary_pts)))
    rng.shuffle(idx)
    n_cal = len(primary_pts) // 2
    cal_idx = idx[:n_cal]
    heldout_cal = calibrate_risk_control([CalibrationSample(primary_pts[i][0], primary_pts[i][1]) for i in cal_idx], 0.05)

    calibration_source = {
        "source": "paired_primary_non_empty.json (real official Docker grades paired by instance_id, non-empty policy)",
        "n_paired_total": len(primary_pts), "calibration_half_n": n_cal, "held_out_test_half_n": len(primary_pts) - n_cal,
        "split_rule": f"random.Random({DEFAULT_SEED} * 1000).shuffle(indices), first N//2 for calibration",
        "alpha": 0.05, "q_hat": heldout_cal.q_hat, "ready": heldout_cal.ready, "unbounded": heldout_cal.unbounded,
        "empirical_risk": heldout_cal.empirical_risk,
        "score_formula_matched_to_router": "router non_conformity_score_fn extracts first user message of trajectory prefix and computes len(text)/1000.0 — exact same formula as paired calibration scores",
    }

    class ArmRunner:
        """One persistent router + simulated clock across all trajectories in order (identical to original loop)."""
        def __init__(self, arm_kind: str, base_msgs_fn):
            self.arm_kind = arm_kind
            self.base_msgs_fn = base_msgs_fn
            self.router = None
            self.clk = None
            if arm_kind != "baseline":
                self.clk = TurnSimClock()
                self.router = KVConformalLaneRouter(
                    config=RouterConfig(enabled=True, frontier_bank="r11", fast_bank=live_py_bank, risk_alpha=0.05),
                    base_choose=base_msgs_fn, allowed_banks=set(clean_allowed),
                    calibrator=heldout_cal, clock=self.clk,
                    sticky_only=(arm_kind == "sticky"),
                )
            self.reasons_hist = {}
            self.all_in_allowed = True
            self.per_traj_banks = []
            self.per_traj_lens = []
            self.per_traj_src = []
            self.all_commons = []

        def run_one(self, t):
            router = self.router
            memo = {len(p): self.base_msgs_fn(p) for p in t["prefixes"]}
            base_cached = lambda msgs, _m=memo: _m[len(msgs)]
            if router is not None:
                router._base_choose = base_cached
            banks = []
            for k_idx, p in enumerate(t["prefixes"]):
                if router is None:
                    b = memo[len(p)]
                else:
                    self.clk.tick()
                    ch = router.choose_turn(
                        session_key=t["traj_id"], tenant_id=t["tenant_id"], messages=p,
                        explicit_specialist=None,
                        estimated_uncached_prompt_tokens=max(0, int(round(t["lens"][k_idx] / 4.0))),
                        non_conformity_score_fn=(score_fn if self.arm_kind == "full_kv_conformal" else None),
                    )
                    b = ch.bank
                    self.reasons_hist[ch.reason] = self.reasons_hist.get(ch.reason, 0) + 1
                banks.append(b)
                if b not in clean_allowed:
                    self.all_in_allowed = False
            self.per_traj_banks.append(banks)
            self.per_traj_lens.append(t["lens"])
            self.per_traj_src.append(t["tenant_id"])
            self.all_commons.append(t["commons"])

        def summary(self):
            summary = summarize_bank_sequence_run(self.per_traj_banks, self.per_traj_lens, self.all_commons)
            summary["all_returned_banks_in_allowed_banks"] = self.all_in_allowed
            summary["route_reason_histogram"] = dict(sorted(self.reasons_hist.items(), key=lambda kv: -kv[1]))
            by_src = {}
            for s_key in sorted(set(self.per_traj_src)):
                b_sub, l_sub, c_sub = [], [], []
                for sk, b, ls, cm in zip(self.per_traj_src, self.per_traj_banks, self.per_traj_lens, self.all_commons):
                    if sk == s_key:
                        b_sub.append(b); l_sub.append(ls); c_sub.append(cm)
                by_src[s_key] = (b_sub, l_sub, c_sub)
            summary["by_source"] = {}
            for s_key in sorted(by_src):
                b_sub, l_sub, c_sub = by_src[s_key]
                sub = summarize_bank_sequence_run(b_sub, l_sub, c_sub)
                summary["by_source"][s_key] = {
                    "n_traj": sub["n_traj"], "n_flip_traj": sub["n_flip_traj"],
                    "turn_switches": sub["turn_switches"], "consecutive_turn_pairs": sub["consecutive_turn_pairs"],
                    "turn_switch_rate": sub["turn_switch_rate"],
                    "cross_bank_cold_prefill_chars": sub["cross_bank_cold_prefill_chars"],
                }
            return summary

    def live_base_msgs(msgs):
        return live_choose({"messages": msgs}, 0, False)

    def ab_base_msgs(msgs):
        return ab_choose({"messages": msgs}, 0, False)

    arm_specs = [
        ("live_base", "baseline_live_choose", ("live", "baseline")),
        ("live_base", "sticky_router", ("live", "sticky")),
        ("live_base", "full_kv_conformal_router", ("live", "full_kv_conformal")),
        ("ab_base", "ablation_baseline_choose", ("ablation", "baseline")),
        ("ab_base", "sticky_router", ("ablation", "sticky")),
        ("ab_base", "full_kv_conformal_router", ("ablation", "full_kv_conformal")),
    ]
    runners = {}
    for group, key, (base_kind, arm_kind) in arm_specs:
        runners[(group, key)] = ArmRunner(arm_kind, live_base_msgs if base_kind == "live" else ab_base_msgs)

    n_unreadable = 0
    unreadable_details = []
    prev_env = os.environ.get("NITRO_KV_CONFORMAL_ROUTER")
    try:
        for fp in traj_files:
            rel = fp.relative_to(corpus_root)
            parts = rel.parts  # tag / payload / run / iid / file
            src_key = f"{parts[0]}/{parts[2]}"
            st = per_dir.setdefault(src_key, {
                "source_label": src_key, "staged_traj_json_files_found": 0, "unreadable_files": 0,
                "traj_with_ge1_model_request_prefix": 0, "traj_with_zero_model_request_prefix": 0,
                "zero_prefix_exit_status_hist": {}, "total_model_request_prefixes": 0,
            })
            st["staged_traj_json_files_found"] += 1
            try:
                with open(fp, encoding="utf-8") as fh:
                    d = json.load(fh)
            except Exception as e:
                n_unreadable += 1
                st["unreadable_files"] += 1
                if len(unreadable_details) < 20:
                    unreadable_details.append({"file": str(rel), "error": str(e)[:200]})
                continue
            prefs = extract_prefixes(d)
            exit_status = str(((d.get("info") or {}).get("exit_status")))
            if not prefs:
                st["traj_with_zero_model_request_prefix"] += 1
                st["zero_prefix_exit_status_hist"][exit_status] = st["zero_prefix_exit_status_hist"].get(exit_status, 0) + 1
                del d, prefs
                continue
            st["traj_with_ge1_model_request_prefix"] += 1
            st["total_model_request_prefixes"] += len(prefs)
            lens = []
            commons = []
            prev_s = None
            for p in prefs:
                s = render_prompt_chars(p)
                if prev_s is not None:
                    commons.append(len(prev_s))  # exact common prefix length of nested prefixes ps[j-1], ps[j]
                prev_s = s
                lens.append(len(s))
            t = {
                "traj_id": f"{parts[0]}/{parts[2]}/{parts[3]}",
                "tenant_id": src_key,
                "prefixes": prefs,
                "lens": lens,
                "commons": commons,
            }
            del d, prev_s
            os.environ.pop("NITRO_KV_CONFORMAL_ROUTER", None)
            # Baseline runners never read env; router runners require env=1 exactly like original run_arm_clean
            for group, key, (base_kind, arm_kind) in arm_specs:
                if arm_kind == "baseline":
                    os.environ.pop("NITRO_KV_CONFORMAL_ROUTER", None)
                else:
                    os.environ["NITRO_KV_CONFORMAL_ROUTER"] = "1"
                runners[(group, key)].run_one(t)
            del t, prefs
            traj_count_loaded += 1
    finally:
        if prev_env is None:
            os.environ.pop("NITRO_KV_CONFORMAL_ROUTER", None)
        else:
            os.environ["NITRO_KV_CONFORMAL_ROUTER"] = prev_env

    results = {
        "corpus_root_basename": corpus_root.name,
        "live_routing_sha256": __import__("hashlib").sha256(live_routing_path.read_bytes()).hexdigest(),
        "allowed_banks_count_after_removing_private_prefix_banks": len(clean_allowed),
        "allowed_banks_list": sorted(clean_allowed),
        "live_py_bank_value": live_py_bank,
        "allowed_banks_never_contains_control": ("control" not in clean_allowed),
        "trajectory_loading": {
            "staged_traj_files_total_found_in_corpus": len(traj_files),
            "unreadable_json_files": n_unreadable,
            "unreadable_details": unreadable_details,
            "trajectories_with_ge1_model_prefix_replayed": traj_count_loaded,
            "total_model_request_prefixes_replayed": sum(st["total_model_request_prefixes"] for st in per_dir.values()),
            "per_source_directory": dict(sorted(per_dir.items())),
        },
        "prefix_extraction_rule": "all indices i where messages[i].role == 'assistant' and i >= 1; prefix = messages[:i] (model request before that assistant generation)",
        "session_and_clock_assumptions": "session_key = unique trajectory id (source/run/iid), tenant_id = source/run; fake offline monotonic clock advances 1.0s per model turn; predicted_output_tokens=1024 default, kv_rehydration_penalty_tokens_equiv=1500.0, hysteresis_margin=0.15, cooldown_after_switch_s=20.0 (RouterConfig defaults except banks mapped to live PY_BANK and r11)",
        "full_kv_conformal_calibration_source": calibration_source,
        "live_baseline_exact": {},
        "ablation_no_swe_pin": {
            "warning": "DIAGNOSTIC ABLATION ONLY — NOT live routing.py choose(): live choose() already contains an is_swe_context -> PY_BANK pin so its real trajectory flip rate on these mini-swe trajectories is 0. This ablation disables only those 2 lines in an in-memory copy to measure cache-bust behavior of unpinned keyword routing on real prefixes.",
            "ablation_replaced_block_occurrences": n_replaced,
        },
    }
    results["live_baseline_exact"]["baseline_live_choose"] = runners[("live_base", "baseline_live_choose")].summary()
    results["live_baseline_exact"]["sticky_router"] = runners[("live_base", "sticky_router")].summary()
    results["live_baseline_exact"]["full_kv_conformal_router"] = runners[("live_base", "full_kv_conformal_router")].summary()
    results["ablation_no_swe_pin"]["ablation_baseline_choose"] = runners[("ab_base", "ablation_baseline_choose")].summary()
    results["ablation_no_swe_pin"]["sticky_router"] = runners[("ab_base", "sticky_router")].summary()
    results["ablation_no_swe_pin"]["full_kv_conformal_router"] = runners[("ab_base", "full_kv_conformal_router")].summary()

    # Per-source baseline live flip counts for denominators
    results["live_baseline_exact"]["baseline_live_choose_note"] = (
        "Exact live choose() from read-only routing.py; measured on real mini-swe prefixes (already SWE-pinned in live router)."
    )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", default="", help="Root containing <tag>/payload/<run>/<iid>/*.traj.json (skip replay 1 if omitted)")
    ap.add_argument("--live-routing", default="", help="Read-only live routing.py path (required when --corpus-dir given)")
    ap.add_argument("--live-lanes-json", default="", help="JSON file with live lanes list (or {'lanes': [...]})")
    ap.add_argument("--out", default=str(PKG_DIR / "offline_replay.json"))
    args = ap.parse_args()

    conformal = {}
    file_specs = [
        ("primary_non_empty_policy", "paired_primary_non_empty.json"),
        ("primary_all_graded_sensitivity_policy", "paired_primary_all_graded_sensitivity.json"),
        ("small_fair_contrast_non_empty_policy", "paired_small_fair_non_empty.json"),
    ]
    for key, fn in file_specs:
        pts, meta = load_points(SCRIPT_DIR / fn)
        conformal[key] = {
            "data_file": f"replay/{fn}",
            "meta": meta,
            "results": run_conformal_splits(pts, n_splits=200, seed=DEFAULT_SEED, alphas=ALPHAS),
        }

    out = {
        "conformal_risk_control_200_splits": conformal,
        "exact_minimum_calibration_n_for_zero_drops": {str(a): exact_min_n_for_alpha(a) for a in ALPHAS},
    }
    if args.corpus_dir and args.live_routing and args.live_lanes_json:
        lanes_obj = json.loads(Path(args.live_lanes_json).read_text())
        live_lanes = lanes_obj["lanes"] if isinstance(lanes_obj, dict) and "lanes" in lanes_obj else lanes_obj
        out["trajectory_prefix_replay"] = run_prefix_replay(
            Path(args.corpus_dir), Path(args.live_routing), live_lanes
        )
    elif not args.corpus_dir:
        # Preserve existing trajectory_prefix_replay section if file already exists and no corpus passed
        old_p = Path(args.out)
        if old_p.exists():
            old = json.loads(old_p.read_text())
            if "trajectory_prefix_replay" in old:
                out["trajectory_prefix_replay"] = old["trajectory_prefix_replay"]

    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({Path(args.out).stat().st_size} bytes)")


if __name__ == "__main__":
    main()
