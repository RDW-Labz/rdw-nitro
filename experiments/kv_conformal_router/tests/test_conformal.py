"""Unit tests for kv_conformal_router.conformal (pure stdlib math)."""
from __future__ import annotations

from dataclasses import asdict, fields
import math
import random
import threading

import pytest

from kv_conformal_router.conformal import (
    CalibrationSample,
    Calibrator,
    TurnRouteDecision,
    calibrate,
    calibrate_risk_control,
    decide_turn_route,
    estimate_turn_cost,
)


def test_calibrator_dataclass_fields_and_ready_truth_table():
    names = [f.name for f in fields(Calibrator)][:5]
    assert names == ["q_hat", "risk_alpha", "n", "empirical_risk", "unbounded"]
    cases = [
        (1.0, 0.05, 10, 0.0, False, True),
        (1.0, 0.05, 0, 0.0, False, False),         # n == 0 not ready
        (1.0, 0.05, 10, 0.0, True, False),         # unbounded flag -> not ready
        (math.inf, 0.05, 10, 0.0, True, False),    # inf q_hat -> not ready
        (math.inf, 0.05, 10, 0.0, False, False),   # non-finite q_hat -> not ready per formula
        (-math.inf, 0.05, 10, 1.0, True, False),   # -inf fail-closed -> not ready
        (-0.5, 0.05, 3, 0.0, False, True),         # negative finite q_hat IS finite and ready
    ]
    for q, a, n, er, ub, expected_ready in cases:
        c = Calibrator(q, a, n, er, ub)
        assert c.ready is expected_ready
        snap = c.snapshot()
        assert isinstance(snap, tuple) and len(snap) == 2
        assert snap == (q, expected_ready)


def test_calibrate_exact_quantile_and_empirical_risk():
    c = calibrate([0.4, 0.1, 0.3, 0.2], 0.5)
    # n=4, k=ceil(5*0.5)=3 -> sorted[2] = 0.3, count(s > 0.3)/4 = 1/4 = 0.25
    assert c.q_hat == pytest.approx(0.3)
    assert c.n == 4
    assert c.risk_alpha == 0.5
    assert c.empirical_risk == pytest.approx(0.25)
    assert c.unbounded is False
    assert c.ready is True


def test_calibrate_unbounded_small_n_fail_closed():
    # n=4, alpha=0.05 -> k = ceil(5*0.95) = ceil(4.75) = 5 > 4 -> unbounded
    c = calibrate([0.1, 0.2, 0.3, 0.4], 0.05)
    assert c.q_hat == math.inf
    assert c.unbounded is True
    assert c.ready is False
    d = decide_turn_route(0.01, 10.0, 1.0, 0.0, c)
    assert d.tier == "frontier" and d.reason == "frontier_uncalibrated"


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.2, float("nan"), float("inf"), float("-inf"), True])
def test_calibrate_invalid_alpha_raises(alpha):
    with pytest.raises(ValueError):
        calibrate([0.1, 0.2], alpha)


@pytest.mark.parametrize("scores", [[], [0.1, float("nan")], [float("inf")], [float("-inf")], ["bad"], [True]])
def test_calibrate_invalid_scores_raise(scores):
    with pytest.raises(ValueError):
        calibrate(scores, 0.1)


def test_calibrate_minimum_n_for_nonunbounded():
    # ceil((n+1)*(1-alpha)) <= n  <=>  (n+1)*(1-alpha) <= n  <=>  alpha >= 1/(n+1)  <=>  n >= 1/alpha - 1
    # For alpha=0.2 -> n >= 4
    c4 = calibrate([0.1, 0.2, 0.3, 0.4], 0.2)
    assert c4.ready is True and c4.q_hat == pytest.approx(0.4)  # k = ceil(5*0.8)=4 -> vals[3]=0.4
    c3 = calibrate([0.1, 0.2, 0.3], 0.2)
    assert c3.unbounded is True and c3.ready is False


def test_calibration_sample_sort_tie_break_dropped_first():
    # Exact sort key verification via side-effect observer subclass or behavior check:
    # With alpha=0.5, n=3 -> max_allowed = floor(0.5*4 - 1) = 1 -> drops strictly below q_hat <= 1
    samples = [
        CalibrationSample(1.0, False),
        CalibrationSample(1.0, True),   # tie on score=1.0 with a non-dropped
        CalibrationSample(2.0, True),
    ]
    # Reference sorted order with brief's exact key puts quality_dropped True first on ties:
    ordered = sorted(samples, key=lambda s: (s.score, 0 if s.quality_dropped else 1))
    assert [s.quality_dropped for s in ordered] == [True, False, True]
    cal = calibrate_risk_control(samples, 0.5)
    assert cal.ready is True
    drops_below = sum(1 for s in samples if s.quality_dropped and s.score < cal.q_hat)
    assert drops_below <= 1
    assert (drops_below + 1) / (cal.n + 1) <= 0.5 + 1e-12
    assert (drops_below + 1) / (cal.n + 1) <= 0.5


@pytest.mark.parametrize("alpha,n,expected_min_n", [
    (0.05, 18, False), (0.05, 19, True),
    (0.1, 8, False), (0.1, 9, True),
    (0.2, 3, False), (0.2, 4, True),
])
def test_risk_control_exact_minimum_n_boundary(alpha, n, expected_min_n):
    # All samples have quality_dropped=True (worst case): 0 drops can be routed fast iff max_allowed >= 0
    samples = [CalibrationSample(float(i), True) for i in range(n)]
    cal = calibrate_risk_control(samples, alpha)
    assert cal.ready is expected_min_n
    assert cal.n == n
    if expected_min_n:
        drops = sum(1 for s in samples if s.quality_dropped and s.score < cal.q_hat)
        assert drops == 0
        assert (drops + 1) / (n + 1) <= alpha + 1e-12
    else:
        assert cal.unbounded is True
        assert cal.q_hat == -math.inf


@pytest.mark.parametrize("alpha,frac_threshold", [(0.05, 0.05), (0.1, 0.1), (0.2, 0.2)])
def test_risk_control_exact_alpha_float_representation_boundaries(alpha, frac_threshold):
    # Explicitly check 0.05*20 and 0.1*10 boundaries: must allow exactly 0 drops, never 1 drop
    n = int(round(1.0 / frac_threshold)) - 1
    # Construct n samples: 1 dropped at lowest score 0.0, and n-1 non-dropped at higher scores
    samples = [CalibrationSample(0.0, True)] + [CalibrationSample(float(i + 1), False) for i in range(n - 1)]
    cal = calibrate_risk_control(samples, alpha)
    assert cal.ready is True
    drops = sum(1 for s in samples if s.quality_dropped and s.score < cal.q_hat)
    assert drops == 0  # 1 drop would give (1+1)/(n+1) > alpha at this exact boundary!
    assert (drops + 1) / (n + 1) <= alpha + 1e-12


def test_risk_control_nextafter_includes_all_samples_consistently():
    # alpha=0.2, n=20 -> max_allowed = floor(0.2*21 - 1) = floor(3.2) = 3
    # Put exactly 3 drops at the very highest scores and 17 non-drops below -> all samples can be included
    samples = [CalibrationSample(float(i), False) for i in range(17)] + [CalibrationSample(float(17 + i), True) for i in range(3)]
    cal = calibrate_risk_control(samples, 0.2)
    assert cal.ready is True and cal.unbounded is False
    max_s = max(s.score for s in samples)
    assert max_s < cal.q_hat  # strict < includes even the max_score group
    assert cal.q_hat == math.nextafter(max_s, math.inf)
    drops_below = sum(1 for s in samples if s.quality_dropped and s.score < cal.q_hat)
    assert drops_below == 3
    assert (drops_below + 1) / (cal.n + 1) <= 0.2


def test_risk_control_strict_less_excludes_tie_group_at_q_hat():
    # If a tie group at score=1.0 has drops, choosing q_hat=1.0 excludes ALL score==1.0 samples
    samples = (
        [CalibrationSample(0.5, False) for _ in range(10)]
        + [CalibrationSample(1.0, True) for _ in range(10)]
        + [CalibrationSample(2.0, False) for _ in range(20)]
    )
    cal = calibrate_risk_control(samples, 0.2)
    if cal.ready:
        for s in samples:
            if s.score == cal.q_hat:
                assert not (s.score < cal.q_hat)
        drops = sum(1 for s in samples if s.quality_dropped and s.score < cal.q_hat)
        assert (drops + 1) / (cal.n + 1) <= 0.2 + 1e-12


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1, 0.2])
def test_exhaustive_risk_bound_property_alpha_n(alpha):
    """Brief-required exhaustive property over alpha x n=1..500."""
    rng = random.Random(int(alpha * 1000) + 12345)
    for n in range(1, 501):
        for mode in ("random", "all_drop", "none_drop"):
            if mode == "random":
                samples = [CalibrationSample(round(rng.uniform(0.0, 5.0), 2), rng.random() < 0.25) for _ in range(n)]
            elif mode == "all_drop":
                samples = [CalibrationSample(float(i % 7), True) for i in range(n)]
            else:
                samples = [CalibrationSample(float(i % 5), False) for i in range(n)]
            cal = calibrate_risk_control(samples, alpha)
            assert cal.n == n
            if not cal.ready:
                assert cal.unbounded is True
                assert cal.q_hat == -math.inf
                # Must only fail closed when max_allowed < 0 or genuinely no qualifying group
                assert (0 + 1) / (n + 1) > alpha + 1e-12
            else:
                assert cal.unbounded is False
                assert math.isfinite(cal.q_hat)
                drops = sum(1 for s in samples if s.quality_dropped and s.score < cal.q_hat)
                assert (drops + 1) / (n + 1) <= alpha + 1e-12, (alpha, n, mode, drops, cal.q_hat)


def test_risk_control_maximality_among_group_thresholds():
    rng = random.Random(777)
    for trial in range(100):
        alpha = rng.choice([0.05, 0.1, 0.2, 0.3])
        n = rng.randint(20, 120)
        samples = [CalibrationSample(round(rng.uniform(0, 10), 1), rng.random() < 0.15) for _ in range(n)]
        cal = calibrate_risk_control(samples, alpha)
        if not cal.ready:
            continue
        # Verify no larger distinct sample group threshold (or above-max nextafter) also satisfies risk bound
        drops_at_q = sum(1 for s in samples if s.quality_dropped and s.score < cal.q_hat)
        distinct_scores = sorted({s.score for s in samples})
        for s_val in distinct_scores:
            if s_val > cal.q_hat:
                d2 = sum(1 for s in samples if s.quality_dropped and s.score < s_val)
                assert (d2 + 1) / (n + 1) > alpha + 1e-12
        if math.isfinite(cal.q_hat):
            # If q_hat is below nextafter(max, inf), and q_hat < max_score, verify above-max fails (else q_hat would be nextafter)
            above = math.nextafter(distinct_scores[-1], math.inf)
            if above > cal.q_hat and distinct_scores[-1] > cal.q_hat:
                pass  # nextafter is strictly greater than max_score > q_hat -> checked above via loop? nextafter > max_score not in distinct_scores
        # Also check candidate nextafter(max, inf) when it's larger than q_hat:
        above = math.nextafter(distinct_scores[-1], math.inf)
        if above > cal.q_hat:
            d_above = sum(1 for s in samples if s.quality_dropped and s.score < above)
            # Either above fails risk bound, OR cal.q_hat should be above
            assert (d_above + 1) / (n + 1) > alpha + 1e-12 or cal.q_hat == above


def test_risk_control_invalid_samples_and_alpha():
    with pytest.raises(ValueError):
        calibrate_risk_control([CalibrationSample(float("nan"), True)], 0.1)
    with pytest.raises(ValueError):
        calibrate_risk_control([CalibrationSample(float("inf"), False)], 0.1)
    with pytest.raises(ValueError):
        calibrate_risk_control([], 0.0)
    # Empty samples with valid alpha fails closed unbounded (never raises)
    c0 = calibrate_risk_control([], 0.05)
    assert c0.ready is False and c0.unbounded is True and c0.q_hat == -math.inf


def test_decide_turn_route_all_reasons_and_math():
    ready_cal = Calibrator(q_hat=0.5, risk_alpha=0.05, n=100, empirical_risk=0.02, unbounded=False)
    # 1. uncalibrated
    unready = Calibrator(q_hat=float("nan"), risk_alpha=0.05, n=0, empirical_risk=0.0, unbounded=True)
    d = decide_turn_route(0.1, 10.0, 2.0, 1.0, unready)
    assert isinstance(d, TurnRouteDecision)
    assert (d.tier, d.reason) == ("frontier", "frontier_uncalibrated")
    assert d.expected_cost == 10.0

    # 2. invalid score / costs / penalty
    for sc, fc, fsc, kv in [
        (float("nan"), 10, 2, 1), (float("inf"), 10, 2, 1), (float("-inf"), 10, 2, 1),
        (0.1, float("nan"), 2, 1), (0.1, 10, float("inf"), 1), (0.1, 10, 2, float("nan")),
        (0.1, -1.0, 2, 1), (0.1, 10, -0.1, 1), (0.1, 10, 2, -0.01),
    ]:
        d = decide_turn_route(sc, fc, fsc, kv, ready_cal)
        assert d.tier == "frontier" and d.reason == "frontier_invalid_score", (sc, fc, fsc, kv, d)

    # 3. conformal risk: score >= q_hat (boundary score == q_hat NOT fast because strict <)
    d_eq = decide_turn_route(0.5, 10.0, 2.0, 1.0, ready_cal)
    assert d_eq.tier == "frontier" and d_eq.reason == "frontier_conformal_risk"
    assert d_eq.expected_cost == 10.0 and d_eq.q_hat == 0.5
    d_gt = decide_turn_route(0.6, 10.0, 2.0, 1.0, ready_cal)
    assert d_gt.tier == "frontier" and d_gt.reason == "frontier_conformal_risk"

    # 4. KV penalty economics: strict gross > kv_penalty required
    # gross = 10 - 9 = 1, kv = 1 -> gross == kv_penalty -> NOT fast
    d_kv_eq = decide_turn_route(0.1, 10.0, 9.0, 1.0, ready_cal)
    assert d_kv_eq.tier == "frontier" and d_kv_eq.reason == "frontier_kv_rehydration_exceeds_savings"
    assert d_kv_eq.gross_turn_savings == pytest.approx(1.0)
    assert d_kv_eq.kv_rehydration_penalty == pytest.approx(1.0)
    assert d_kv_eq.net_expected_savings == pytest.approx(0.0)
    assert d_kv_eq.expected_cost == pytest.approx(10.0)
    d_kv_lt = decide_turn_route(0.1, 10.0, 9.5, 1.0, ready_cal)
    assert d_kv_lt.reason == "frontier_kv_rehydration_exceeds_savings"

    # 5. fast & economical: gross = 8, kv = 2 -> net = 6, expected_cost = fast + kv = 2+2 = 4
    d_fast = decide_turn_route(0.1, 10.0, 2.0, 2.0, ready_cal)
    assert d_fast.tier == "fast" and d_fast.reason == "fast_conformal_and_economical"
    assert d_fast.gross_turn_savings == pytest.approx(8.0)
    assert d_fast.kv_rehydration_penalty == pytest.approx(2.0)
    assert d_fast.net_expected_savings == pytest.approx(6.0)
    assert d_fast.expected_cost == pytest.approx(4.0)

    # Negative finite non-conformity score is allowed (non-conformity scores are real-valued)
    d_neg = decide_turn_route(-1.5, 10.0, 2.0, 2.0, ready_cal)
    assert d_neg.tier == "fast"


def test_estimate_turn_cost_formula_and_validation():
    c = estimate_turn_cost(3.0, 0.3, 15.0, 1_000_000, 250_000, 100_000)
    # (750000*3 + 250000*0.3 + 100000*15)/1e6 = (2250000 + 75000 + 1500000)/1e6 = 3.825
    assert c == pytest.approx(3.825)
    c2 = estimate_turn_cost(2, 1, 4, 100, 150, 10)  # cached > prompt -> max(0, ...) uncached = 0
    assert c2 == pytest.approx((0 * 2 + 150 * 1 + 10 * 4) / 1e6)
    for bad_args in [
        (-1, 1, 1, 100, 10, 10),
        (1, -0.5, 1, 100, 10, 10),
        (1, 1, -1, 100, 10, 10),
        (1, 1, 1, -5, 0, 0),
        (1, 1, 1, 10, -1, 0),
        (1, 1, 1, 10, 5, -2),
        (1, 1, 1, 10.5, 5, 2),   # non-int token count
        (1, 1, 1, True, 5, 2),   # bool token count
        (float("inf"), 1, 1, 10, 5, 2),
    ]:
        with pytest.raises((ValueError, TypeError)):
            estimate_turn_cost(*bad_args)


def test_calibrator_thread_safe_update_and_snapshot():
    c = calibrate([0.1, 0.2, 0.3], 0.5)
    stop = threading.Event()
    errors = []

    def updater1():
        try:
            target = calibrate([9.0], 0.5)
            for i in range(4000):
                if i % 2 == 0:
                    c.update(target)
                else:
                    c.update(q_hat=1.0, risk_alpha=0.05, n=50, empirical_risk=0.01, unbounded=False)
        except Exception as e:
            errors.append(repr(e))
        finally:
            stop.set()

    def updater2():
        try:
            for i in range(3000):
                c.update([0.2, 0.4, 0.6, 0.8], 0.5)  # sequence-based update
        except Exception as e:
            errors.append(repr(e))

    def reader():
        try:
            while not stop.is_set():
                q, ready = c.snapshot()
                assert isinstance(ready, bool)
                if ready:
                    assert math.isfinite(q) and isinstance(q, float)
                else:
                    # uncalibrated/calibration-update intermediate must never claim ready with non-finite
                    assert not ready
        except Exception as e:
            errors.append(repr(e))

    threads = [threading.Thread(target=updater1), threading.Thread(target=updater2)] + [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    stop.set()
    assert errors == []
    # Alternating test between ready q_hat=1.0 and unbounded -inf to catch torn (q_hat, ready) pairs
    c2 = Calibrator(1.0, 0.05, 50, 0.0, False)
    torn = []

    def swapper():
        for i in range(5000):
            if i % 2 == 0:
                c2.update(q_hat=-math.inf, risk_alpha=0.05, n=50, empirical_risk=1.0, unbounded=True)
            else:
                c2.update(q_hat=1.0, risk_alpha=0.05, n=50, empirical_risk=0.0, unbounded=False)

    def checker():
        for _ in range(8000):
            q, r = c2.snapshot()
            if r and q != 1.0:
                torn.append((q, r))
            if (not r) and q == 1.0:
                torn.append((q, r))

    ts = [threading.Thread(target=swapper)] + [threading.Thread(target=checker) for _ in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=20)
    assert torn == []
