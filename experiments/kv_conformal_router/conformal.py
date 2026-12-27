"""Conformal risk control primitives for KV-aware tier routing (pure stdlib).

Conformal marginal risk-control bound
-------------------------------------
For `calibrate_risk_control`, a calibration point `s` is routed fast iff `s.score < q_hat`
(strict `<`, matching `decide_turn_route`). Its upper conformal risk estimate is
`(drops(q_hat) + 1) / (n + 1)` where `drops(q_hat) = count(s.quality_dropped and s.score < q_hat)`.
We require `(drops(q_hat) + 1) / (n + 1) <= risk_alpha` — i.e. a MARGINAL bound on the
joint event `P(routed_fast AND quality_dropped)` under exchangeability, NOT a conditional
precision guarantee `P(quality_dropped | routed_fast)`.

Exact rational arithmetic (`fractions.Fraction(str(risk_alpha))`) is used for threshold
selection so decimal boundaries such as `alpha=0.05, n=19` (`0.05*20 - 1 == 0`) never suffer
binary float rounding error (`0.05*20` vs `0.9999999999999999` class bugs). Minimum calibration
size for 0 allowed drops is `N_min = ceil(1/risk_alpha) - 1`:
`alpha=0.05 -> N_min=19`, `alpha=0.10 -> N_min=9`, `alpha=0.20 -> N_min=4`.
When `max_allowed < 0` or calibration is empty, returns `q_hat=-math.inf, unbounded=True`
(`ready=False`) so callers fail closed to the frontier tier.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
import threading
from typing import Sequence


@dataclass
class CalibrationSample:
    score: float
    quality_dropped: bool


@dataclass
class Calibrator:
    q_hat: float
    risk_alpha: float
    n: int
    empirical_risk: float
    unbounded: bool = False
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False, compare=False)

    def __post_init__(self):
        with self._lock:
            self.q_hat = float(self.q_hat)
            self.risk_alpha = float(self.risk_alpha)
            self.n = int(self.n)
            self.empirical_risk = float(self.empirical_risk)
            self.unbounded = bool(self.unbounded)

    def _ready_unlocked(self) -> bool:
        return bool(self.n > 0 and not self.unbounded and math.isfinite(self.q_hat))

    @property
    def ready(self) -> bool:
        with self._lock:
            return self._ready_unlocked()

    def snapshot(self) -> tuple[float, bool]:
        """Atomic consistent read of `(q_hat, ready)` under the instance lock."""
        with self._lock:
            return (self.q_hat, self._ready_unlocked())

    def _copy_fields_unlocked_from(self, other: "Calibrator") -> None:
        with other._lock:
            vals = (other.q_hat, other.risk_alpha, other.n, other.empirical_risk, other.unbounded)
        with self._lock:
            self.q_hat = float(vals[0])
            self.risk_alpha = float(vals[1])
            self.n = int(vals[2])
            self.empirical_risk = float(vals[3])
            self.unbounded = bool(vals[4])

    def update(self, source=None, risk_alpha: float | None = None, **fields) -> "Calibrator":
        """Thread-safe update.

        Supported forms:
          - `update(other_calibrator)` — copy another Calibrator atomically
          - `update(scores, risk_alpha=...)` — recalibrate via `calibrate`
          - `update(samples=[CalibrationSample...])` — recalibrate via `calibrate_risk_control`
          - `update(q_hat=..., risk_alpha=..., n=..., empirical_risk=..., unbounded=...)` — set fields atomically
        """
        if isinstance(source, Calibrator):
            self._copy_fields_unlocked_from(source)
            return self
        samples_arg = fields.pop("samples", None)
        if samples_arg is not None:
            alpha = float(risk_alpha) if risk_alpha is not None else float(fields.get("risk_alpha", self.risk_alpha))
            c = calibrate_risk_control(samples_arg, alpha)
            self._copy_fields_unlocked_from(c)
            return self
        if source is not None:
            if isinstance(source, (str, bytes)):
                raise ValueError("scores must be a sequence of finite numbers, not str")
            alpha = float(risk_alpha) if risk_alpha is not None else float(self.risk_alpha)
            c = calibrate(list(source), alpha)
            self._copy_fields_unlocked_from(c)
            return self
        with self._lock:
            if "q_hat" in fields:
                self.q_hat = float(fields["q_hat"])
            if "risk_alpha" in fields:
                self.risk_alpha = float(fields["risk_alpha"])
            if "n" in fields:
                self.n = int(fields["n"])
            if "empirical_risk" in fields:
                self.empirical_risk = float(fields["empirical_risk"])
            if "unbounded" in fields:
                self.unbounded = bool(fields["unbounded"])
        return self


def _validate_alpha(risk_alpha) -> float:
    if isinstance(risk_alpha, bool) or not isinstance(risk_alpha, (int, float)):
        raise ValueError(f"risk_alpha must be a finite float in (0, 1), got {risk_alpha!r}")
    a = float(risk_alpha)
    if not math.isfinite(a) or not (0.0 < a < 1.0):
        raise ValueError(f"risk_alpha must be finite and in (0, 1), got {risk_alpha!r}")
    return a


@dataclass(frozen=True)
class TurnRouteDecision:
    tier: str
    reason: str
    q_hat: float
    gross_turn_savings: float
    kv_rehydration_penalty: float
    net_expected_savings: float
    expected_cost: float


def calibrate(scores: Sequence[float], risk_alpha: float) -> Calibrator:
    alpha = _validate_alpha(risk_alpha)
    try:
        raw_list = list(scores)
    except TypeError as exc:
        raise ValueError("scores must be a non-empty sequence of finite floats") from exc
    if not raw_list:
        raise ValueError("scores must be non-empty")
    vals: list[float] = []
    for x in raw_list:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError(f"score must be a finite number, got {x!r}")
        f = float(x)
        if not math.isfinite(f):
            raise ValueError(f"score must be finite (no NaN/Inf), got {x!r}")
        vals.append(f)
    vals.sort()
    n = len(vals)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k < 1:
        k = 1
    if k > n:
        q_hat = math.inf
        return Calibrator(
            q_hat=q_hat, risk_alpha=alpha, n=n,
            empirical_risk=sum(1 for v in vals if v > q_hat) / n,
            unbounded=True,
        )
    q_hat = vals[k - 1]
    return Calibrator(
        q_hat=q_hat, risk_alpha=alpha, n=n,
        empirical_risk=sum(1 for v in vals if v > q_hat) / n,
        unbounded=False,
    )


def calibrate_risk_control(samples: Sequence[CalibrationSample], risk_alpha: float) -> Calibrator:
    alpha = _validate_alpha(risk_alpha)
    if samples is None:
        raise ValueError("samples must not be None")
    items: list[CalibrationSample] = []
    for s in samples:
        sc = s.score if isinstance(s, CalibrationSample) else (s.get("score") if isinstance(s, dict) else None)
        qd = s.quality_dropped if isinstance(s, CalibrationSample) else (s.get("quality_dropped") if isinstance(s, dict) else None)
        if isinstance(sc, bool) or not isinstance(sc, (int, float)) or not math.isfinite(float(sc)):
            raise ValueError(f"CalibrationSample.score must be finite, got {sc!r}")
        items.append(CalibrationSample(float(sc), bool(qd)))

    n = len(items)
    alpha_frac = Fraction(str(alpha))  # exact decimal rational (e.g. Fraction('0.05') == 1/20)
    max_allowed = math.floor(alpha_frac * (n + 1) - 1)  # exact floor of Fraction

    if n == 0 or max_allowed < 0:
        total_drops = sum(1 for s in items if s.quality_dropped)
        er = (total_drops / n) if n else 0.0
        return Calibrator(q_hat=-math.inf, risk_alpha=alpha, n=n, empirical_risk=er, unbounded=True)

    # Brief-mandated sort: score ascending, quality_dropped True FIRST on ties
    ordered = sorted(items, key=lambda s: (s.score, 0 if s.quality_dropped else 1))

    # Walk ascending distinct score groups, tracking cumulative drops strictly below group score
    best_q: float | None = None
    best_drops = 0
    drops_before = 0
    i = 0
    max_score = ordered[-1].score
    while i < n:
        gscore = ordered[i].score
        j = i
        gdrops = 0
        while j < n and ordered[j].score == gscore:
            if ordered[j].quality_dropped:
                gdrops += 1
            j += 1
        # Candidate threshold lambda = gscore: samples with score < gscore route fast -> drops_before
        if drops_before <= max_allowed and Fraction(drops_before + 1, n + 1) <= alpha_frac:
            best_q = gscore
            best_drops = drops_before
        drops_before += gdrops
        i = j

    # Above-max candidate: strict `< math.nextafter(max_score, inf)` includes ALL finite <= max_score samples
    above_q = math.nextafter(max_score, math.inf)
    if drops_before <= max_allowed and Fraction(drops_before + 1, n + 1) <= alpha_frac:
        best_q = above_q
        best_drops = drops_before

    if best_q is None:
        total_drops = sum(1 for s in items if s.quality_dropped)
        return Calibrator(q_hat=-math.inf, risk_alpha=alpha, n=n,
                          empirical_risk=total_drops / n, unbounded=True)

    # Internal exact verification of both strict-< empirical count and fractional bound
    actual_drops = sum(1 for s in items if s.quality_dropped and s.score < best_q)
    assert actual_drops == best_drops
    assert Fraction(actual_drops + 1, n + 1) <= alpha_frac
    return Calibrator(
        q_hat=best_q, risk_alpha=alpha, n=n,
        empirical_risk=actual_drops / n, unbounded=False,
    )


def _is_bad_number(x) -> bool:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return True
    return not math.isfinite(float(x))


def decide_turn_route(
    non_conformity_score,
    frontier_turn_cost,
    fast_turn_cost,
    kv_rehydration_penalty,
    calibrator: Calibrator,
) -> TurnRouteDecision:
    """Decide `"fast"` vs `"frontier"` tier with conformal risk + KV rehydration economics."""
    q_hat, ready = calibrator.snapshot()

    def _safe_diff(a, b):
        try:
            fa, fb = float(a), float(b)
            if math.isfinite(fa) and math.isfinite(fb):
                return fa - fb
        except (TypeError, ValueError):
            pass
        return float("nan")

    def _safe_f(x):
        try:
            fx = float(x)
            return fx
        except (TypeError, ValueError):
            return float("nan")

    gross = _safe_diff(frontier_turn_cost, fast_turn_cost)
    kv = _safe_f(kv_rehydration_penalty)
    net = _safe_diff(gross, kv)

    if not ready:
        return TurnRouteDecision(
            tier="frontier", reason="frontier_uncalibrated", q_hat=q_hat,
            gross_turn_savings=gross, kv_rehydration_penalty=kv,
            net_expected_savings=net, expected_cost=_safe_f(frontier_turn_cost),
        )

    invalid = (
        _is_bad_number(non_conformity_score)
        or _is_bad_number(frontier_turn_cost)
        or _is_bad_number(fast_turn_cost)
        or _is_bad_number(kv_rehydration_penalty)
        or float(frontier_turn_cost) < 0.0
        or float(fast_turn_cost) < 0.0
        or float(kv_rehydration_penalty) < 0.0
    )
    if invalid:
        return TurnRouteDecision(
            tier="frontier", reason="frontier_invalid_score", q_hat=q_hat,
            gross_turn_savings=gross, kv_rehydration_penalty=kv,
            net_expected_savings=net, expected_cost=_safe_f(frontier_turn_cost),
        )

    score = float(non_conformity_score)
    fc = float(frontier_turn_cost)
    fsc = float(fast_turn_cost)
    kv_f = float(kv_rehydration_penalty)
    gross_f = fc - fsc
    net_f = gross_f - kv_f

    if not (score < q_hat):
        return TurnRouteDecision(
            tier="frontier", reason="frontier_conformal_risk", q_hat=q_hat,
            gross_turn_savings=gross_f, kv_rehydration_penalty=kv_f,
            net_expected_savings=net_f, expected_cost=fc,
        )
    if not (gross_f > kv_f):
        return TurnRouteDecision(
            tier="frontier", reason="frontier_kv_rehydration_exceeds_savings", q_hat=q_hat,
            gross_turn_savings=gross_f, kv_rehydration_penalty=kv_f,
            net_expected_savings=net_f, expected_cost=fc,
        )
    return TurnRouteDecision(
        tier="fast", reason="fast_conformal_and_economical", q_hat=q_hat,
        gross_turn_savings=gross_f, kv_rehydration_penalty=kv_f,
        net_expected_savings=net_f, expected_cost=fsc + kv_f,
    )


def estimate_turn_cost(uncached_input_per_m, cached_input_per_m, output_per_m,
                       prompt_tokens, cached_prompt_tokens, output_tokens) -> float:
    """Estimate per-turn cost: uncached*price + cached*price + output*price (prices per 1M tokens).

    Token counts must be non-negative integers (bool rejected); prices must be non-negative finite numbers.
    """
    prices = []
    for p, name in ((uncached_input_per_m, "uncached_input_per_m"),
                    (cached_input_per_m, "cached_input_per_m"),
                    (output_per_m, "output_per_m")):
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(float(p)) or float(p) < 0:
            raise ValueError(f"{name} must be a non-negative finite number, got {p!r}")
        prices.append(float(p))
    toks = []
    for t, name in ((prompt_tokens, "prompt_tokens"),
                    (cached_prompt_tokens, "cached_prompt_tokens"),
                    (output_tokens, "output_tokens")):
        if isinstance(t, bool) or not isinstance(t, int) or t < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {t!r}")
        toks.append(t)
    prompt_t, cached_t, out_t = toks
    uncached_t = max(0, prompt_t - cached_t)
    u_price, c_price, o_price = prices
    return (uncached_t * u_price + cached_t * c_price + out_t * o_price) / 1_000_000.0
