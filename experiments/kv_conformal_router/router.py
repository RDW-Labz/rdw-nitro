"""KV-rehydration-aware, conformal risk-controlled sticky lane/bank router (pure stdlib).

Never imports a production router at module import time. Callers pass:
  * `base_choose(messages) -> str` — pluggable existing router (e.g. live `choose`) adapter
  * `allowed_banks` — explicit set of installed bank names (every returned `.bank` ∈ `allowed_banks`)

Default-off policy (`enabled`):
  Router is active iff BOTH `RouterConfig.enabled` is True (explicitly passed by caller) AND env
  `NITRO_KV_CONFORMAL_ROUTER` is explicitly set to `"1"`. Neither env alone nor `enabled=True` alone
  activates it — double fail-safe gate, default off everywhere. When disabled, `choose_turn` returns
  `base_choose(messages)` byte-identically (validated against `allowed_banks`) with
  `reason="router_disabled_base_choose"`.

Turn cost units:
  Costs are expressed in uncached-prefill-token-equivalents (`cost_model` ratios default:
  cached read = 0.1× token weight, output = 1.0× token weight), commensurable with
  `RouterConfig.kv_rehydration_penalty_tokens_equiv` (default 1500.0). Frontier/fast per-token
  weights default to `1.5` and `1.0` respectively (constructor kwargs), or explicit
  `frontier_turn_cost` / `fast_turn_cost` can be passed per call. On a bank switch, all prompt
  tokens on the target bank are treated as cold (bank-keyed prefix cache is not shared across
  banks) and `kv_rehydration_penalty_tokens_equiv` is charged in the switch gate.

Sticky + conformal policy (full arm, `sticky_only=False`):
  * Explicit `explicit_specialist` wins (`reason="explicit_specialist"`) when
    `explicit_header_wins=True` AND the named bank ∈ `allowed_banks` (never returns a bank not
    in `allowed_banks`, and never `'control'` unless `'control' in allowed_banks`).
  * Unpinned session: `decide_turn_route` chooses fast vs frontier tier; fast maps to
    `fast_bank` (∈ `allowed_banks` required), frontier maps to `frontier_bank` (validated
    against `allowed_banks`, else `base_choose` validated). Chosen bank is pinned in
    `StickyAffinityStore` and `(bank, ts)` tracked per session.
  * Pinned session: stays on the pinned bank unless switching TO `fast_bank` is simultaneously:
      - conformally & economically approved (`decide_turn_route(...).tier == "fast"`),
      - above hysteresis-adjusted threshold `gross_savings > kv_penalty * (1 + hysteresis_margin)`
        (strict `>`),
      - outside cooldown window (`now - last_switch_ts >= cooldown_after_switch_s`).
    Otherwise stays pinned (`switched=False`, `sticky_hit=True`).
  * Pure stickiness arm (`sticky_only=True`): pins first-turn validated `base_choose` result and
    never auto-switches a pinned session (only explicit `explicit_specialist` can override).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import threading
import time

try:
    from .conformal import Calibrator, calibrate_risk_control, decide_turn_route, estimate_turn_cost
    from .affinity import StickyAffinityStore
except ImportError:  # pragma: no cover - direct module import fallback
    from conformal import Calibrator, calibrate_risk_control, decide_turn_route, estimate_turn_cost
    from affinity import StickyAffinityStore


@dataclass
class RouterConfig:
    enabled: bool = False
    frontier_bank: str = "r11"
    fast_bank: str = "python09"
    risk_alpha: float = 0.05
    kv_rehydration_penalty_tokens_equiv: float = 1500.0
    hysteresis_margin: float = 0.15
    cooldown_after_switch_s: float = 20.0
    explicit_header_wins: bool = True


@dataclass(frozen=True)
class RouteChoice:
    bank: str
    reason: str
    q_hat: float
    gross_savings: float
    kv_rehydration_penalty: float
    net_savings: float
    sticky_hit: bool
    switched: bool


def compute_allowed_banks(banks_dir, fallback=None) -> set[str]:
    """Mirror live hybrid.py `lanes` set formula when `banks/` dir exists; graceful fallback if missing.

    Live `hybrid.py` computes:
        {x.name for x in P('banks').iterdir() if x.name.isalnum() and x.name != 'base'} | {'r11'}
    (Names with underscores or dots fail `.isalnum()`, so excluded — matching live.)
    """
    if banks_dir is not None:
        p = Path(banks_dir)
        try:
            if p.is_dir():
                names = {x.name for x in p.iterdir() if x.name.isalnum() and x.name != "base"} | {"r11"}
                if names:
                    return names
        except OSError:
            pass
    if fallback is not None:
        return {b for b in fallback if isinstance(b, str) and b}
    return set()


def _content_text(m) -> str:
    if not isinstance(m, dict):
        return ""
    c = m.get("content", "")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return ""


class KVConformalLaneRouter:
    def __init__(
        self,
        config: RouterConfig | dict | None = None,
        base_choose=None,
        allowed_banks=None,
        calibrator: Calibrator | None = None,
        affinity_store: StickyAffinityStore | None = None,
        clock=time.monotonic,
        cost_model: dict | None = None,
        score_fn=None,
        sticky_only: bool = False,
        frontier_turn_cost_weight: float = 1.5,
        fast_turn_cost_weight: float = 1.0,
        banks_dir=None,
    ):
        if config is None:
            self.config = RouterConfig()
        elif isinstance(config, dict):
            self.config = RouterConfig(**config)
        else:
            self.config = config
        self._base_choose = base_choose if base_choose is not None else (lambda msgs: self.config.frontier_bank)
        if allowed_banks is not None:
            self.allowed_banks = {b for b in allowed_banks if isinstance(b, str)}
        elif banks_dir is not None:
            self.allowed_banks = compute_allowed_banks(
                banks_dir, fallback={self.config.frontier_bank, self.config.fast_bank, "r11"}
            )
        else:
            self.allowed_banks = {self.config.frontier_bank, self.config.fast_bank, "r11"}
            self.allowed_banks.discard("")

        # Default calibrator is UNBOUNDED / not ready -> conformal gate fails closed to frontier
        self.calibrator = calibrator if calibrator is not None else calibrate_risk_control([], self.config.risk_alpha)
        self._clock = clock
        self._affinity = affinity_store if affinity_store is not None else StickyAffinityStore(clock=clock)
        self._sessions: dict[tuple[str, str], tuple[str, float]] = {}
        self._state_lock = threading.RLock()
        self._cost_model = {"cached_ratio": 0.1, "output_ratio": 1.0}
        if cost_model:
            self._cost_model.update(cost_model)
        self._score_fn = score_fn
        self._sticky_only = bool(sticky_only)
        self._fw = float(frontier_turn_cost_weight)
        self._sw = float(fast_turn_cost_weight)

    def enabled_now(self) -> bool:
        return bool(self.config.enabled) and os.environ.get("NITRO_KV_CONFORMAL_ROUTER") == "1"

    def _validated_base(self, messages, base_choose=None) -> str:
        fn = base_choose if base_choose is not None else self._base_choose
        try:
            proposed = fn(messages)
        except Exception:
            proposed = None
        if proposed == "control":
            if "control" in self.allowed_banks:
                return "control"
            proposed = "r11"
        if isinstance(proposed, str) and proposed in self.allowed_banks:
            return proposed
        if self.config.frontier_bank in self.allowed_banks:
            return self.config.frontier_bank
        if "r11" in self.allowed_banks:
            return "r11"
        for b in sorted(self.allowed_banks):
            if b != "control":
                return b
        return sorted(self.allowed_banks)[0] if self.allowed_banks else str(self.config.frontier_bank)

    def heuristic_non_conformity_score(self, messages, base_bank: str | None = None) -> float:
        """Heuristic, UNCALIBRATED difficulty proxy (NOT a calibrated conformal score by itself).

        Explicitly a hand-designed feature proxy for experiments before calibration on labels:
        base 0.5 + bounded length term + `<pr_description>` / traceback / multi-file indicators
        − bonus when `base_choose` already favors `fast_bank` − bonus for tiny simple prompts,
        clamped to `[-1.0, 2.0]`. Higher = less suitable for fast tier. Calibrate a `Calibrator`
        on held-out paired labels with the same score function before trusting conformal bounds.
        """
        texts = [_content_text(m) for m in (messages or []) if isinstance(m, dict)]
        user_texts = [_content_text(m) for m in (messages or []) if isinstance(m, dict) and m.get("role") in ("user", "tool")]
        last_u = user_texts[-1] if user_texts else (texts[-1] if texts else "")
        last_l = last_u.lower()
        all_l = "\n".join(texts).lower()
        total_chars = sum(len(t) for t in texts)

        s = 0.5
        s += min(0.3, total_chars / 60000.0)
        if "<pr_description>" in all_l:
            s += 0.12
        if "traceback" in last_l or "stack trace" in last_l:
            s += 0.10
        if all_l.count("diff --git") >= 1 or all_l.count(".py") >= 6:
            s += 0.10
        if base_bank is not None and base_bank == self.config.fast_bank:
            s -= 0.20
        if total_chars < 600:
            s -= 0.15
        return float(round(max(-1.0, min(2.0, s)), 6))

    def _model_turn_cost(self, tier: str, total_chars: int, out_tokens: int, prompt_tokens_override=None) -> float:
        if (prompt_tokens_override is not None and not isinstance(prompt_tokens_override, bool)
                and isinstance(prompt_tokens_override, (int, float))
                and math.isfinite(float(prompt_tokens_override)) and float(prompt_tokens_override) >= 0):
            tokens = max(0, int(round(float(prompt_tokens_override))))
        else:
            tokens = max(0, int(round(total_chars / 4.0)))
        w = self._fw if tier == "frontier" else self._sw
        cr = float(self._cost_model.get("cached_ratio", 0.1))
        orr = float(self._cost_model.get("output_ratio", 1.0))
        return estimate_turn_cost(
            w * 1_000_000.0, w * cr * 1_000_000.0, w * orr * 1_000_000.0,
            tokens, 0, max(0, int(out_tokens)),
        )

    def _pin_and_track(self, tenant_id: str, session_key: str, bank: str, now: float,
                       switched: bool, update_last_switch: bool = True) -> None:
        self._affinity.put(tenant_id, session_key, bank)
        key = (tenant_id, session_key)
        with self._state_lock:
            prev = self._sessions.get(key)
            if update_last_switch or prev is None:
                self._sessions[key] = (bank, now if (switched or prev is None) else prev[1])
            else:
                self._sessions[key] = (bank, prev[1])
            # Bound in-memory session tracking map deterministically
            if len(self._sessions) > 200000:
                for old_k in list(self._sessions.keys())[:10000]:
                    del self._sessions[old_k]

    def _safe_choice(self, choice: RouteChoice) -> RouteChoice:
        bank = choice.bank
        if choice.bank not in self.allowed_banks and self.allowed_banks:
            if self.config.frontier_bank in self.allowed_banks:
                bank = self.config.frontier_bank
            elif "r11" in self.allowed_banks:
                bank = "r11"
            else:
                non_ctrl = [b for b in sorted(self.allowed_banks) if b != "control"]
                bank = non_ctrl[0] if non_ctrl else sorted(self.allowed_banks)[0]
            choice = replace(choice, bank=bank, reason="fallback_allowlist_enforced")
        if choice.bank == "control" and "control" not in self.allowed_banks:
            fallback = "r11" if "r11" in self.allowed_banks else sorted(self.allowed_banks)[0]
            choice = replace(choice, bank=fallback, reason="fallback_allowlist_enforced")
        assert choice.bank in self.allowed_banks, f"router invariant violation: {choice.bank} not in allowed_banks"
        assert choice.bank != "control" or "control" in self.allowed_banks
        return choice

    def choose_turn(
        self,
        session_key,
        tenant_id,
        messages,
        explicit_specialist=None,
        estimated_uncached_prompt_tokens=None,
        predicted_output_tokens=1024,
        non_conformity_score_fn=None,
        base_choose=None,
        frontier_turn_cost=None,
        fast_turn_cost=None,
        **_extra,
    ) -> RouteChoice:
        messages = list(messages or [])
        now = float(self._clock())
        snap_q, _ready = self.calibrator.snapshot()

        # 1) Default OFF: pure passthrough to base_choose (validated against allowed_banks)
        if not self.enabled_now():
            bank = self._validated_base(messages, base_choose)
            return self._safe_choice(RouteChoice(bank, "router_disabled_base_choose", snap_q, 0.0, 0.0, 0.0, False, False))

        # 2) Explicit specialist header pin wins when configured AND installed in allowed_banks
        if explicit_specialist is not None and self.config.explicit_header_wins:
            if isinstance(explicit_specialist, str) and explicit_specialist in self.allowed_banks:
                with self._state_lock:
                    prev = self._sessions.get((tenant_id, session_key))
                switched = bool(prev is not None and prev[0] != explicit_specialist)
                self._pin_and_track(tenant_id, session_key, explicit_specialist, now, switched, update_last_switch=False)
                return self._safe_choice(RouteChoice(
                    explicit_specialist, "explicit_specialist", snap_q, 0.0, 0.0, 0.0, False, switched
                ))

        total_chars = sum(len(_content_text(m)) for m in messages)
        try:
            out_tokens = int(predicted_output_tokens)
            if out_tokens < 0:
                out_tokens = 0
        except (TypeError, ValueError):
            out_tokens = 1024

        frontier_b = (
            self.config.frontier_bank
            if self.config.frontier_bank in self.allowed_banks
            else self._validated_base(messages, base_choose)
        )
        fast_b = self.config.fast_bank if self.config.fast_bank in self.allowed_banks else None
        kv_p = float(self.config.kv_rehydration_penalty_tokens_equiv)

        raw_pin = self._affinity.get(tenant_id, session_key)
        pinned_valid = raw_pin if (isinstance(raw_pin, str) and raw_pin in self.allowed_banks) else None

        # 3) Pure stickiness-only arm
        if self._sticky_only:
            if pinned_valid is not None:
                return self._safe_choice(RouteChoice(pinned_valid, "sticky_session_pin", snap_q, 0.0, 0.0, 0.0, True, False))
            bank = self._validated_base(messages, base_choose)
            self._pin_and_track(tenant_id, session_key, bank, now, switched=False, update_last_switch=True)
            return self._safe_choice(RouteChoice(bank, "sticky_initial_pin", snap_q, 0.0, 0.0, 0.0, False, False))

        # 4) Full KV-conformal arm
        base_for_score = pinned_valid if pinned_valid is not None else self._validated_base(messages, base_choose)
        if non_conformity_score_fn is not None:
            try:
                score = float(non_conformity_score_fn(messages))
            except (TypeError, ValueError):
                score = float("nan")
        elif self._score_fn is not None:
            try:
                score = float(self._score_fn(messages))
            except (TypeError, ValueError):
                score = float("nan")
        else:
            score = self.heuristic_non_conformity_score(messages, base_for_score)

        f_cost = float(frontier_turn_cost) if frontier_turn_cost is not None else self._model_turn_cost("frontier", total_chars, out_tokens, estimated_uncached_prompt_tokens)
        s_cost = float(fast_turn_cost) if fast_turn_cost is not None else self._model_turn_cost("fast", total_chars, out_tokens, estimated_uncached_prompt_tokens)
        gross_simple = f_cost - s_cost

        if pinned_valid is None:
            # Unpinned session: conformal + KV economics chooses initial tier & pin
            dec = decide_turn_route(score, f_cost, s_cost, kv_p, self.calibrator)
            if dec.tier == "fast" and fast_b is not None:
                target = fast_b
                reason = dec.reason
            else:
                target = frontier_b if (frontier_b in self.allowed_banks) else self._validated_base(messages, base_choose)
                reason = dec.reason if dec.tier != "fast" else "frontier_fast_bank_not_allowed"
            self._pin_and_track(tenant_id, session_key, target, now, switched=False, update_last_switch=True)
            kv_shown = kv_p if target != frontier_b else 0.0
            return self._safe_choice(RouteChoice(
                target, reason, dec.q_hat, dec.gross_turn_savings, kv_shown,
                dec.net_expected_savings if kv_shown else dec.gross_turn_savings,
                False, False,
            ))

        # Pinned session: stay sticky unless switching to fast is conformal + economic + hysteresis + cooldown clean
        with self._state_lock:
            sess = self._sessions.get((tenant_id, session_key))
            last_switch_ts = float(sess[1]) if sess is not None else now

        if pinned_valid == fast_b or fast_b is None:
            self._pin_and_track(tenant_id, session_key, pinned_valid, now, switched=False, update_last_switch=False)
            reason = "sticky_hold_already_fast" if (pinned_valid == fast_b and fast_b is not None) else "sticky_session_pin"
            return self._safe_choice(RouteChoice(
                pinned_valid, reason, snap_q, gross_simple, 0.0, gross_simple, True, False
            ))

        dec = decide_turn_route(score, f_cost, s_cost, kv_p, self.calibrator)
        gross_ok_hysteresis = dec.gross_turn_savings > kv_p * (1.0 + self.config.hysteresis_margin)
        cooldown_ok = (now - last_switch_ts) >= self.config.cooldown_after_switch_s

        if dec.tier == "fast" and gross_ok_hysteresis and cooldown_ok:
            self._pin_and_track(tenant_id, session_key, fast_b, now, switched=True, update_last_switch=True)
            return self._safe_choice(RouteChoice(
                fast_b, "kv_conformal_switch_to_fast", dec.q_hat, dec.gross_turn_savings,
                kv_p, dec.net_expected_savings, True, True,
            ))

        if dec.tier != "fast":
            hold_reason = f"sticky_hold_{dec.reason}"
        elif not cooldown_ok:
            hold_reason = "sticky_hold_cooldown"
        else:
            hold_reason = "sticky_hold_hysteresis_margin"
        self._pin_and_track(tenant_id, session_key, pinned_valid, now, switched=False, update_last_switch=False)
        return self._safe_choice(RouteChoice(
            pinned_valid, hold_reason, dec.q_hat, dec.gross_turn_savings,
            kv_p, dec.net_expected_savings, True, False,
        ))
