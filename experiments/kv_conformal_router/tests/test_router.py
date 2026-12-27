"""Unit tests for kv_conformal_router.router.KVConformalLaneRouter."""
from __future__ import annotations

from dataclasses import fields
import math

import pytest

from kv_conformal_router.conformal import Calibrator, calibrate
from kv_conformal_router.router import (
    KVConformalLaneRouter,
    RouteChoice,
    RouterConfig,
    compute_allowed_banks,
)


@pytest.fixture(autouse=True)
def _kv_env_on_by_default(monkeypatch):
    # Tests that exercise the enabled router explicitly set NITRO_KV_CONFORMAL_ROUTER=1;
    # individual tests override or delete it via monkeypatch when checking disabled modes.
    monkeypatch.setenv("NITRO_KV_CONFORMAL_ROUTER", "1")


def ready_cal(q=0.5, alpha=0.05, n=200):
    return Calibrator(q_hat=q, risk_alpha=alpha, n=n, empirical_risk=0.0, unbounded=False)


def unready_cal():
    return Calibrator(q_hat=-math.inf, risk_alpha=0.05, n=10, empirical_risk=1.0, unbounded=True)


class FakeClock:
    def __init__(self, t=0.0):
        self.t = float(t)

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += float(dt)


def test_router_config_exact_defaults():
    c = RouterConfig()
    assert c.enabled is False
    assert c.frontier_bank == "r11"
    assert c.fast_bank == "python09"
    assert c.risk_alpha == pytest.approx(0.05)
    assert c.kv_rehydration_penalty_tokens_equiv == pytest.approx(1500.0)
    assert c.hysteresis_margin == pytest.approx(0.15)
    assert c.cooldown_after_switch_s == pytest.approx(20.0)
    assert c.explicit_header_wins is True
    names = [f.name for f in fields(c)]
    expected = [
        "enabled", "frontier_bank", "fast_bank", "risk_alpha",
        "kv_rehydration_penalty_tokens_equiv", "hysteresis_margin",
        "cooldown_after_switch_s", "explicit_header_wins",
    ]
    assert names == expected


def test_enabled_default_off_byte_identical_base_choose(monkeypatch):
    monkeypatch.delenv("NITRO_KV_CONFORMAL_ROUTER", raising=False)
    banks = ["r11", "python09"]
    seq = [banks[i % 2] for i in range(50)]

    def base_choose(messages):
        # deterministic varying choice based on message length
        return "python09" if sum(len(m.get("content", "")) for m in messages) % 2 == 0 else "r11"

    r = KVConformalLaneRouter(base_choose=base_choose, allowed_banks=set(banks), calibrator=ready_cal())
    assert r.config.enabled is False
    for i in range(50):
        msgs = [{"role": "user", "content": "x" * (i + 3)}]
        ch = r.choose_turn(session_key="s1", tenant_id="t1", messages=msgs, non_conformity_score_fn=lambda m: 0.0)
        assert isinstance(ch, RouteChoice)
        assert ch.bank == base_choose(msgs)  # byte-identical string to baseline
        assert ch.bank in set(banks)
        assert ch.reason == "router_disabled_base_choose"


def test_env_enable_truth_table(monkeypatch):
    # Double gate: config.enabled=True AND env NITRO_KV_CONFORMAL_ROUTER explicitly "1".
    # Neither env alone nor config alone enables the router (default off everywhere).
    cases = [
        (False, None, False),
        (False, "1", False),   # env alone never enables when caller config disabled
        (False, "0", False),
        (True, "1", True),
        (True, None, False),   # env must be explicitly "1" (fail closed when env unset)
        (True, "0", False),    # explicit env kill switch "0" honored
        (True, "true", False), # only exact string "1" enables
    ]
    for cfg_en, env_v, expected in cases:
        if env_v is None:
            monkeypatch.delenv("NITRO_KV_CONFORMAL_ROUTER", raising=False)
        else:
            monkeypatch.setenv("NITRO_KV_CONFORMAL_ROUTER", env_v)
        r = KVConformalLaneRouter(
            config=RouterConfig(enabled=cfg_en, fast_bank="python09", frontier_bank="r11"),
            base_choose=lambda m: "r11",
            allowed_banks={"r11", "python09"},
            calibrator=ready_cal(q=1.0),
        )
        msgs = [{"role": "user", "content": "a" * 20000}]  # big context for gross savings
        ch = r.choose_turn(session_key="s", tenant_id="t", messages=msgs, non_conformity_score_fn=lambda m: 0.0)
        if expected:
            assert ch.reason != "router_disabled_base_choose", (cfg_en, env_v, ch)
        else:
            assert ch.reason == "router_disabled_base_choose" and ch.bank == "r11"


def test_explicit_specialist_pin_wins_and_respects_flag_and_allowlist():
    cfg = RouterConfig(enabled=True, explicit_header_wins=True, fast_bank="python09", frontier_bank="r11")
    r = KVConformalLaneRouter(config=cfg, base_choose=lambda m: "python09", allowed_banks={"r11", "python09"}, calibrator=ready_cal())
    ch = r.choose_turn(session_key="s1", tenant_id="t", messages=[{"role": "user", "content": "hi"}], explicit_specialist="r11")
    assert ch.bank == "r11" and ch.reason == "explicit_specialist"
    assert ch.sticky_hit is False

    # explicit_header_wins=False -> explicit pin ignored
    cfg2 = RouterConfig(enabled=True, explicit_header_wins=False, fast_bank="python09", frontier_bank="r11")
    r2 = KVConformalLaneRouter(config=cfg2, base_choose=lambda m: "python09", allowed_banks={"r11", "python09"}, calibrator=ready_cal(q=0.0))
    ch2 = r2.choose_turn(session_key="s2", tenant_id="t", messages=[{"role": "user", "content": "hi"}], explicit_specialist="r11")
    assert ch2.reason != "explicit_specialist"
    assert ch2.bank in {"r11", "python09"}

    # Explicit pin to uninstalled bank or 'control' (not in allowed) must NEVER return uninstalled bank
    for bad_pin in ("control", "uninstalled-bank", "uninstalled-specialist-bank"):
        c3 = r.choose_turn(session_key="s3", tenant_id="t", messages=[{"role": "user", "content": "hi"}], explicit_specialist=bad_pin)
        assert c3.bank in {"r11", "python09"}
        assert c3.bank != "control"


def test_allowed_banks_membership_invariant_5000_calls():
    allowed = {"r11", "python09"}
    base_pool = ["r11", "python09", "control", "nonexistent-bank", "all"]
    pins = [None, None, "python09", "r11", "control", "not-installed"]
    import random
    rng = random.Random(4242)

    def base_choose(msgs):
        return rng.choice(base_pool) if rng.random() < 0.2 else "r11"

    cal = ready_cal(q=0.5)
    r = KVConformalLaneRouter(
        config=RouterConfig(enabled=True, fast_bank="python09", frontier_bank="r11"),
        base_choose=base_choose, allowed_banks=allowed, calibrator=cal,
    )
    for i in range(5000):
        msgs = [{"role": "user", "content": "x" * rng.randint(10, 30000)}]
        ch = r.choose_turn(
            session_key=f"s{i % 40}", tenant_id=f"t{i % 5}", messages=msgs,
            explicit_specialist=rng.choice(pins),
            non_conformity_score_fn=(lambda m: rng.uniform(-0.5, 1.5)) if i % 3 == 0 else None,
        )
        assert ch.bank in allowed, ch
        assert ch.bank != "control"


def test_missing_bank_directory_and_filtering(tmp_path):
    # compute_allowed_banks mirrors live hybrid.py lanes formula: alnum and != 'base', plus 'r11'
    bdir = tmp_path / "banks"
    bdir.mkdir()
    for d in ("python09", "base", "cuwarm1", "foo_bar", "controlish"):
        (bdir / d).mkdir()
    (bdir / "layout.json").write_text("{}")
    (bdir / "r11").mkdir()

    allowed = compute_allowed_banks(bdir)
    assert "r11" in allowed and "python09" in allowed and "cuwarm1" in allowed
    assert "base" not in allowed
    assert "foo_bar" not in allowed  # underscore not isalnum(), matching live lanes rule
    assert "layout.json" not in allowed

    # Missing bank directory: compute_allowed_banks does not raise and uses explicit fallback
    missing = compute_allowed_banks(tmp_path / "does-not-exist", fallback={"r11"})
    assert missing == {"r11"}

    # Filtering allowed_banks by installed bank dirs: router never returns fast bank missing from allowed
    r = KVConformalLaneRouter(
        config=RouterConfig(enabled=True, fast_bank="python09", frontier_bank="r11"),
        base_choose=lambda m: "python09",
        allowed_banks=compute_allowed_banks(bdir, fallback={"r11"}) - {"python09"},
        calibrator=ready_cal(q=1.0),
    )
    r.allowed_banks.discard("python09")
    for i in range(30):
        ch = r.choose_turn(session_key=f"s{i}", tenant_id="t", messages=[{"role": "user", "content": "x" * 50000}], non_conformity_score_fn=lambda m: 0.0)
        assert ch.bank in r.allowed_banks
        assert ch.bank != "python09"


def test_pure_stickiness_arm_pins_session_and_stops_lane_flips():
    # base_choose flips back and forth on alternating prompts
    flip = {"on": True}

    def base_choose(messages):
        return "python09" if flip["on"] else "r11"

    r = KVConformalLaneRouter(
        config=RouterConfig(enabled=True, fast_bank="python09", frontier_bank="r11"),
        base_choose=base_choose, allowed_banks={"r11", "python09"},
        calibrator=ready_cal(q=1.0), sticky_only=True,
    )
    # Session A turn 0
    c0 = r.choose_turn(session_key="sessA", tenant_id="t1", messages=[{"role": "user", "content": "first"}])
    assert c0.bank == "python09"
    first_bank = c0.bank
    flips_mid = 0
    for turn in range(20):
        flip["on"] = not flip["on"]
        c = r.choose_turn(session_key="sessA", tenant_id="t1", messages=[{"role": "user", "content": f"turn {turn}"}])
        assert c.bank == first_bank
        assert c.switched is False
        assert c.sticky_hit is True
    # Different tenant same session_key has independent pin!
    flip["on"] = False  # base_choose gives r11 now
    c_other = r.choose_turn(session_key="sessA", tenant_id="t2", messages=[{"role": "user", "content": "other tenant"}])
    assert c_other.bank == "r11"
    # Tenant 1 still pinned to first_bank even with session_key "sessA"
    assert r.choose_turn(session_key="sessA", tenant_id="t1", messages=[{"role": "user", "content": "again"}]).bank == first_bank


def test_full_conformal_routes_uncalibrated_and_high_score_to_frontier():
    r_un = KVConformalLaneRouter(
        config=RouterConfig(enabled=True, fast_bank="python09", frontier_bank="r11"),
        base_choose=lambda m: "python09", allowed_banks={"r11", "python09"}, calibrator=unready_cal(),
    )
    ch = r_un.choose_turn(session_key="u1", tenant_id="t", messages=[{"role": "user", "content": "x" * 40000}], non_conformity_score_fn=lambda m: 0.0)
    assert ch.bank == "r11" and ch.reason == "frontier_uncalibrated"

    r_ready = KVConformalLaneRouter(
        config=RouterConfig(enabled=True, fast_bank="python09", frontier_bank="r11"),
        base_choose=lambda m: "python09", allowed_banks={"r11", "python09"}, calibrator=ready_cal(q=0.5),
    )
    ch_hi = r_ready.choose_turn(session_key="h1", tenant_id="t", messages=[{"role": "user", "content": "x" * 40000}], non_conformity_score_fn=lambda m: 0.9)
    assert ch_hi.bank == "r11" and ch_hi.reason == "frontier_conformal_risk" and ch_hi.q_hat == 0.5


def test_kv_rehydration_penalty_and_hysteresis_prevent_switch():
    clk = FakeClock(1000.0)
    # Pinned to frontier r11 first (base_choose returns r11 on turn 0)
    base_bank_box = ["r11"]
    # Cost weights: frontier weight 1.5, fast weight 1.0 -> savings proportional to tokens
    r = KVConformalLaneRouter(
        config=RouterConfig(enabled=True, fast_bank="python09", frontier_bank="r11",
                            kv_rehydration_penalty_tokens_equiv=1500.0, hysteresis_margin=0.15,
                            cooldown_after_switch_s=20.0),
        base_choose=lambda m: base_bank_box[0],
        allowed_banks={"r11", "python09"},
        calibrator=ready_cal(q=1.0),
        clock=clk,
        frontier_turn_cost_weight=1.5,
        fast_turn_cost_weight=1.0,
    )
    c0 = r.choose_turn(session_key="s", tenant_id="t", messages=[{"role": "user", "content": "x" * 100}], non_conformity_score_fn=lambda m: 0.1)
    # Unpinned turn 0: gross savings on tiny prompt small -> frontier chosen -> pinned to r11
    assert c0.bank == "r11"

    # Small-medium prompt where gross savings exceed kv_penalty but NOT kv_penalty*(1+hysteresis_margin):
    # Choose token count so gross falls in (kv_pen, kv_pen*1.15): kv_pen=1500 -> target gross ~1600.
    # total_prompt = chars/4; set chars = 14000*4 => tokens=14000 -> gross = 0.5 * ~15000 = 7500 too big.
    # Instead pass explicit frontier_turn_cost & fast_turn_cost overrides for surgical boundary test!
    # Turn pinned on r11; candidate fast gives gross=1600 (>1500 but < 1725 = 1500*1.15) -> hysteresis blocks!
    ch_hold = r.choose_turn(
        session_key="s", tenant_id="t", messages=[{"role": "user", "content": "hi"}],
        non_conformity_score_fn=lambda m: 0.1,
        frontier_turn_cost=5000.0, fast_turn_cost=3400.0,  # gross=1600
    )
    assert ch_hold.bank == "r11"
    assert ch_hold.switched is False
    assert ch_hold.sticky_hit is True

    # Increase gross to 2000 (> 1725) and >= cooldown -> switches to fast!
    clk.advance(25.0)
    ch_sw = r.choose_turn(
        session_key="s", tenant_id="t", messages=[{"role": "user", "content": "hi"}],
        non_conformity_score_fn=lambda m: 0.1,
        frontier_turn_cost=5000.0, fast_turn_cost=3000.0,  # gross=2000
    )
    assert ch_sw.bank == "python09"
    assert ch_sw.switched is True
    assert ch_sw.net_savings == pytest.approx(2000.0 - 1500.0)


def test_cooldown_after_switch_blocks_immediate_reflip():
    clk = FakeClock(0.0)
    r = KVConformalLaneRouter(
        config=RouterConfig(enabled=True, fast_bank="python09", frontier_bank="r11",
                            kv_rehydration_penalty_tokens_equiv=10.0, hysteresis_margin=0.1,
                            cooldown_after_switch_s=20.0),
        base_choose=lambda m: "r11",
        allowed_banks={"r11", "python09"},
        calibrator=ready_cal(q=1.0),
        clock=clk,
        sticky_only=False,
    )
    # Unpinned initial -> explicit baseline pin via sticky_only? Seed pin by first turn:
    # Make turn 0 stay on r11 by score >= q_hat (1.0 >= 1.0), then drop score and try to switch to fast
    c0 = r.choose_turn(session_key="s", tenant_id="t", messages=[{"role": "user", "content": "x"}], non_conformity_score_fn=lambda m: 1.0)
    assert c0.bank == "r11"
    # First switch to fast allowed immediately after 21s idle? Cooldown after switch applies after a switch;
    # Initial pin on first turn sets last_switch_ts = now -> cooldown applies from initial pin too!
    c_blocked = r.choose_turn(session_key="s", tenant_id="t", messages=[{"role": "user", "content": "x"}], non_conformity_score_fn=lambda m: 0.0,
                              frontier_turn_cost=10000.0, fast_turn_cost=100.0)
    assert c_blocked.bank == "r11" and c_blocked.switched is False  # blocked by cooldown after initial pin
    clk.advance(21.0)
    c_ok = r.choose_turn(session_key="s", tenant_id="t", messages=[{"role": "user", "content": "x"}], non_conformity_score_fn=lambda m: 0.0,
                         frontier_turn_cost=10000.0, fast_turn_cost=100.0)
    assert c_ok.bank == "python09" and c_ok.switched is True


def test_default_heuristic_scorer_documented_and_deterministic():
    # Without non_conformity_score_fn or custom score_fn, router computes deterministic heuristic proxy
    r = KVConformalLaneRouter(
        config=RouterConfig(enabled=True),
        base_choose=lambda m: "r11",
        allowed_banks={"r11", "python09"},
        calibrator=unready_cal(),
    )
    msgs = [{"role": "user", "content": "<pr_description>\nTraceback (most recent call last):\n..."}]
    a = r.choose_turn(session_key="s1", tenant_id="t", messages=msgs)
    b = r.choose_turn(session_key="s2", tenant_id="t", messages=msgs)
    assert a.bank in {"r11", "python09"} and b.bank in {"r11", "python09"}
    s1 = r.heuristic_non_conformity_score(msgs, "r11")
    s2 = r.heuristic_non_conformity_score(msgs, "r11")
    assert s1 == s2 and isinstance(s1, float) and math.isfinite(s1)


def test_estimated_uncached_prompt_tokens_drives_cost_economics():
    # Same tiny message list; estimated_uncached_prompt_tokens controls prefill cost on each bank
    r = KVConformalLaneRouter(
        config=RouterConfig(enabled=True, frontier_bank="r11", fast_bank="python09",
                            kv_rehydration_penalty_tokens_equiv=1500.0),
        base_choose=lambda m: "python09",
        allowed_banks={"r11", "python09"},
        calibrator=ready_cal(q=1.0),
    )
    msgs = [{"role": "user", "content": "short prompt"}]
    c_small = r.choose_turn(session_key="u-small", tenant_id="t", messages=msgs,
                            estimated_uncached_prompt_tokens=100, non_conformity_score_fn=lambda m: 0.1)
    assert c_small.bank == "r11" and c_small.reason == "frontier_kv_rehydration_exceeds_savings"

    c_large = r.choose_turn(session_key="u-large", tenant_id="t", messages=msgs,
                            estimated_uncached_prompt_tokens=100000, non_conformity_score_fn=lambda m: 0.1)
    assert c_large.bank == "python09" and c_large.reason == "fast_conformal_and_economical"
    assert c_large.gross_savings > 1500.0
