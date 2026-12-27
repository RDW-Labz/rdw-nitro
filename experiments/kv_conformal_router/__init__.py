"""kv_conformal_router — KV-rehydration-aware conformal specialist/bank router (staged, default-off).

Pure stdlib, zero GPU, no production router imported at module import time.
Default-off everywhere: RouterConfig(enabled=False) by default, wrapper hook gated by env
`NITRO_KV_CONFORMAL_ROUTER=1` (plus config `enabled=True` in `KVConformalLaneRouter`).
"""
from .conformal import (
    CalibrationSample,
    Calibrator,
    TurnRouteDecision,
    calibrate,
    calibrate_risk_control,
    decide_turn_route,
    estimate_turn_cost,
)
from .affinity import StickyAffinityStore
from .router import KVConformalLaneRouter, RouteChoice, RouterConfig, compute_allowed_banks

__all__ = [
    "CalibrationSample", "Calibrator", "TurnRouteDecision",
    "calibrate", "calibrate_risk_control", "decide_turn_route", "estimate_turn_cost",
    "StickyAffinityStore", "KVConformalLaneRouter", "RouteChoice", "RouterConfig",
    "compute_allowed_banks",
]
