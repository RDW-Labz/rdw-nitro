"""Streaming summary equivalence, fixture hygiene, and local-only real-prefix parity tests."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

PKG_PARENT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from kv_conformal_router.replay.run_offline_replay import (  # noqa: E402
    common_prefix_chars,
    summarize_bank_sequence_run,
)


def test_summary_int_lengths_match_strings_exact():
    prefixes_strs = [
        ["sys\x00abc\x01", "sys\x00abc\x01\x02user\x00hello\x01", "sys\x00abc\x01\x02user\x00hello\x01\x02assistant\x00ok\x01"],
        ["sys\x00xyz\x01", "sys\x00xyz\x01\x02user\x00hi\x01"],
    ]
    commons = [[len(ps[k]) for k in range(len(ps) - 1)] for ps in prefixes_strs]
    # verify commons exact against common_prefix_chars
    for ps, cm in zip(prefixes_strs, commons):
        for j in range(1, len(ps)):
            assert cm[j - 1] == common_prefix_chars(ps[j - 1], ps[j])
    a = summarize_bank_sequence_run([["r11", "r11", "poke"], ["python09", "poke"]], prefixes_strs, commons)
    lens = [[len(x) for x in ps] for ps in prefixes_strs]
    b = summarize_bank_sequence_run([["r11", "r11", "poke"], ["python09", "poke"]], lens, commons)
    assert a == b


def test_synthetic_fixture_deterministic_and_clean():
    fx = REPO_ROOT / "experiments/kv_conformal_router/fixtures/synthetic_prefixes_1000.json"
    raw_before = fx.read_bytes()
    r = subprocess.run([sys.executable, str(REPO_ROOT / "experiments/kv_conformal_router/fixtures/make_synthetic_prefixes.py")], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0
    assert fx.read_bytes() == raw_before  # byte-identical deterministic generation
    data = json.loads(raw_before)
    assert len(data) == 1000
    priv = "comp" + "any200"
    assert priv not in raw_before.decode("utf-8")


def test_offline_replay_report_and_patches_have_no_private_bank_literal():
    priv = "comp" + "any200"
    files = [
        REPO_ROOT / "experiments/kv_conformal_router/offline_replay.json",
        REPO_ROOT / "integration/nitro_hybrid_r11_kv_router.patch",
        REPO_ROOT / "integration/nitro_hybrid_r11_kv_router_public.patch",
    ]
    for f in files:
        txt = f.read_text()
        assert priv not in txt, f.name
        assert "10.10." not in txt, f.name
    d = json.loads(files[0].read_text())
    tr = d.get("trajectory_prefix_replay")
    if tr:
        assert tr["allowed_banks_never_contains_control"] is True
        assert tr["allowed_banks_count_after_removing_private_prefix_banks"] == len(tr["allowed_banks_list"])


@pytest.mark.skipif(not os.environ.get("NITRO_REAL_PREFIXES_FIXTURE"), reason="local-only real prefix fixture path not set (never committed)")
def test_local_only_real_prefix_parity_1000():
    import importlib.util
    rp = REPO_ROOT / "integration/run_staged_offline_check.py"
    spec = importlib.util.spec_from_file_location("r_check_real", str(rp))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    real_file = Path(os.environ["NITRO_REAL_PREFIXES_FIXTURE"])
    for base, patch in [
        (REPO_ROOT / "stack/server/routing_public.py", REPO_ROOT / "integration/nitro_hybrid_r11_kv_router_public.patch"),
        (REPO_ROOT / "experiments/kv_conformal_router/fixtures/live_routing_sanitized_fixture.py", REPO_ROOT / "integration/nitro_hybrid_r11_kv_router.patch"),
    ]:
        res = mod.run_check(base, patch, count=1000, prefixes_gz=real_file)
        assert res["parity_1000_ok"] is True
        assert res["parity_flag_unset_exact_equal"] == 1000
        assert res["parity_flag_zero_exact_equal"] == 1000
        assert res["flag_on_all_banks_in_allowed_banks"] is True
        assert res["flag_on_never_control_unless_allowed"] is True
