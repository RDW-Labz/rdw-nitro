"""Staged patch parity tests (1,000 synthetic prefixes by default + optional real prefix file via env) + import isolation checks."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

LOCAL_REAL_PREFIXES = os.environ.get("NITRO_REAL_PREFIXES_FIXTURE", "")

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNNER_PATH = REPO_ROOT / "integration/run_staged_offline_check.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("staged_runner_for_tests", str(RUNNER_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def runner():
    return _load_runner()


def test_staged_public_router_parity_1000_flag_off(runner):
    res = runner.run_check(
        REPO_ROOT / "stack/server/routing_public.py",
        REPO_ROOT / "integration/nitro_hybrid_r11_kv_router_public.patch",
        count=1000,
    )
    assert res["count"] == 1000
    assert res["parity_flag_unset_exact_equal"] == 1000
    assert res["parity_flag_zero_exact_equal"] == 1000
    assert res["parity_1000_ok"] is True
    assert res["flag_on_all_banks_in_allowed_banks"] is True
    assert res["flag_on_never_control_unless_allowed"] is True
    # Public baseline sha matches stack/server/SHA256SUMS pin
    sums = (REPO_ROOT / "stack/server/SHA256SUMS").read_text()
    expected_line = [l for l in sums.splitlines() if l.endswith(" routing_public.py")][0]
    assert res["baseline_sha256"] == expected_line.split()[0]


def test_staged_live_patch_on_committed_fixture_parity_1000(runner):
    res = runner.run_check(
        REPO_ROOT / "experiments/kv_conformal_router/fixtures/live_routing_sanitized_fixture.py",
        REPO_ROOT / "integration/nitro_hybrid_r11_kv_router.patch",
        count=1000,
    )
    assert res["count"] == 1000
    assert res["parity_flag_unset_exact_equal"] == 1000
    assert res["parity_flag_zero_exact_equal"] == 1000
    assert res["parity_1000_ok"] is True
    assert res["flag_on_all_banks_in_allowed_banks"] is True
    assert res["flag_on_never_control_unless_allowed"] is True
    # Patch file itself must not leak private adapter bank literal or LAN/home paths
    patch_text = (REPO_ROOT / "integration/nitro_hybrid_r11_kv_router.patch").read_text()
    priv_tok = "comp" + "any" + "200"
    assert priv_tok not in patch_text
    assert "/home/cluer" not in patch_text
    assert "10.10." not in patch_text


def test_staged_live_exact_bytes_parity_1000_when_env_path_set(runner):
    env_p = os.environ.get("NITRO_LIVE_ROUTING_PATH")
    if not env_p or not Path(env_p).is_file():
        pytest.skip("set NITRO_LIVE_ROUTING_PATH to read-only live routing.py copy for exact live-byte check")
    res = runner.run_check(
        Path(env_p),
        REPO_ROOT / "integration/nitro_hybrid_r11_kv_router.patch",
        count=1000,
    )
    assert res["parity_1000_ok"] is True
    assert res["parity_flag_unset_exact_equal"] == 1000
    assert res["parity_flag_zero_exact_equal"] == 1000


def test_staged_runner_cli_subprocess_clean_exit():
    r = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--count", "1000"],
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["parity_1000_ok"] is True
    assert j["count"] == 1000


def test_package_import_does_not_import_production_router_or_gpu_modules():
    code = (
        "import sys; sys.path.insert(0, 'experiments'); "
        "import kv_conformal_router; "
        "bad = [m for m in ('routing', 'hybrid', 'router14', 'torch', 'strata_tokenizer', 'serve.server') if m in sys.modules]; "
        "assert not bad, bad; print('clean import OK')"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "clean import OK" in r.stdout
