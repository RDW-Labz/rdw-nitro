#!/usr/bin/env python3
"""Generate staged unified git-diff patches for live routing.py and public routing_public.py.

Never edits source router files in place: writes modified copies into a temporary directory,
produces `git diff` output, and verifies `git apply` applies cleanly to a pristine copy.

Usage:
  python3 integration/build_patches.py [--live-baseline /path/to/live/routing.py]
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent


WRAPPER_TEMPLATE = '''

_kv_router_singleton = None


def _kv_router_enabled_env():
    import os
    return os.environ.get('NITRO_KV_CONFORMAL_ROUTER', '0') == '1'


def _get_kv_router():
    global _kv_router_singleton
    if _kv_router_singleton is None:
        import math, os, sys
        from pathlib import Path
        candidates = []
        pkg_parent = os.environ.get('NITRO_KV_CONFORMAL_PKG_PARENT')
        if pkg_parent:
            candidates.append(Path(pkg_parent))
        here = Path(__file__).resolve().parent
        candidates.extend([here / 'experiments', here.parent / 'experiments', here.parent.parent / 'experiments'])
        for base in candidates:
            if (base / 'kv_conformal_router' / 'router.py').is_file():
                if str(base) not in sys.path:
                    sys.path.insert(0, str(base))
                break
        from kv_conformal_router.conformal import Calibrator
        from kv_conformal_router.router import KVConformalLaneRouter, RouterConfig, compute_allowed_banks

        banks_dir = Path(os.environ.get('NITRO_KV_CONFORMAL_BANKS_DIR', str(Path.cwd() / 'banks')))
        fallback_banks = __FALLBACK_BANKS_EXPR__
        allowed = compute_allowed_banks(banks_dir if banks_dir.is_dir() else None, fallback=fallback_banks)
        fast_bank = os.environ.get('NITRO_KV_CONFORMAL_FAST_BANK') or PY_BANK
        frontier_bank = os.environ.get('NITRO_KV_CONFORMAL_FRONTIER_BANK') or 'r11'
        if frontier_bank not in allowed and allowed:
            frontier_bank = sorted(allowed)[0]
        alpha = float(os.environ.get('NITRO_KV_CONFORMAL_ALPHA', '0.05'))
        # Default staged calibrator is UNCALIBRATED (ready=False -> fail closed to frontier).
        cal = Calibrator(q_hat=-math.inf, risk_alpha=alpha, n=0, empirical_risk=1.0, unbounded=True)
        cal_json = os.environ.get('NITRO_KV_CONFORMAL_CALIBRATOR_JSON')
        if cal_json:
            import json as _json
            snap = _json.loads(Path(cal_json).read_text())
            cal = Calibrator(q_hat=float(snap['q_hat']), risk_alpha=float(snap['risk_alpha']),
                             n=int(snap['n']), empirical_risk=float(snap['empirical_risk']),
                             unbounded=bool(snap['unbounded']))
        _kv_router_singleton = KVConformalLaneRouter(
            config=RouterConfig(enabled=True, frontier_bank=frontier_bank, fast_bank=fast_bank, risk_alpha=alpha),
            allowed_banks=allowed,
            calibrator=cal,
            sticky_only=(os.environ.get('NITRO_KV_CONFORMAL_STICKY_ONLY', '0') == '1'),
        )
    return _kv_router_singleton


def choose(q, frames=0, video=False):
    if not _kv_router_enabled_env():
        return _baseline_choose_unpatched_kv(q, frames, video)
    import hashlib as _hashlib
    import os as _os
    d = normalize(q)
    messages = d.get('messages', [])
    sys_txt = ' '.join(_content(m) for m in messages if m.get('role') in ('system', 'developer'))
    user_txts = [_content(m) for m in messages if m.get('role') == 'user']
    seed_txt = sys_txt[:1024] + '\\x00' + (user_txts[0][:4096] if user_txts else '')
    session_key = _hashlib.sha1(seed_txt.encode('utf-8', 'replace')).hexdigest()[:24]
    tenant = _os.environ.get('NITRO_KV_CONFORMAL_TENANT', 'staged')
    base_fn = lambda msgs: _baseline_choose_unpatched_kv({**q, 'messages': msgs}, frames, video)
    choice = _get_kv_router().choose_turn(
        session_key=session_key, tenant_id=tenant, messages=messages,
        explicit_specialist=((q.get('specialist') or q.get('lane')) if isinstance(q, dict) else None), base_choose=base_fn,
    )
    return choice.bank
'''


def make_modified_live(text: str) -> str:
    needle = "def choose(q, frames, video):"
    assert text.count(needle) == 1, f"expected exactly one {needle!r} in live routing.py, got {text.count(needle)}"
    replaced = text.replace(needle, "def _baseline_choose_unpatched_kv(q, frames, video):")
    wrapper = WRAPPER_TEMPLATE.replace(
        "__FALLBACK_BANKS_EXPR__",
        "{PY_BANK, 'r11', CUAD_BANK, 'all', 'portable', 'chrono09', 'fusion09', "
        "'ground09early', 'detail09', 'detail09early', 'fusion09early', 'ground09'}",
    )
    return replaced.rstrip("\n") + "\n" + wrapper


def make_modified_public(text: str) -> str:
    needle = "def choose(q, frames=0, video=False):"
    assert text.count(needle) == 1
    replaced = text.replace(needle, "def _baseline_choose_unpatched_kv(q, frames=0, video=False):")
    wrapper = WRAPPER_TEMPLATE.replace("__FALLBACK_BANKS_EXPR__", "set(PUBLIC_BANKS)")
    return replaced.rstrip("\n") + "\n" + wrapper


def build_unified_diff(orig_text: str, new_text: str, rel_name: str = "routing.py") -> bytes:
    with tempfile.TemporaryDirectory(prefix="fa_patchgen_") as td:
        root = Path(td)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        fpath = root / rel_name
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(orig_text, encoding="utf-8")
        subprocess.run(["git", "-C", str(root), "add", rel_name], check=True)
        subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t",
                        "commit", "-qm", "base"], check=True)
        fpath.write_text(new_text, encoding="utf-8")
        r = subprocess.run(["git", "-C", str(root), "diff", "--", rel_name], check=True, capture_output=True)
        diff = r.stdout
        # Verify applies cleanly to pristine copy in separate dir
        with tempfile.TemporaryDirectory(prefix="fa_applycheck_") as td2:
            p2 = Path(td2)
            (p2 / rel_name).parent.mkdir(parents=True, exist_ok=True)
            (p2 / rel_name).write_text(orig_text, encoding="utf-8")
            ar = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=diff, cwd=str(p2), capture_output=True)
            if ar.returncode != 0:
                raise RuntimeError(f"git apply verification failed: {ar.stderr.decode()}")
            assert (p2 / rel_name).read_text(encoding="utf-8") == new_text
        return diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-baseline", default=os.environ.get("NITRO_LIVE_ROUTING_PATH", ""))
    args = ap.parse_args()

    pub_src = (REPO_ROOT / "stack/server/routing_public.py").read_text(encoding="utf-8")
    pub_diff = build_unified_diff(pub_src, make_modified_public(pub_src))
    pub_out = OUT_DIR / "nitro_hybrid_r11_kv_router_public.patch"
    pub_out.write_bytes(pub_diff)
    print("wrote", pub_out, len(pub_diff), "bytes")

    if args.live_baseline:
        live_bytes = Path(args.live_baseline).read_bytes()
        live_text = live_bytes.decode("utf-8")
        live_diff = build_unified_diff(live_text, make_modified_live(live_text))
        priv_b = b"comp" + b"any" + b"200"
        assert priv_b not in live_diff, "patch diff context leaks private bank name"
        live_out = OUT_DIR / "nitro_hybrid_r11_kv_router.patch"
        live_out.write_bytes(live_diff)
        print("wrote", live_out, len(live_diff), "bytes, baseline sha256:", hashlib.sha256(live_bytes).hexdigest())
        # Also emit public-safe sanitized fixture (private bank literal replaced 1-for-1)
        priv_s = "comp" + "any" + "200"
        priv_line = f"COMPANY_BANK = '{priv_s}'"
        assert priv_line in live_text
        san_text = live_text.replace(priv_line, "COMPANY_BANK = 'python09'  ")
        fix_dir = REPO_ROOT / "experiments/kv_conformal_router/fixtures"
        fix_dir.mkdir(parents=True, exist_ok=True)
        san_bytes = san_text.encode("utf-8")
        (fix_dir / "live_routing_sanitized_fixture.py").write_bytes(san_bytes)
        prov = {
            "live_routing_sha256": hashlib.sha256(live_bytes).hexdigest(),
            "sanitized_fixture_sha256": hashlib.sha256(san_bytes).hexdigest(),
            "sanitization": "Replaced only the private adapter bank literal on the COMPANY_BANK assignment line with python09 so the public GitHub repo never carries private-only bank names. Patch hunks do not touch that line and apply cleanly with git apply.",
        }
        import json
        (fix_dir / "LIVE_BASELINE_PROVENANCE.json").write_text(json.dumps(prov, indent=2) + "\n")


if __name__ == "__main__":
    main()
