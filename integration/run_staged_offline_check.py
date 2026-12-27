#!/usr/bin/env python3
"""Pure offline staged check: apply router patch in temp dir and test choose() parity.

No HTTP server, no ports, no GPU, no model calls. Imports original and patched `routing`
copies via isolated module namespaces, symlinks pure-python sibling helpers if present
(standing staging rule), applies the unified git patch with `git apply`, and calls `choose`
directly on real message prefixes.

Default invocation on a clean repo checkout uses 1,000 committed synthetic message prefixes
and `stack/server/routing_public.py` + its staged patch. Pass `--baseline-file` +
`--patch` to run the identical check on any read-only live `routing.py` copy.

Usage:
  python3 integration/run_staged_offline_check.py \
      [--baseline-file PATH] [--patch PATH] [--count 1000] \
      [--prefixes-gz PATH] [--sibling-dir DIR] [--json-out PATH]
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREFIXES_GZ = REPO_ROOT / "experiments/kv_conformal_router/fixtures/synthetic_prefixes_1000.json"


def load_prefixes(path: Path, count: int) -> list[list[dict]]:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
    items = []
    for entry in data:
        msgs = entry["messages"] if isinstance(entry, dict) and "messages" in entry else entry
        items.append(msgs)
    if len(items) < count:
        raise ValueError(f"need at least {count} message prefixes, fixture has only {len(items)}")
    return items[:count]


def import_isolated(py_path: Path, tag: str):
    name = f"{tag}_{uuid.uuid4().hex[:12]}"
    spec = importlib.util.spec_from_file_location(name, str(py_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_check(baseline_file: Path, patch_file: Path, count: int = 1000,
              prefixes_gz: Path = DEFAULT_PREFIXES_GZ, sibling_dir: Path | None = None) -> dict:
    baseline_bytes = baseline_file.read_bytes()
    prefixes = load_prefixes(Path(prefixes_gz), count)

    orig_env = os.environ.get("NITRO_KV_CONFORMAL_ROUTER")
    orig_pkg_parent = os.environ.get("NITRO_KV_CONFORMAL_PKG_PARENT")
    orig_banks_dir = os.environ.get("NITRO_KV_CONFORMAL_BANKS_DIR")
    orig_cal_json = os.environ.get("NITRO_KV_CONFORMAL_CALIBRATOR_JSON")
    try:
        with tempfile.TemporaryDirectory(prefix="fa_nitro_staged_") as td:
            root = Path(td)
            orig_dir = root / "orig"
            staged_dir = root / "staged"
            orig_dir.mkdir()
            staged_dir.mkdir()

            (orig_dir / "routing.py").write_bytes(baseline_bytes)
            (staged_dir / "routing.py").write_bytes(baseline_bytes)

            # Symlink pure-python sibling helpers if present (standing staging rule)
            if sibling_dir is not None and Path(sibling_dir).is_dir():
                sdir = Path(sibling_dir)
                for sib in sdir.iterdir():
                    if sib.is_file() and (sib.suffix in (".py", ".json") or sib.name.endswith(".jinja")):
                        for d in (orig_dir, staged_dir):
                            link = d / sib.name
                            if not link.exists():
                                os.symlink(sib, link)

            # Apply patch via git apply (works outside a git work tree)
            ar = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", str(patch_file.resolve())],
                cwd=str(staged_dir), capture_output=True, text=True, timeout=60,
            )
            if ar.returncode != 0:
                raise RuntimeError(f"git apply failed rc={ar.returncode}: {ar.stderr}")

            # Synthetic allowed bank dirs so banks_dir formula works offline with known bank names
            banks_dir = root / "banks"
            banks_dir.mkdir()
            for b in ("r11", "python09", "poke", "all", "cuwarm1", "portable", "chrono09",
                      "fusion09", "detail09", "detail09early", "fusion09early", "ground09", "ground09early"):
                (banks_dir / b).mkdir()
            allowed_expected = {x.name for x in banks_dir.iterdir() if x.name.isalnum() and x.name != "base"} | {"r11"}

            os.environ["NITRO_KV_CONFORMAL_PKG_PARENT"] = str(REPO_ROOT / "experiments")
            os.environ["NITRO_KV_CONFORMAL_BANKS_DIR"] = str(banks_dir)
            os.environ.pop("NITRO_KV_CONFORMAL_CALIBRATOR_JSON", None)

            orig_mod = import_isolated(orig_dir / "routing.py", "fa_orig_routing")
            patched_mod = import_isolated(staged_dir / "routing.py", "fa_patched_routing")

            frames = 0
            video = False

            # Arm 1: env flag UNSET -> must be 100% byte-identical choose() returns
            os.environ.pop("NITRO_KV_CONFORMAL_ROUTER", None)
            unset_eq = 0
            unset_mismatches = []
            for i, msgs in enumerate(prefixes):
                q = {"messages": msgs}
                a = orig_mod.choose(q, frames, video)
                b = patched_mod.choose(q, frames, video)
                if a == b:
                    unset_eq += 1
                elif len(unset_mismatches) < 5:
                    unset_mismatches.append({"idx": i, "orig": a, "patched": b})

            # Arm 2: env flag explicitly "0" -> must also be 100% byte-identical
            os.environ["NITRO_KV_CONFORMAL_ROUTER"] = "0"
            zero_eq = 0
            for i, msgs in enumerate(prefixes):
                q = {"messages": msgs}
                a = orig_mod.choose(q, frames, video)
                b = patched_mod.choose(q, frames, video)
                if a == b:
                    zero_eq += 1

            # Arm 3: env flag "1" (router enabled) -> every return must be in live lanes formula and != control
            os.environ["NITRO_KV_CONFORMAL_ROUTER"] = "1"
            on_all_allowed = True
            on_banks_hist = {}
            on_not_control = True
            on_dist = {}
            for i, msgs in enumerate(prefixes):
                q = {"messages": msgs}
                b = patched_mod.choose(q, frames, video)
                if b not in allowed_expected:
                    on_all_allowed = False
                if b == "control":
                    on_not_control = False
                on_banks_hist[b] = on_banks_hist.get(b, 0) + 1

            # Verify live-style allowed set when banks/ dir exists matches compute_allowed_banks
            singleton = patched_mod._get_kv_router()
            singleton_allowed = set(singleton.allowed_banks)

            return {
                "baseline_sha256": __import__("hashlib").sha256(baseline_bytes).hexdigest(),
                "patched_module_path_in_temp_staging": True,
                "count": count,
                "parity_flag_unset_exact_equal": unset_eq,
                "parity_flag_unset_ok": unset_eq == count,
                "parity_flag_zero_exact_equal": zero_eq,
                "parity_flag_zero_ok": zero_eq == count,
                "parity_1000_ok": (count >= 1000 and unset_eq >= 1000 and zero_eq >= 1000 and unset_eq == count and zero_eq == count),
                "unset_mismatches_sample": unset_mismatches,
                "flag_on_all_banks_in_allowed_banks": on_all_allowed,
                "flag_on_never_control_unless_allowed": on_not_control and ("control" not in allowed_expected),
                "flag_on_bank_distribution": on_banks_hist,
                "allowed_banks_expected": sorted(allowed_expected),
                "router_singleton_allowed_banks": sorted(singleton_allowed),
                "router_singleton_allowed_in_lanes_formula": singleton_allowed.issubset(allowed_expected) or singleton_allowed == allowed_expected,
            }
    finally:
        # Restore environment exactly
        for key, val in (
            ("NITRO_KV_CONFORMAL_ROUTER", orig_env),
            ("NITRO_KV_CONFORMAL_PKG_PARENT", orig_pkg_parent),
            ("NITRO_KV_CONFORMAL_BANKS_DIR", orig_banks_dir),
            ("NITRO_KV_CONFORMAL_CALIBRATOR_JSON", orig_cal_json),
        ):
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-file", default=str(REPO_ROOT / "stack/server/routing_public.py"))
    ap.add_argument("--patch", default=str(REPO_ROOT / "integration/nitro_hybrid_r11_kv_router_public.patch"))
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--prefixes-gz", default=str(DEFAULT_PREFIXES_GZ))
    ap.add_argument("--sibling-dir", default="")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    res = run_check(
        Path(args.baseline_file), Path(args.patch), count=args.count,
        prefixes_gz=Path(args.prefixes_gz),
        sibling_dir=Path(args.sibling_dir) if args.sibling_dir else None,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    ok = res["parity_1000_ok"] and res["flag_on_all_banks_in_allowed_banks"] and res["flag_on_never_control_unless_allowed"]
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
