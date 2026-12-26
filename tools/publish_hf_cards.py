#!/usr/bin/env python3
"""Atomically publish the RDW-Nitro Hugging Face model cards to the live HF repos.

Each repo receives ONE `create_commit` upload containing README.md, LICENSE,
LICENSE-APACHE-2.0, NOTICE and all listed visual assets (no multi-file commit spam,
and clean commit messages that name RDW Labz without mislabeling the license).

Cards live in model_cards/hf/ and are uploaded as README.md. Auth: `HF_TOKEN` env var,
local `~/.cache/huggingface/token` cache, or z13 secret manager `hf_token`.

Usage:
    python3 tools/publish_hf_cards.py                 # upload cards + licence files + assets
    python3 tools/publish_hf_cards.py --public        # also ensure each repo is public
    python3 tools/publish_hf_cards.py --dry-run
    python3 tools/publish_hf_cards.py --only Nitro-35B-A3B-R11
    python3 tools/publish_hf_cards.py --message "Add official SWE-bench Verified 500 result"
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

UPGRADE_PNG = ("upgrade-benchmarks-2026-12-26.png", "assets/upgrade-benchmarks-2026-12-26.png")
REPOS = {
    "Nitro-35B-A3B-R11": (
        "model_cards/hf/Nitro-35B-A3B-R11.md",
        [
            ("banner-nitro.gif", "assets/banner.gif"),
            ("bench2-results.gif", "assets/bench2-results.gif"),
            ("bench2-results.png", "assets/bench2-results.png"),
            ("public-benchmarks.gif", "assets/public-benchmarks.gif"),
            ("public-benchmarks.png", "assets/public-benchmarks.png"),
            UPGRADE_PNG,
        ],
    ),
    "Nitro-Specialists-R11": (
        "model_cards/hf/Nitro-Specialists-R11.md",
        [
            ("banner-specialists.gif", "assets/banner.gif"),
            UPGRADE_PNG,
        ],
    ),
    "RDW-Hybrid": (
        "model_cards/hf/RDW-Hybrid.md",
        [
            ("banner-hybrid.gif", "assets/banner.gif"),
            UPGRADE_PNG,
        ],
    ),
}
ORG = "RDWLabz"


def _secret(name: str) -> str | None:
    env_path = Path("/home/cluer/Projects/secret-manager/wrapper/.env")
    if not env_path.is_file():
        return None
    env = {}
    for line in env_path.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.strip().split("=", 1)
            env[k] = v
    base = f"http://127.0.0.1:{env.get('PORT', '8091')}"
    req = urllib.request.Request(f"{base}/v1/secret/{name}",
                                 headers={"Authorization": "Bearer " + env["AGENT_TOKEN"]})
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.loads(r.read().decode())
    return data.get("value")


def _token() -> str | None:
    cached = Path.home() / ".cache/huggingface/token"
    if cached.is_file():
        return cached.read_text().strip()
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        return _secret("hf_token")
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--org", default=ORG)
    ap.add_argument("--public", action="store_true", help="ensure each repo is public")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default=None, help="comma-separated repo names")
    ap.add_argument("--message", default="Update model card: 3-repo RDW-Hybrid stack and verified benchmarks (RDW Labz)")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None

    from huggingface_hub import CommitOperationAdd, HfApi

    token = _token()
    api = HfApi(token=token)
    who = api.whoami()
    print(f"signed in as: {who.get('name')} (orgs: {[o.get('name') for o in who.get('orgs', [])]})")

    root = Path(__file__).resolve().parent.parent
    for name, (card_rel, assets) in REPOS.items():
        if only and name not in only:
            continue
        repo_id = f"{args.org}/{name}"
        card = root / card_rel
        if not card.is_file():
            print(f"MISSING card: {card}")
            return 1
        pairs = [
            (card, "README.md"),
            (root / "LICENSE", "LICENSE"),
            (root / "LICENSE-APACHE-2.0", "LICENSE-APACHE-2.0"),
            (root / "NOTICE", "NOTICE"),
        ] + [(root / "docs/assets" / src, dst) for src, dst in assets]
        for src, _ in pairs:
            if not src.is_file():
                print(f"MISSING upload source: {src}")
                return 1
        print(f"{repo_id}: one atomic commit with README.md, LICENSE, LICENSE-APACHE-2.0, NOTICE + {len(assets)} assets")
        if not args.dry_run:
            ops = [CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(src)) for src, dst in pairs]
            commit = api.create_commit(
                repo_id=repo_id, repo_type="model", operations=ops, commit_message=args.message,
            )
            if args.public:
                api.update_repo_settings(repo_id=repo_id, repo_type="model", private=False)
            info = api.repo_info(repo_id, repo_type="model")
            print(f"  OK {commit.commit_url} private={info.private} licence={(info.card_data or {}).get('license_name')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
