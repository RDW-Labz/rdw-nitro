#!/usr/bin/env python3
"""Push the RDW-Nitro Hugging Face model cards (README, LICENSE, NOTICE) to the live repos.

Cards live in model_cards/hf/ and are uploaded as README.md. LICENSE and NOTICE are read from
the repository root. Auth: local `hf auth login` token cache, else the z13 secret manager entry
`hf_token` (api at http://127.0.0.1:8091, AGENT_TOKEN from the secret-manager wrapper .env).

Usage:
    python3 tools/publish_hf_cards.py                 # upload cards + licence files
    python3 tools/publish_hf_cards.py --public        # also make each repo public
    python3 tools/publish_hf_cards.py --dry-run
    python3 tools/publish_hf_cards.py --only Nitro-35B-A3B-R11
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

# repo name -> (card file, [(source asset, path in repo), ...])
REPOS = {
    "Nitro-35B-A3B-R11": ("model_cards/hf/Nitro-35B-A3B-R11.md", [("banner-nitro.gif", "assets/banner.gif"), ("bench2-results.gif", "assets/bench2-results.gif"), ("bench2-results.png", "assets/bench2-results.png"), ("public-benchmarks.gif", "assets/public-benchmarks.gif"), ("public-benchmarks.png", "assets/public-benchmarks.png")]),
    "Nitro-Specialists-R11": ("model_cards/hf/Nitro-Specialists-R11.md", [("banner-specialists.gif", "assets/banner.gif")]),
    "RDW-Hybrid": ("model_cards/hf/RDW-Hybrid.md", [("banner-hybrid.gif", "assets/banner.gif")]),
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--org", default=ORG)
    ap.add_argument("--public", action="store_true", help="make each repo public after upload")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default=None, help="comma-separated repo names")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None

    from huggingface_hub import HfApi

    token = _token()
    api = HfApi(token=token)
    who = api.whoami()
    print(f"signed in as: {who.get('name')} (orgs: {[o.get('name') for o in who.get('orgs', [])]})")

    root = Path(__file__).resolve().parent.parent
    for name, (card_rel, asset_names) in REPOS.items():
        if only and name not in only:
            continue
        repo_id = f"{args.org}/{name}"
        card = root / card_rel
        if not card.is_file():
            print(f"MISSING card: {card}")
            return 1
        files = [(card, "README.md"), (root / "LICENSE", "LICENSE"), (root / "LICENSE-APACHE-2.0", "LICENSE-APACHE-2.0"), (root / "NOTICE", "NOTICE")]
        files += [(root / "docs/assets" / a, dst) for a, dst in asset_names]
        print(f"{repo_id}: upload README.md, LICENSE, LICENSE-APACHE-2.0, NOTICE, assets ({len(asset_names)}) (public={args.public})")
        if args.dry_run:
            continue
        for src, dst in files:
            api.upload_file(path_or_fileobj=str(src), path_in_repo=dst, repo_id=repo_id,
                            repo_type="model",
                            commit_message="Update model card: RDW Strata runtime, vision + specialists, Apache-2.0 (RDW Labz)")
        if args.public:
            api.update_repo_settings(repo_id=repo_id, repo_type="model", private=False)
        info = api.repo_info(repo_id, repo_type="model")
        print(f"  OK private={info.private} licence={(info.card_data or {}).get('license')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
