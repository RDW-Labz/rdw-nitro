#!/usr/bin/env python3
"""Create the RDW-Nitro Hugging Face model repos in private state and upload the cards only.

Usage:
    python3 tools/create_hf_repos.py            # creates private repos + uploads README cards
    python3 tools/create_hf_repos.py --org RDWLabz

Requires a logged-in HF CLI (`hf auth login`) or HF_TOKEN with write scope.
Never uploads weights: any file other than README.md is refused.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPOS = [
    ("rdw-nitro-35b-a3b", "model_cards/rdw-nitro-35b-a3b.md", "RDW-Nitro-35B-A3B (R11) BF16"),
    ("rdw-nitro-35b-a3b-GGUF", "model_cards/rdw-nitro-35b-a3b-GGUF.md", "RDW-Nitro-35B-A3B (R11) GGUF"),
    ("rdw-nitro-35b-a3b-NVFP4", "model_cards/rdw-nitro-35b-a3b-NVFP4.md", "RDW-Nitro-35B-A3B (R11) NVFP4 for RTX 5090"),
    ("rdw-nitro-35b-a3b-adapters", "model_cards/rdw-nitro-35b-a3b-adapters.md", "RDW-Nitro-35B-A3B (R11) LoRA + task specialists"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--org", default="RDWLabz", help="HF org or user namespace (default RDWLabz)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    api = HfApi()
    who = api.whoami()
    print(f"signed in as: {who.get('name')} (orgs: {[o.get('name') for o in who.get('orgs', [])]})")

    for name, card_rel, desc in REPOS:
        repo_id = f"{args.org}/{name}"
        card = root / card_rel
        if not card.is_file():
            print(f"MISSING card: {card}")
            return 1
        print(f"{repo_id}: create_repo(private=True) -> {desc}")
        if args.dry_run:
            continue
        url = api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        assert card.name == "README.md", "only model cards may be uploaded by this script"
        api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md",
                        repo_id=repo_id, repo_type="model")
        print(f"  OK {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
