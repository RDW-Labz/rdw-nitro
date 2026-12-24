#!/usr/bin/env python3
"""Create or update the RDW-Nitro Hugging Face model repos and upload the cards only.

Usage:
    python3 tools/create_hf_repos.py                      # create private repos + upload README cards
    python3 tools/create_hf_repos.py --public             # also make the repos public
    python3 tools/create_hf_repos.py --org RDWLabz --only rdw-nitro-35b-a3b-GGUF

Requires a logged-in HF CLI (`hf auth login`) or HF_TOKEN with write scope.
Never uploads weights: only the card text is written, to README.md.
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
    ap.add_argument("--public", action="store_true", help="make each repo public after upload")
    ap.add_argument("--only", default=None, help="comma-separated repo names to touch")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    only = set(args.only.split(",")) if args.only else None
    root = Path(__file__).resolve().parent.parent
    api = HfApi()
    who = api.whoami()
    print(f"signed in as: {who.get('name')} (orgs: {[o.get('name') for o in who.get('orgs', [])]})")

    for name, card_rel, desc in REPOS:
        if only and name not in only:
            continue
        repo_id = f"{args.org}/{name}"
        card = root / card_rel
        if not card.is_file():
            print(f"MISSING card: {card}")
            return 1
        print(f"{repo_id}: upload README.md (private={not args.public}) -> {desc}")
        if args.dry_run:
            continue
        api.create_repo(repo_id=repo_id, repo_type="model", private=not args.public, exist_ok=True)
        api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md",
                        repo_id=repo_id, repo_type="model")
        api.update_repo_settings(repo_id=repo_id, repo_type="model", private=not args.public)
        print(f"  OK https://huggingface.co/{repo_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
