"""Pytest configuration for kv_conformal_router tests (stdlib-only package)."""
from __future__ import annotations

from pathlib import Path
import sys

PKG_PARENT = Path(__file__).resolve().parents[2]  # <repo>/experiments
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
