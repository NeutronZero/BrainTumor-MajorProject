"""Versioned config loading with SHA256 hashes — §27 reproducibility."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dict(obj: dict) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config_with_hash(path: Path) -> tuple[dict, str]:
    cfg = load_yaml(path)
    return cfg, sha256_dict(cfg)


def get_project_root(anchor: Path | None = None) -> Path:
    """Find repository root by walking up to find pyproject.toml or .git."""
    cur = (anchor or Path(__file__)).resolve()
    base = cur.parent if cur.is_file() else cur
    for parent in [base] + list(base.parents):
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent
    return base
