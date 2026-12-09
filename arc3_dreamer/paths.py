"""Locate the companion world-model repository (`arc-world-model`) and its embedded `arc3` interpreter.

Defaults to a sibling `arc-world-model/` checkout (with `arc3/` inside it), falling back to legacy
`I-have-a-dreamer/` and `arc3/` siblings if present. Override with `WORLD_MODEL_ROOT` (or `DREAMER_ROOT`)
and `ARC3_ROOT`.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict

HERE = Path(__file__).resolve().parents[1]


def _default_world_model_root() -> Path:
    env = os.environ.get("WORLD_MODEL_ROOT") or os.environ.get("DREAMER_ROOT")
    if env:
        return Path(env).resolve()
    for name in ("arc-world-model", "I-have-a-dreamer"):
        candidate = HERE.parent / name
        if candidate.is_dir():
            return candidate.resolve()
    return (HERE.parent / "arc-world-model").resolve()


def _default_arc3_root(world_model_root: Path) -> Path:
    env = os.environ.get("ARC3_ROOT")
    if env:
        return Path(env).resolve()
    embedded = world_model_root / "arc3"
    if embedded.is_dir():
        return embedded.resolve()
    return (HERE.parent / "arc3").resolve()


DREAMER_ROOT = _default_world_model_root()
ARC3_ROOT = _default_arc3_root(DREAMER_ROOT)


def setup() -> None:
    """Put both repositories on `sys.path`, arc3 first (`action_space`, `reward`, `buffer.interpreter`)
    followed by `arc-world-model` (`src.dreamer...`)."""
    for root in (ARC3_ROOT, DREAMER_ROOT):
        if not root.is_dir():
            raise FileNotFoundError(f"{root} not found; set WORLD_MODEL_ROOT / ARC3_ROOT")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip()


def source_hash(root: Path) -> str:
    """md5 over the relative paths and bytes of every .py file under `root`, skipping virtual environments."""
    digest = hashlib.md5()
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).parts
        if any(p.startswith(".") or p in ("__pycache__", "venv", "site-packages") for p in parts):
            continue
        digest.update("/".join(parts).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def provenance(root: Path) -> Dict[str, object]:
    try:
        return {"path": str(root), "commit": _git(root, "rev-parse", "HEAD"),
                "dirty": bool(_git(root, "status", "--porcelain")), "source_md5": source_hash(root)}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"path": str(root), "commit": None, "dirty": None, "source_md5": source_hash(root)}


def all_provenance() -> Dict[str, Dict[str, object]]:
    return {"arc3_dreamer": provenance(HERE), "dreamer": provenance(DREAMER_ROOT), "arc3": provenance(ARC3_ROOT)}
