"""Shared fixtures for the tests: a trained world-model checkpoint and rows of data v2.

`ARC3_DREAMER_TEST_RUN` and `ARC3_DREAMER_TEST_DATA` override the defaults.
"""
from __future__ import annotations

import functools
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import arc3_dreamer  # noqa: E402,F401
from arc3_dreamer.paths import DREAMER_ROOT  # noqa: E402

import torch  # noqa: E402


def _locate(env_var: str, rel: str) -> Path:
    if os.environ.get(env_var):
        return Path(os.environ[env_var])
    for base in (DREAMER_ROOT, ROOT.parent / "I-have-a-dreamer"):
        candidate = base / rel
        if candidate.exists():
            return candidate
    return DREAMER_ROOT / rel


RUN = _locate("ARC3_DREAMER_TEST_RUN", "runs/small/v2_supervised_compositional")
DATA = _locate("ARC3_DREAMER_TEST_DATA", "data/v2_slice.pt")


@functools.lru_cache(maxsize=None)
def stage(device: str = "cpu"):
    from arc3_dreamer.world import load_stage
    return load_stage(RUN, torch.device(device))


@functools.lru_cache(maxsize=None)
def data():
    return torch.load(DATA, map_location="cpu", weights_only=False, mmap=True)


def rows(count: int, seed: int = 0):
    d = data()
    total = d["state"].shape[0]
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(total, generator=g)[:count].sort().values
