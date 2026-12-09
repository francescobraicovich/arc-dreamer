"""Start pairs for dreams and episodes, rows for the supervised start, and the fixed evaluation set (section 3.1).

Data v2 (arc3/buffer/data_v2.py): every row is one step of a trajectory in a group; a group is one (start, target)
pair with its success trajectory (kind 0) and negatives (kinds 1, 2). Split 0/1/2 = train/val/test; category
0/1/2/3 = random / re-ARC / ARC train / ARC eval grids.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from arc3_dreamer.env import LIMIT

CATEGORIES = ("random", "rearc", "arc_train", "arc_eval")
DEPTH_STRATA = ((1, 1), (2, 2), (3, 3), (4, 4), (5, 99))


def stratum_name(low: int, high: int) -> str:
    return str(low) if low == high else f"{low}+"


def load(path, mmap: bool = True) -> Dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=False, mmap=mmap)


def load_train(path, split: int = 0) -> Dict[str, torch.Tensor]:
    """The training split in memory: every row's (state, target) and recorded distance; for success rows also the
    action, the colour and the mask (the supervised start)."""
    d = load(path)
    rows = (d["split"] == split).nonzero().flatten()
    out = {"state": d["state"][rows].clone(), "target": d["target_state"][rows].clone(),
           "distance": d["step_distance_to_target"][rows].clone()}
    success = (d["kind"][rows] == 0).nonzero().flatten()
    picked = rows[success]
    out["sup_index"] = success
    out["sup_actions"] = torch.stack([d["action_colour"][picked], d["action_selection"][picked],
                                      d["action_transform"][picked]], 1).long()
    out["sup_colour"] = d["colour"][picked].long().clone()
    out["sup_mask"] = (d["selection_mask"][picked] == 1).clone()
    return out


class PairSampler:
    """Start pairs: from the offline rows, and, once it can fill half a batch, half from the pairs the actor reached in
    real episodes (the online part). Each pair has the steps left in its episode: the step limit for an offline row,
    what was left when it was reached for an online one."""

    def __init__(self, train: Dict[str, torch.Tensor], online_capacity: int = 100_000, seed: int = 0):
        self.train = train
        self.n = train["state"].shape[0]
        self.rng = np.random.default_rng(seed)
        self.capacity = online_capacity
        shape = train["state"].shape[1:]
        self.online_state = torch.empty((online_capacity, *shape), dtype=torch.int8)
        self.online_target = torch.empty((online_capacity, *shape), dtype=torch.int8)
        self.online_left = torch.empty(online_capacity, dtype=torch.int8)
        self.online_size = 0
        self.online_next = 0

    def add_online(self, states: torch.Tensor, targets: torch.Tensor, left: Optional[torch.Tensor] = None):
        n = min(len(states), self.capacity)
        slots = (self.online_next + torch.arange(n)) % self.capacity
        self.online_state[slots] = states[-n:].to(torch.int8).cpu()
        self.online_target[slots] = targets[-n:].to(torch.int8).cpu()
        self.online_left[slots] = (torch.full((n,), LIMIT) if left is None else left[-n:]).to(torch.int8).cpu()
        self.online_next = int((self.online_next + n) % self.capacity)
        self.online_size = min(self.online_size + n, self.capacity)

    def offline(self, n: int):
        index = torch.as_tensor(self.rng.integers(self.n, size=n))
        return self.train["state"][index].long(), self.train["target"][index].long(), self.train["distance"][index].long()

    def __call__(self, n: int, with_distance: bool = False):
        """(starts, targets), or with `with_distance` (starts, targets, distance, steps left); distance is -1 where
        unknown (online pairs)."""
        half = n // 2 if self.online_size >= n // 2 and n >= 2 else 0
        s, t, dist = self.offline(n - half)
        left = torch.full((n - half,), LIMIT, dtype=torch.long)
        if half:
            index = torch.as_tensor(self.rng.integers(self.online_size, size=half))
            s = torch.cat([s, self.online_state[index].long()])
            t = torch.cat([t, self.online_target[index].long()])
            dist = torch.cat([dist, torch.full((half,), -1, dtype=torch.long)])
            left = torch.cat([left, self.online_left[index].long()])
        return (s, t, dist, left) if with_distance else (s, t)

    def supervised(self, n: int):
        index = torch.as_tensor(self.rng.integers(len(self.train["sup_index"]), size=n))
        rows = self.train["sup_index"][index]
        return (self.train["state"][rows].long(), self.train["target"][rows].long(), self.train["sup_actions"][index],
                self.train["sup_colour"][index], self.train["sup_mask"][index])


# ---- the evaluation set ----------------------------------------------------------------------------------------------- #
def group_starts(d: Dict[str, torch.Tensor], split: int) -> Dict[str, torch.Tensor]:
    first = ((d["kind"] == 0) & (d["step_index"] == 0) & (d["split"] == split)).nonzero().flatten()
    return {"state": d["state"][first].clone(), "target": d["target_state"][first].clone(),
            "pruned_depth": d["pruned_depth"][first].long().clone(), "depth": d["depth"][first].long().clone(),
            "category": d["category"][first].long().clone(), "group_id": d["group_id"][first].clone()}


def make_eval_set(sources, per_cell: int = 500, quick_per_cell: int = 50, seed: int = 0, split: int = 1):
    """One pair per validation group, at most `per_cell` per (category, depth stratum), drawn with `seed`; the first
    `quick_per_cell` of each cell's draw form the quick subset used during training."""
    parts = [group_starts(load(path), split) for path in sources]
    allg = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    rng = np.random.default_rng(seed)
    keep, quick, cells = [], [], {}
    for category in sorted(set(allg["category"].tolist())):
        for low, high in DEPTH_STRATA:
            members = ((allg["category"] == category) & (allg["pruned_depth"] >= low)
                       & (allg["pruned_depth"] <= high)).nonzero().flatten().numpy()
            chosen = rng.permutation(members)[:per_cell]
            keep.extend(chosen.tolist())
            quick.extend(chosen[:quick_per_cell].tolist())
            cells[f"{CATEGORIES[category]}/{stratum_name(low, high)}"] = {"available": int(len(members)),
                                                                         "chosen": int(len(chosen))}
    order = np.asarray(keep)
    out = {k: v[torch.as_tensor(order)] for k, v in allg.items()}
    out["quick"] = torch.as_tensor(np.isin(order, np.asarray(quick)))
    return out, cells


def tensor_md5(tensors: Dict[str, torch.Tensor]) -> str:
    digest = hashlib.md5()
    for name in sorted(tensors):
        digest.update(name.encode())
        digest.update(tensors[name].contiguous().numpy().tobytes())
    return digest.hexdigest()
