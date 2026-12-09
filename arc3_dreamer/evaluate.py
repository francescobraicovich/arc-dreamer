"""Success in the interpreter, from (start, target) pairs, with the 16-step limit (section 3.1).

A trained actor acts greedily: the triple of highest joint probability among all 2,070 (for the chained actor this
enumerates every rule's colour and every (rule, selection)'s mask in the world, then scores every triple). The random
policy draws uniformly among the 2,070. Rows that finish leave the batch, so no work is spent on them.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from arc3_dreamer.actor import NUM_ACTIONS, Obs, decode_index
from arc3_dreamer.env import LIMIT
from arc3_dreamer.reward import batched_step_outcome


@torch.no_grad()
def greedy_triples(actor, obs: Obs, world, chunk: int = 32) -> torch.Tensor:
    if getattr(actor, "chained", False):
        colours, masks = world.enumerate()
        best = []
        for lo in range(0, obs.grids.shape[0], chunk):
            rows = slice(lo, lo + chunk)
            best.append(actor.joint_log_probs(obs.take(rows), colours[rows], masks[rows]).argmax(1))
        index = torch.cat(best)
    else:
        index = actor.joint_log_probs(obs).argmax(1)
    return decode_index(index)


@torch.no_grad()
def run_episodes(starts: torch.Tensor, targets: torch.Tensor, world, encoder, actor=None, limit: int = LIMIT,
                 batch: int = 512, seed: int = 0, chunk: int = 32) -> Dict[str, np.ndarray]:
    """Per pair: solved (bool), steps taken (to the end), return, and steps that left the grid unchanged (a diagnostic
    for greedy actors that repeat a no-op; no rule reads it). `actor=None` is the uniform random policy."""
    n = starts.shape[0]
    solved = np.zeros(n, dtype=bool)
    one_colour = np.zeros(n, dtype=bool)
    steps = np.zeros(n, dtype=np.int64)
    returns = np.zeros(n, dtype=np.float64)
    noop_steps = np.zeros(n, dtype=np.int64)
    g = torch.Generator().manual_seed(seed)
    device = encoder.device
    for lo in range(0, n, batch):
        idx = np.arange(lo, min(n, lo + batch))
        grids = starts[idx].to(device).long()
        target = targets[idx].to(device).long()
        target_tokens, _ = encoder(target)
        active = np.ones(len(idx), dtype=bool)
        for k in range(limit):
            live = np.nonzero(active)[0]
            if len(live) == 0:
                break
            live_t = torch.as_tensor(live, device=device)
            world.reset(grids[live_t], encode=actor is not None)     # the random policy reads no tokens
            if actor is None:
                triples = torch.stack([torch.randint(s, (len(live),), generator=g) for s in (23, 5, 18)], 1)
            else:
                left = torch.full((len(live),), limit - k, device=device)        # every pair starts at the limit
                obs = Obs(world.tokens, target_tokens[live_t], world.pad, world.grids, target[live_t], left)
                triples = greedy_triples(actor, obs, world, chunk)
            prev = world.grids.clone()
            nxt = world.apply(triples.to(device))
            reward, s, oc = batched_step_outcome(prev, nxt, target[live_t])
            grids[live_t] = nxt
            rows = idx[live]
            steps[rows] += 1
            returns[rows] += reward.cpu().numpy()
            noop_steps[rows] += (nxt == prev).flatten(1).all(1).cpu().numpy()
            s, oc = s.cpu().numpy(), oc.cpu().numpy()
            solved[rows] |= s
            one_colour[rows] |= oc & ~s
            active[live[s | oc]] = False
    return {"solved": solved, "one_colour": one_colour, "steps": steps, "returns": returns,
            "noop_steps": noop_steps}


def summarise(results: Dict[str, np.ndarray], eval_set: Dict[str, torch.Tensor], mask: Optional[np.ndarray] = None):
    from arc3_dreamer.data import CATEGORIES, DEPTH_STRATA, stratum_name
    out = {}
    category = eval_set["category"].numpy()
    depth = eval_set["pruned_depth"].numpy()
    keep = np.ones(len(category), dtype=bool) if mask is None else mask
    solved = results["solved"]
    for low, high in DEPTH_STRATA:
        in_depth = keep & (depth >= low) & (depth <= high)
        name = stratum_name(low, high)
        if in_depth.any():
            out[f"all/{name}"] = {"n": int(in_depth.sum()), "success": float(solved[in_depth].mean())}
        for c in sorted(set(category.tolist())):
            cell = in_depth & (category == c)
            if cell.any():
                out[f"{CATEGORIES[c]}/{name}"] = {"n": int(cell.sum()), "success": float(solved[cell].mean())}
    return out
