"""arc3's reward v1 (`arc3/reward.py: step_outcome`) on batches of padded grids, on any device.

Every grid here has the shape of its target (no action changes a shape, and data v2 builds every target from its
start), so the overlap is the share of equal cells and the shape penalty never applies. The shapes are checked, not
assumed. Progress is computed from integer counts, `(equal_after - equal_before) * scale / cells`, so the `reward <= 0`
branch cannot flip on rounding. It is computed in float32 (MPS has no float64), so it agrees with `step_outcome` to
float32 rounding (tests/test_reward.py checks both against each other).

Names: arc3 calls a one-colour grid "truncated", but it ends the episode with no value after it. Here it is
`one_colour`, and `terminal = solved | one_colour`. The 16-step limit is a different thing (`limit` in env.py): the
value after it is bootstrapped.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

PAD = -1


@dataclass(frozen=True)
class RewardConstants:
    scale: float = 100.0
    step_penalty: float = 1.0
    no_change_penalty: float = 5.0
    trunc_penalty: float = 100.0
    completion_bonus: float = 25.0


def batched_step_outcome(prev: torch.Tensor, nxt: torch.Tensor, target: torch.Tensor,
                         constants: RewardConstants = RewardConstants(), check_shapes: bool = True):
    """(B, H, W) padded grids -> reward (B,) float32, solved (B,) bool, one_colour (B,) bool."""
    if check_shapes:
        pad = prev == PAD
        if not (torch.equal(pad, nxt == PAD) and torch.equal(pad, target == PAD)):
            raise ValueError("a grid and its target or successor differ in shape")
    rows = prev.shape[0]
    prev, nxt, target = prev.reshape(rows, -1), nxt.reshape(rows, -1), target.reshape(rows, -1)
    real = prev != PAD
    cells = real.sum(1)
    unchanged = (nxt == prev).all(1)
    before = ((prev == target) & real).sum(1)
    after = ((nxt == target) & real).sum(1)
    progress = (after - before).float() * constants.scale / cells.float()
    reward = torch.where(after > before, progress, progress - constants.step_penalty)
    reward = torch.where(unchanged, torch.full_like(reward, -constants.no_change_penalty), reward)
    solved = (nxt == target).all(1)
    big = torch.iinfo(torch.int16).max
    low = torch.where(real, nxt.short(), torch.full_like(nxt, big, dtype=torch.int16)).amin(1)
    high = torch.where(real, nxt.short(), torch.full_like(nxt, -big, dtype=torch.int16)).amax(1)
    one_colour = low == high
    reward = reward + solved.float() * constants.completion_bonus
    reward = reward - (one_colour & ~solved).float() * constants.trunc_penalty
    return reward, solved, one_colour
