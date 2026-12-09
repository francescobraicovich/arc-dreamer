"""The real environment: n episodes at once in the interpreter, each from a (start, target) pair, cut after 16 steps.

An episode ends at the target, at a one-colour grid (both terminal: no value after them), or at the step limit (not
terminal: its value is bootstrapped). A finished row restarts at once from a new pair, so the batch stays full. The
actor drives the world's three calls itself (it must see the colour and the mask between its choices); `record` then
scores the step and restarts what finished.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List

import torch

from arc3_dreamer.reward import batched_step_outcome

LIMIT = 16


@dataclass
class Episode:
    grids: List[torch.Tensor] = field(default_factory=list)          # states s_0 .. s_T, (H, W) each
    actions: List[torch.Tensor] = field(default_factory=list)        # (3,) each
    rewards: List[float] = field(default_factory=list)
    target: torch.Tensor = None
    terminal: bool = False                                           # ended at the target or a one-colour grid
    solved: bool = False


class RealEnv:
    """`sample(n)` returns n (start, target) pairs as two (n, H, W) tensors."""

    def __init__(self, world, n: int, sample: Callable, limit: int = LIMIT, keep_episodes: bool = True):
        self.world, self.n, self.sample, self.limit = world, n, sample, limit
        self.keep = keep_episodes
        starts, self.targets = sample(n)
        self.targets = self.targets.to(world.device).long()
        world.reset(starts)
        self.steps = torch.zeros(n, dtype=torch.long, device=world.device)
        self.returns = torch.zeros(n, device=world.device)
        self._open = [self._new_episode(i) for i in range(n)] if keep_episodes else None
        self.finished: List[Episode] = []
        self.counts = {"episodes": 0, "solved": 0, "one_colour": 0, "cut": 0, "steps": 0}

    def _new_episode(self, row: int) -> Episode:
        return Episode(grids=[self.world.grids[row].cpu()], target=self.targets[row].cpu())

    def record(self, prev: torch.Tensor, actions: torch.Tensor):
        """Score the step the world just took from `prev`; restart finished rows. Returns reward, terminal, cut."""
        nxt = self.world.grids
        reward, solved, one_colour = batched_step_outcome(prev, nxt, self.targets)
        self.steps += 1
        terminal = solved | one_colour
        cut = (self.steps >= self.limit) & ~terminal
        done = terminal | cut
        self.counts["steps"] += self.n
        if self.keep:
            nxt_cpu, act_cpu, rew_cpu = nxt.cpu(), actions.cpu(), reward.cpu()
            for row in range(self.n):
                ep = self._open[row]
                ep.grids.append(nxt_cpu[row])
                ep.actions.append(act_cpu[row])
                ep.rewards.append(float(rew_cpu[row]))
        rows = done.nonzero().flatten()
        if len(rows):
            self.counts["episodes"] += len(rows)
            self.counts["solved"] += int(solved[rows].sum())
            self.counts["one_colour"] += int((one_colour & ~solved)[rows].sum())
            self.counts["cut"] += int(cut[rows].sum())
            if self.keep:
                for row in rows.tolist():
                    ep = self._open[row]
                    ep.terminal, ep.solved = bool(terminal[row]), bool(solved[row])
                    self.finished.append(ep)
            starts, targets = self.sample(len(rows))
            self.world.replace(rows, starts.to(self.world.device))
            self.targets[rows] = targets.to(self.world.device).long()
            self.steps[rows] = 0
            if self.keep:
                for row in rows.tolist():
                    self._open[row] = self._new_episode(row)
        return reward, terminal, cut

    def take_finished(self) -> List[Episode]:
        out, self.finished = self.finished, []
        return out
