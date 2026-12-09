"""The critic (docs/project/plan.md, section 2.4): the same per-cell sum as the actor through two blocks of its own,
255 two-hot bins from the summary token, output layer at zero. Auxiliary outputs from the same trunk: the reward and
the continue flag of the step that led to the state, and on success rows of data v2 the recorded distance to the
target. They shape the critic's features only; the returns never read them. A slow copy (EMA, mix 0.02 per update)
regularises the value. With `time_aware`, the trunk reads the steps left in the episode (see actor.py).
"""
from __future__ import annotations

import torch.nn as nn

from arc3_dreamer.actor import Obs, Trunk, out_layer

MAX_DISTANCE = 16


class Critic(nn.Module):
    def __init__(self, enc_dim, prefix, dim=256, depth=2, heads=8, mlp_dim=512, bins=255, time_aware=False):
        super().__init__()
        self.trunk = Trunk(enc_dim, prefix, dim, depth, heads, mlp_dim, time_aware)
        self.hidden = nn.Sequential(nn.Linear(dim, dim), nn.SiLU())
        self.value = out_layer(dim, bins, 0.0)
        self.reward = out_layer(dim, bins, 0.0)
        self.cont = nn.Linear(dim, 1)
        self.distance = nn.Linear(dim, MAX_DISTANCE + 1)

    def forward(self, obs: Obs, aux: bool = False):
        h = self.hidden(self.trunk(obs)[:, 0])
        if not aux:
            return self.value(h)
        return {"value": self.value(h), "reward": self.reward(h), "cont": self.cont(h).squeeze(-1),
                "distance": self.distance(h)}
