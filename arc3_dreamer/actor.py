"""The chained actor and the 2,070-way baseline (docs/project/plan.md, section 2.3).

Both read the frozen encoder's tokens of the grid and of the target, summed cell by cell with a learned mark where
the two differ, through blocks of their own (the `Trunk`). The chained actor then picks the colour rule from the
summary token, asks the world for that rule's colour, picks the selection given the rule and the colour, asks the
world for the mask, and picks the transformation given the mask added to the cell tokens. It reads only the grid, the
target, the colour and the mask, which the interpreter also defines, so the same actor runs in the model or in the
interpreter. Each categorical is mixed with 1% uniform. log pi is the sum of the three; the entropy term is the sum of
the three conditional entropies at the sampled prefix.

The baseline reads one softmax over all 2,070 triples from the summary token: no chain, no look-ahead.

With `time_aware`, the trunk also adds a learned embedding of the steps left in the episode (0 to 16) to every token
(plan.md, section 2.9). The embedding starts at zero, so a new actor behaves as one without it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from arc3_dreamer.core import entropy, sample, unimix_log_probs
from arc3_dreamer.env import LIMIT

SIZES = (23, 5, 18)
NUM_ACTIONS = SIZES[0] * SIZES[1] * SIZES[2]
NUM_COLOURS = 12          # the world model's colour classes; the interpreter gives 0..10
UNIMIX = 0.01


def encode_triples(actions: torch.Tensor) -> torch.Tensor:
    """(n, 3) -> action numbers, arc3's order: (colour * 5 + selection) * 18 + transform."""
    return (actions[:, 0] * SIZES[1] + actions[:, 1]) * SIZES[2] + actions[:, 2]


def decode_index(index: torch.Tensor) -> torch.Tensor:
    colour, rest = index // (SIZES[1] * SIZES[2]), index % (SIZES[1] * SIZES[2])
    return torch.stack([colour, rest // SIZES[2], rest % SIZES[2]], 1)


@dataclass
class Obs:
    """What actor and critic read about a batch of (grid, target) pairs."""
    grid_tokens: torch.Tensor       # (B, P + H*W, D) frozen encoder tokens
    target_tokens: torch.Tensor     # (B, P + H*W, D)
    pad: torch.Tensor               # (B, P + H*W) True where padded
    grids: torch.Tensor             # (B, H, W) long, -1 padding
    targets: torch.Tensor           # (B, H, W)
    left: Optional[torch.Tensor] = None   # (B,) long, steps left in the episode; None means a fresh start (LIMIT)

    def _fields(self):
        return (self.grid_tokens, self.target_tokens, self.pad, self.grids, self.targets)

    def take(self, rows) -> "Obs":
        return Obs(*(x[rows] for x in self._fields()), None if self.left is None else self.left[rows])

    def repeat(self, k: int) -> "Obs":
        return Obs(*(x.repeat_interleave(k, 0) for x in self._fields()),
                   None if self.left is None else self.left.repeat_interleave(k, 0))


def out_layer(dim: int, size: int, scale: float) -> nn.Linear:
    layer = nn.Linear(dim, size)
    with torch.no_grad():
        layer.weight.mul_(scale)
        layer.bias.zero_()
    return layer


def _block(dim, heads, mlp_dim):
    from src.dreamer.nn.blocks import PreNormTransformerBlock
    return PreNormTransformerBlock(emb_dim=dim, heads=heads, mlp_dim=mlp_dim, dropout=0.0)


class Trunk(nn.Module):
    """Per cell: the grid's token + the target's token + a learned mark where they differ (+ the steps-left embedding,
    if time-aware); then `depth` blocks."""

    def __init__(self, enc_dim, prefix, dim, depth, heads, mlp_dim, time_aware: bool = False):
        super().__init__()
        self.time = None
        if time_aware:
            self.time = nn.Embedding(LIMIT + 1, dim)
            nn.init.zeros_(self.time.weight)
        self.prefix = prefix
        self.grid_in = nn.Linear(enc_dim, dim)
        self.target_in = nn.Linear(enc_dim, dim)
        self.differs = nn.Parameter(torch.randn(dim) * 0.02)
        self.blocks = nn.ModuleList([_block(dim, heads, mlp_dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, obs: Obs) -> torch.Tensor:
        x = self.grid_in(obs.grid_tokens) + self.target_in(obs.target_tokens)
        differs = (obs.grids != obs.targets).reshape(x.shape[0], -1).float()
        x = x + F.pad(differs, (self.prefix, 0)).unsqueeze(-1) * self.differs
        if self.time is not None:
            left = obs.left if obs.left is not None else torch.full((x.shape[0],), LIMIT, device=x.device)
            x = x + self.time(left.clamp(0, LIMIT)).unsqueeze(1)
        for block in self.blocks:
            x = block(x, src_key_padding_mask=obs.pad)
        return self.norm(x)


@dataclass
class Step:
    actions: torch.Tensor      # (B, 3)
    colour: torch.Tensor       # (B,) what the world gave for the chosen rule
    mask: torch.Tensor         # (B, H, W) bool


class ChainedActor(nn.Module):
    chained = True

    def __init__(self, enc_dim, prefix, dim=256, depth=3, heads=8, mlp_dim=512, embed=32, outscale=0.01,
                 time_aware=False):
        super().__init__()
        from src.dreamer.nn.prediction_heads import ConditionedTokenTransformer
        self.prefix = prefix
        self.trunk = Trunk(enc_dim, prefix, dim, depth, heads, mlp_dim, time_aware)
        self.rule = nn.Embedding(SIZES[0], embed)
        self.selection = nn.Embedding(SIZES[1], embed)
        self.colour = nn.Embedding(NUM_COLOURS, embed)
        self.colour_out = out_layer(dim, SIZES[0], outscale)
        self.select_block = ConditionedTokenTransformer(dim, 2 * embed, 1, heads, mlp_dim, 0.0)
        self.select_out = out_layer(dim, SIZES[1], outscale)
        self.mask_vector = nn.Parameter(torch.randn(dim) * 0.02)
        self.transform_block = ConditionedTokenTransformer(dim, 3 * embed, 1, heads, mlp_dim, 0.0)
        self.transform_out = out_layer(dim, SIZES[2], outscale)

    # ---- the three conditionals ----------------------------------------------------------------------------------- #
    def colour_logp(self, U):
        return unimix_log_probs(self.colour_out(U[:, 0]), UNIMIX)

    def selection_logp(self, U, pad, c, colour):
        condition = torch.cat([self.rule(c), self.colour(colour)], -1)
        return unimix_log_probs(self.select_out(self.select_block(U, pad, condition)[:, 0]), UNIMIX)

    def transform_logp(self, U, pad, c, s, colour, mask):
        cells = U[:, self.prefix:] + mask.reshape(U.shape[0], -1).float().unsqueeze(-1) * self.mask_vector
        tokens = torch.cat([U[:, : self.prefix], cells], 1)
        condition = torch.cat([self.rule(c), self.selection(s), self.colour(colour)], -1)
        return unimix_log_probs(self.transform_out(self.transform_block(tokens, pad, condition)[:, 0]), UNIMIX)

    # ---- acting --------------------------------------------------------------------------------------------------- #
    def act(self, obs: Obs, world, generator=None) -> Step:
        """Sample a triple, driving the world's three calls; the world ends on the new grid."""
        U = self.trunk(obs)
        c = sample(self.colour_logp(U), generator)
        colour = world.colour(c)
        s = sample(self.selection_logp(U, obs.pad, c, colour), generator)
        mask = world.mask(s)
        t = sample(self.transform_logp(U, obs.pad, c, s, colour, mask), generator)
        world.next(t)
        return Step(torch.stack([c, s, t], 1), colour, mask)

    def log_prob_entropy(self, obs: Obs, step: Step):
        """log pi of the taken triple and the sum of the conditional entropies at its prefix, with gradient."""
        U = self.trunk(obs)
        c, s, t = step.actions.unbind(1)
        lc = self.colour_logp(U)
        ls = self.selection_logp(U, obs.pad, c, step.colour)
        lt = self.transform_logp(U, obs.pad, c, s, step.colour, step.mask)
        logp = lc.gather(1, c[:, None]) + ls.gather(1, s[:, None]) + lt.gather(1, t[:, None])
        return logp.squeeze(1), entropy(lc) + entropy(ls) + entropy(lt)

    def supervised_loss(self, obs: Obs, step: Step):
        """Cross-entropy of each part of a recorded triple, given the true colour and mask. The colour rule is not
        scored where the selection ignores the colour (all_cells = 0, grid_border = 4): its label is arbitrary there."""
        U = self.trunk(obs)
        c, s, t = step.actions.unbind(1)
        lc = self.colour_logp(U).gather(1, c[:, None]).squeeze(1)
        ls = self.selection_logp(U, obs.pad, c, step.colour).gather(1, s[:, None]).squeeze(1)
        lt = self.transform_logp(U, obs.pad, c, s, step.colour, step.mask).gather(1, t[:, None]).squeeze(1)
        uses_colour = (s != 0) & (s != 4)
        return -(lc * uses_colour).sum() / uses_colour.sum().clamp(min=1) - ls.mean() - lt.mean()

    def joint_log_probs(self, obs: Obs, colours: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """log pi of all 2,070 triples, (B, 2070) in arc3's order, from every rule's colour (B, 23) and every
        (rule, selection)'s mask (B, 23, 5, H, W)."""
        n_c, n_s, n_t = SIZES
        rows = obs.grids.shape[0]
        U = self.trunk(obs)
        lc = self.colour_logp(U)
        U1, pad1 = U.repeat_interleave(n_c, 0), obs.pad.repeat_interleave(n_c, 0)
        c1 = torch.arange(n_c, device=U.device).repeat(rows)
        col1 = colours.reshape(-1)
        ls = self.selection_logp(U1, pad1, c1, col1).view(rows, n_c, n_s)
        U2, pad2 = U1.repeat_interleave(n_s, 0), pad1.repeat_interleave(n_s, 0)
        c2, col2 = c1.repeat_interleave(n_s), col1.repeat_interleave(n_s)
        s2 = torch.arange(n_s, device=U.device).repeat(rows * n_c)
        lt = self.transform_logp(U2, pad2, c2, s2, col2, masks.reshape(rows * n_c * n_s, *masks.shape[-2:]))
        lt = lt.view(rows, n_c, n_s, n_t)
        return (lc[:, :, None, None] + ls[:, :, :, None] + lt).reshape(rows, NUM_ACTIONS)


class FlatActor(nn.Module):
    """One softmax over all 2,070 triples."""
    chained = False

    def __init__(self, enc_dim, prefix, dim=256, depth=3, heads=8, mlp_dim=512, outscale=0.01, time_aware=False, **_):
        super().__init__()
        self.trunk = Trunk(enc_dim, prefix, dim, depth, heads, mlp_dim, time_aware)
        self.out = out_layer(dim, NUM_ACTIONS, outscale)

    def logp(self, U):
        return unimix_log_probs(self.out(U[:, 0]), UNIMIX)

    def act(self, obs: Obs, world, generator=None) -> Step:
        index = sample(self.logp(self.trunk(obs)), generator)
        actions = decode_index(index)
        colour = world.colour(actions[:, 0])
        mask = world.mask(actions[:, 1])
        world.next(actions[:, 2])
        return Step(actions, colour, mask)

    def log_prob_entropy(self, obs: Obs, step: Step):
        l = self.logp(self.trunk(obs))
        return l.gather(1, encode_triples(step.actions)[:, None]).squeeze(1), entropy(l)

    def joint_log_probs(self, obs: Obs, colours=None, masks=None) -> torch.Tensor:
        return self.logp(self.trunk(obs))


def build_actor(kind: str, enc_dim: int, prefix: int, **kwargs) -> nn.Module:
    if kind == "chained":
        return ChainedActor(enc_dim, prefix, **kwargs)
    if kind == "flat":
        kwargs.pop("embed", None)
        return FlatActor(enc_dim, prefix, **kwargs)
    raise ValueError(kind)
