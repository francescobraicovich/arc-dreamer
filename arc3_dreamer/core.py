"""The actor-critic core of DreamerV3, written from the paper's equations and checked against r2dreamer's own functions
(tests/test_core.py; the reference code, MIT, is in tests/reference_r2dreamer.py).

Index convention (docs/project/plan.md, section 2.6). A dream holds states s_0 .. s_H, actions a_0 .. a_{H-1},
rewards r_t for the step s_t -> s_{t+1}, and cont_t = 1 if s_{t+1} is not terminal. Values v_t are of s_t.

    R_t = r_t + gamma * cont_t * ((1 - lambda) * v_{t+1} + lambda * R_{t+1}),    R_H = v_H
    w_t = prod_{k < t} gamma * cont_k                                             (w_0 = 1)

r2dreamer indexes the reward and the terminal flag by the state they lead *into* (its reward[:, t + 1] is our r_t),
and its weights include a factor gamma at t = 0; ours are those weights divided by gamma, a constant.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- two-hot over symexp bins ---------------------------------------------------------------------------------------- #
def symexp(x):
    return torch.sign(x) * torch.expm1(torch.abs(x))


def twohot_bins(count: int = 255, device=None) -> torch.Tensor:
    """symexp of linspace(-20, 0), mirrored: exactly antisymmetric, 0 in the middle (count odd)."""
    if count % 2 != 1:
        raise ValueError("an odd number of bins keeps 0 a bin")
    half = symexp(torch.linspace(-20, 0, (count - 1) // 2 + 1, dtype=torch.float32, device=device))
    return torch.cat([half, -half[:-1].flip(0)])


def twohot_target(x: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """(...,) values -> (..., K) weights on the two bins around each value (all on one bin at the ends)."""
    k = len(bins)
    below = ((bins <= x.unsqueeze(-1)).long().sum(-1) - 1).clamp(0, k - 1)
    above = (k - (bins > x.unsqueeze(-1)).long().sum(-1)).clamp(0, k - 1)
    equal = below == above
    to_below = torch.where(equal, torch.ones_like(x), (bins[below] - x).abs())
    to_above = torch.where(equal, torch.ones_like(x), (bins[above] - x).abs())
    total = to_below + to_above
    return (F.one_hot(below, k).float() * (to_above / total).unsqueeze(-1)
            + F.one_hot(above, k).float() * (to_below / total).unsqueeze(-1))


def twohot_mean(logits: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Expected value, summed symmetrically: the bins are antisymmetric, so pairing p_i with p_{K-1-i} cancels on
    probabilities instead of on products of order 1e8 (which float32 cannot cancel)."""
    probs = logits.float().softmax(-1)
    k = probs.shape[-1]
    m = k // 2
    out = ((probs[..., :m] - probs[..., k - m:].flip(-1)) * bins[:m]).sum(-1)
    if k % 2 == 1:
        out = out + probs[..., m] * bins[m]
    return out


def twohot_loss(logits: torch.Tensor, x: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of (..., K) logits to the two-hot encoding of (...,) values."""
    return -(twohot_target(x.float(), bins) * logits.float().log_softmax(-1)).sum(-1)


# ---- returns --------------------------------------------------------------------------------------------------------- #
@torch.no_grad()
def lambda_return(reward, cont, value, gamma: float, lam: float):
    """(B, H) rewards and continues, (B, H + 1) values -> (B, H) lambda-returns."""
    horizon = reward.shape[1]
    assert cont.shape == reward.shape and value.shape[1] == horizon + 1
    out = [value[:, -1]]
    for t in reversed(range(horizon)):
        out.append(reward[:, t] + gamma * cont[:, t] * ((1 - lam) * value[:, t + 1] + lam * out[-1]))
    return torch.stack(out[::-1][:-1], 1)


@torch.no_grad()
def episode_returns(reward, cont, value, length, gamma: float, lam: float):
    """Lambda-returns of real episodes padded to a common length: (N, L) rewards and continues, (N, L + 1) values,
    (N,) lengths T. For t >= T the return is the value itself, so R_T = v_T (a cut episode bootstraps there; a
    terminal one has cont_{T-1} = 0 and never reads it). Only t < T is meaningful."""
    steps = reward.shape[1]
    out = [value[:, -1]]
    for t in reversed(range(steps)):
        r = reward[:, t] + gamma * cont[:, t] * ((1 - lam) * value[:, t + 1] + lam * out[-1])
        out.append(torch.where(t < length, r, value[:, t]))
    return torch.stack(out[::-1][:-1], 1)


def dream_weights(cont, gamma: float):
    """(B, H) continues -> (B, H + 1) weights w_t = prod_{k<t} gamma * cont_k."""
    ones = torch.ones_like(cont[:, :1])
    return torch.cat([ones, torch.cumprod(gamma * cont, 1)], 1)


class ReturnNorm(nn.Module):
    """The scale of the advantages: an EMA (alpha 0.01, from 0) of the 5th and 95th percentiles of the returns,
    S = max(1, p95 - p5). The offset cancels in R - v and is not used."""

    def __init__(self, alpha: float = 0.01, low: float = 0.05, high: float = 0.95):
        super().__init__()
        self.alpha = alpha
        self.register_buffer("quantiles", torch.tensor([low, high]))
        self.register_buffer("ema", torch.zeros(2))

    @torch.no_grad()
    def forward(self, returns: torch.Tensor) -> torch.Tensor:
        """`returns`: the returns to describe, any shape (the caller passes the live ones only)."""
        flat, _ = torch.sort(returns.detach().float().flatten())      # linear interpolation, as torch.quantile;
        position = self.quantiles.to(flat.device) * (flat.shape[0] - 1)  # sorted by hand because MPS lacks quantile
        lo = position.floor().long().clamp(0, flat.shape[0] - 1)
        hi = position.ceil().long().clamp(0, flat.shape[0] - 1)
        q = flat[lo] + (flat[hi] - flat[lo]) * (position - position.floor())
        self.ema.copy_(self.alpha * q + (1 - self.alpha) * self.ema)
        return torch.clamp(self.ema[1] - self.ema[0], min=1.0)


# ---- categoricals ---------------------------------------------------------------------------------------------------- #
def unimix_log_probs(logits: torch.Tensor, mix: float = 0.01) -> torch.Tensor:
    """log of (1 - mix) * softmax(logits) + mix / K."""
    probs = logits.float().softmax(-1)
    return torch.log((1 - mix) * probs + mix / logits.shape[-1])


def entropy(log_probs: torch.Tensor) -> torch.Tensor:
    return -(log_probs.exp() * log_probs).sum(-1)


def sample(log_probs: torch.Tensor, generator=None) -> torch.Tensor:
    return torch.multinomial(log_probs.exp(), 1, generator=generator).squeeze(-1)


@torch.no_grad()
def ema_update(slow: nn.Module, fast: nn.Module, mix: float = 0.02):
    for s, f in zip(slow.parameters(), fast.parameters()):
        s.mul_(1 - mix).add_(f, alpha=mix)
