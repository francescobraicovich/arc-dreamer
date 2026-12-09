"""D1 (docs/project/plan.md, section 3): the core against r2dreamer's own functions, and the chained actor's
distribution over all 2,070 actions."""
from __future__ import annotations

import math

import torch

import helpers  # noqa: F401  (paths)
import reference_r2dreamer as ref
from arc3_dreamer.core import (ReturnNorm, dream_weights, entropy, episode_returns, lambda_return, twohot_bins, twohot_loss,
                               twohot_mean, twohot_target, unimix_log_probs)
from arc3_dreamer.actor import (NUM_ACTIONS, SIZES, ChainedActor, FlatActor, Obs, decode_index, encode_triples)
from arc3_dreamer.critic import Critic


# ---- lambda-return --------------------------------------------------------------------------------------------------- #
def _reference_return(reward, cont, value, gamma, lam):
    """Ours in r2dreamer's indexing: its reward[:, t + 1] and term[:, t + 1] are our r_t and 1 - cont_t."""
    rows, horizon = reward.shape
    pad = torch.randn(rows, 1) * 100                            # index 0 must be ignored: fill it with noise
    r = torch.cat([pad, reward], 1)
    term = torch.cat([(torch.rand(rows, 1) < 0.5).float(), 1 - cont], 1)
    last = torch.zeros(rows, horizon + 1)
    return ref._lambda_return(last, term, r, value, value, gamma, lam)


def _naive_return(reward, cont, value, gamma, lam):
    rows, horizon = reward.shape
    out = torch.zeros(rows, horizon)
    for b in range(rows):
        following = value[b, horizon].item()
        for t in reversed(range(horizon)):
            following = (reward[b, t] + gamma * cont[b, t] * ((1 - lam) * value[b, t + 1] + lam * following)).item()
            out[b, t] = following
    return out


def test_lambda_return_matches_r2dreamer_and_the_equation():
    g = torch.Generator().manual_seed(0)
    for horizon in (1, 2, 15):
        reward = torch.randn(9, horizon, generator=g) * 30
        cont = (torch.rand(9, horizon, generator=g) > 0.2).float()
        value = torch.randn(9, horizon + 1, generator=g) * 50
        for gamma, lam in ((0.997, 0.95), (1.0, 1.0), (0.9, 0.0)):
            mine = lambda_return(reward, cont, value, gamma, lam)
            assert torch.allclose(mine, _reference_return(reward, cont, value, gamma, lam), atol=1e-4)
            assert torch.allclose(mine, _naive_return(reward, cont, value, gamma, lam), atol=1e-3)


def test_lambda_return_pairs_each_reward_with_the_step_it_scores():
    reward = torch.tensor([[3.0]])
    value = torch.tensor([[7.0, 11.0]])
    assert lambda_return(reward, torch.tensor([[1.0]]), value, 0.5, 0.95).item() == 3.0 + 0.5 * 11.0
    assert lambda_return(reward, torch.tensor([[0.0]]), value, 0.5, 0.95).item() == 3.0      # terminal: no value after


def test_padded_episode_returns_equal_the_unpadded_ones():
    g = torch.Generator().manual_seed(10)
    lengths = [3, 16, 1, 7]
    reward = torch.zeros(4, 16); cont = torch.zeros(4, 16); value = torch.zeros(4, 17)
    expected = []
    for i, T in enumerate(lengths):
        r = torch.randn(1, T, generator=g) * 20
        c = torch.ones(1, T); c[0, -1] = float(i % 2)             # terminal or cut at the end
        v = torch.randn(1, T + 1, generator=g) * 30
        reward[i, :T], cont[i, :T], value[i, :T + 1] = r, c, v
        value[i, T + 1:] = torch.randn(16 - T, generator=g) * 1e3   # padding must not leak
        expected.append(lambda_return(r, c, v, 0.997, 0.95)[0])
    out = episode_returns(reward, cont, value, torch.tensor(lengths), 0.997, 0.95)
    for i, T in enumerate(lengths):
        assert torch.allclose(out[i, :T], expected[i], atol=1e-3)


def test_weights_stop_after_a_terminal_step():
    cont = torch.tensor([[1.0, 0.0, 1.0]])
    w = dream_weights(cont, 0.5)
    assert torch.allclose(w, torch.tensor([[1.0, 0.5, 0.0, 0.0]]))


# ---- two-hot ------------------------------------------------------------------------------------------------------- #
def test_bins_match_r2dreamer():
    bins = twohot_bins(255)
    assert torch.equal(bins, ref.symexp_twohot(torch.zeros(1, 255), 255).bins)
    assert bins[127] == 0 and torch.equal(bins, -bins.flip(0))


def test_twohot_matches_r2dreamer_on_random_inputs():
    g = torch.Generator().manual_seed(1)
    bins = twohot_bins(255)
    logits = torch.randn(64, 255, generator=g) * 3
    values = torch.cat([torch.randn(40, generator=g) * 50, torch.tensor([0.0, 125.0, -205.0, 1e9, -1e9]),
                        bins[[0, 3, 127, 200, 254]], torch.randn(14, generator=g) * 1e4])
    dist = ref.symexp_twohot(logits, 255)
    assert torch.allclose(twohot_mean(logits, bins), dist.mode().squeeze(-1), rtol=1e-5, atol=1e-3)
    assert torch.allclose(twohot_loss(logits, values, bins), -dist.log_prob(values.unsqueeze(-1)), atol=1e-4)


def test_twohot_target_is_a_two_point_interpolation():
    bins = twohot_bins(255)
    values = torch.tensor([0.0, 0.3, -7.5, 125.0, 3e3])
    target = twohot_target(values, bins)
    assert torch.allclose(target.sum(-1), torch.ones(5))
    assert ((target > 0).sum(-1) <= 2).all()
    assert torch.allclose((target * bins).sum(-1), values, rtol=1e-5)


def test_zero_logits_give_exactly_zero_value():
    bins = twohot_bins(255)
    assert twohot_mean(torch.zeros(3, 255), bins).abs().max().item() == 0.0


# ---- return normalisation ------------------------------------------------------------------------------------------- #
def test_return_norm_matches_r2dreamer_over_many_updates():
    g = torch.Generator().manual_seed(2)
    mine, theirs = ReturnNorm(), ref.ReturnEMA(torch.device("cpu"))
    for step in range(30):
        returns = torch.randn(16, 15, generator=g) * (10 + step) + step
        _, scale = theirs(returns)
        assert torch.allclose(mine(returns), scale, atol=1e-5)
    assert torch.allclose(mine.ema, theirs.ema_vals, atol=1e-5)


# ---- the actors --------------------------------------------------------------------------------------------------- #
class TableWorld:
    """A world whose colours and masks are fixed random tables: what the chain sees, without a model."""

    def __init__(self, colours, masks):
        self.colours, self.masks = colours, masks
        self.rows = torch.arange(colours.shape[0])

    def colour(self, c):
        self.c = c
        return self.colours[self.rows, c]

    def mask(self, s):
        return self.masks[self.rows, self.c, s]

    def next(self, t):
        return None


def _random_case(rows=3, enc_dim=24, prefix=1, seed=3):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randn(rows, prefix + 100, enc_dim, generator=g)
    targets = torch.randn(rows, prefix + 100, enc_dim, generator=g)
    grids = torch.randint(0, 10, (rows, 10, 10), generator=g)
    grids[:, 6:, :] = -1
    pad = torch.cat([torch.zeros(rows, prefix, dtype=torch.bool), (grids == -1).reshape(rows, -1)], 1)
    target_grids = torch.where(grids == -1, grids, torch.randint(0, 10, (rows, 10, 10), generator=g))
    obs = Obs(tokens, targets, pad, grids, target_grids)
    colours = torch.randint(0, 11, (rows, 23), generator=g)
    masks = (torch.rand(rows, 23, 5, 10, 10, generator=g) < 0.3) & (grids != -1)[:, None, None]
    return obs, colours, masks


def _peaked(actor, scale=8.0):
    """Sharpen the output layers so the distribution depends strongly on the prefix (else the test is trivial)."""
    with torch.no_grad():
        for name, p in actor.named_parameters():
            if name.endswith("_out.weight") or name == "out.weight":
                p.mul_(scale)
    return actor


def test_chained_probabilities_over_all_2070_actions_sum_to_one():
    torch.manual_seed(4)
    obs, colours, masks = _random_case()
    actor = _peaked(ChainedActor(24, 1, dim=32, depth=1, heads=4, mlp_dim=64, embed=8, outscale=1.0)).eval()
    with torch.no_grad():
        joint = actor.joint_log_probs(obs, colours, masks)
    assert joint.shape == (3, NUM_ACTIONS)
    assert torch.allclose(joint.exp().sum(1), torch.ones(3), atol=1e-5)
    assert joint.exp().max() > 0.05                      # really peaked


def test_chained_joint_equals_the_staged_log_prob_of_sampled_triples():
    torch.manual_seed(5)
    obs, colours, masks = _random_case()
    actor = _peaked(ChainedActor(24, 1, dim=32, depth=1, heads=4, mlp_dim=64, embed=8, outscale=1.0)).eval()
    with torch.no_grad():
        joint = actor.joint_log_probs(obs, colours, masks)
        for _ in range(20):
            step = actor.act(obs, TableWorld(colours, masks))
            logp, _ = actor.log_prob_entropy(obs, step)
            assert torch.allclose(logp, joint.gather(1, encode_triples(step.actions)[:, None]).squeeze(1), atol=1e-4)


def test_chained_entropy_estimate_is_unbiased():
    torch.manual_seed(6)
    obs, colours, masks = _random_case(rows=2)
    actor = _peaked(ChainedActor(24, 1, dim=32, depth=1, heads=4, mlp_dim=64, embed=8, outscale=1.0), scale=6.0).eval()
    with torch.no_grad():
        joint = actor.joint_log_probs(obs, colours, masks)
        exact = entropy(joint)
        draws = 3000
        big = obs.repeat(draws)
        world = TableWorld(colours.repeat_interleave(draws, 0), masks.repeat_interleave(draws, 0))
        step = actor.act(big, world)
        _, estimate = actor.log_prob_entropy(big, step)
        estimate = estimate.view(2, draws)
    mean, sem = estimate.mean(1), estimate.std(1) / math.sqrt(draws)
    assert exact.max() < math.log(NUM_ACTIONS) - 1.0            # far from uniform, so the test means something
    assert ((mean - exact).abs() < 4 * sem + 1e-3).all(), (mean, exact, sem)


def test_flat_actor_is_a_distribution_over_the_same_numbering():
    torch.manual_seed(7)
    obs, colours, masks = _random_case()
    actor = _peaked(FlatActor(24, 1, dim=32, depth=1, heads=4, mlp_dim=64, outscale=1.0)).eval()
    with torch.no_grad():
        joint = actor.joint_log_probs(obs)
        assert torch.allclose(joint.exp().sum(1), torch.ones(3), atol=1e-5)
        step = actor.act(obs, TableWorld(colours, masks))
        logp, _ = actor.log_prob_entropy(obs, step)
    assert torch.allclose(logp, joint.gather(1, encode_triples(step.actions)[:, None]).squeeze(1), atol=1e-5)
    index = torch.arange(NUM_ACTIONS)
    assert torch.equal(encode_triples(decode_index(index)), index)
    assert decode_index(torch.tensor([NUM_ACTIONS - 1])).tolist() == [[s - 1 for s in SIZES]]


def test_unimix_floor():
    logp = unimix_log_probs(torch.tensor([[50.0, -50.0, -50.0, -50.0]]))
    assert torch.allclose(logp.exp().sum(), torch.tensor(1.0))
    assert logp.exp().min() >= 0.01 / 4 - 1e-7


def test_critic_starts_at_zero_and_supervised_loss_skips_colour_free_selections():
    obs, colours, masks = _random_case()
    critic = Critic(24, 1, dim=32, depth=1, heads=4, mlp_dim=64)
    assert twohot_mean(critic(obs), twohot_bins(255)).abs().max().item() == 0.0
    actor = ChainedActor(24, 1, dim=32, depth=1, heads=4, mlp_dim=64, embed=8)
    from arc3_dreamer.actor import Step
    step = Step(torch.tensor([[3, 0, 2], [3, 4, 2], [3, 0, 2]]), colours[:, 3], masks[:, 3, 0])
    loss = actor.supervised_loss(obs, step)
    loss.backward()
    assert actor.colour_out.weight.grad.abs().max().item() == 0.0     # selections 0 and 4 ignore the colour rule
    assert actor.select_out.weight.grad.abs().max().item() > 0.0
