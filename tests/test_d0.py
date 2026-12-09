"""D0 (docs/project/plan.md, section 3): the three-call chain, the interpreter world, the batched reward."""
from __future__ import annotations

import json

import numpy as np
import torch

from helpers import rows, data, stage
from arc3_dreamer.paths import ARC3_ROOT
from arc3_dreamer.reward import batched_step_outcome
from arc3_dreamer.interp_pool import InterpreterPool, unpad, pad
from arc3_dreamer.world import ModelWorld, InterpreterWorld, Encoder


def _batch(index):
    from src.dreamer.inference import batch_from_buffer_rows
    return batch_from_buffer_rows(data(), index)


def _triples(batch):
    return torch.stack([batch["action_colour"], batch["action_selection"], batch["action_transform"]], 1).long()


# ---- the three-call chain ------------------------------------------------------------------------------------------ #
def test_three_calls_give_the_logits_of_predict():
    s = stage("cpu")
    batch = _batch(rows(256, seed=1))
    with torch.no_grad():
        reference = s.predict(batch)
    world = ModelWorld(s)
    colour, mask, nxt = world.chain_logits(batch["state"], _triples(batch))
    assert torch.allclose(colour, reference["color_logits"].float(), atol=1e-5)
    assert torch.allclose(mask, reference["mask_logits"].float(), atol=1e-5)
    assert torch.allclose(nxt, reference["next_state_logits"].float(), atol=1e-5)


def test_predicted_grids_keep_their_padding():
    s = stage("cpu")
    batch = _batch(rows(128, seed=2))
    world = ModelWorld(s)
    world.reset(batch["state"])
    out = world.apply(_triples(batch))
    assert torch.equal(out == -1, batch["state"] == -1)


def test_holistic_models_cannot_be_cut_in_three():
    s = stage("cpu")
    s.holistic = True
    try:
        ModelWorld(s)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
    finally:
        s.holistic = False


def test_model_enumeration_matches_the_staged_calls():
    s = stage("cpu")
    batch = _batch(rows(6, seed=3))
    world = ModelWorld(s)
    world.reset(batch["state"])
    colours, masks = world.enumerate(chunk=4)
    for c in range(23):
        for sel in (0, 2, 4):
            world.reset(batch["state"])
            got_c = world.colour(torch.full((6,), c))
            got_m = world.mask(torch.full((6,), sel))
            assert torch.equal(got_c, colours[:, c])
            assert torch.equal(got_m, masks[:, c, sel])


# ---- the interpreter world ----------------------------------------------------------------------------------------- #
def _env_apply(space, grid, triple):
    """What ARCEnv.step computes for the colour, the mask and the next grid (env.py: apply_action), or None if it raises."""
    from env import ARCEnv
    fns = space.decode({"colour": int(triple[0]), "selection": int(triple[1]), "transform": int(triple[2])})
    try:
        colour, mask, nxt = ARCEnv.apply_action(None, *fns, grid.copy())
    except Exception:
        return None
    return int(colour), np.asarray(mask, dtype=bool), np.asarray(nxt).astype(np.int8)


def test_interpreter_world_matches_env_step_on_random_actions():
    from action_space import ARCActionSpace
    space = ARCActionSpace(preset="default", mode="factorized")
    d = data()
    index = rows(400, seed=4)
    grids = d["state"][index]
    rng = np.random.default_rng(0)
    triples = np.stack([rng.integers(23, size=400), rng.integers(5, size=400), rng.integers(18, size=400)], 1)
    for workers in (0, 3):
        pool = InterpreterPool(workers)
        pool.set(grids.numpy())
        colours, failed_c = pool.colour(triples[:, 0])
        masks, failed_m = pool.mask(triples[:, 1])
        nxt, failed_n = pool.next(triples[:, 2])
        failed = failed_c | failed_m | failed_n
        for row in range(400):
            grid = unpad(grids[row].numpy())
            ref = _env_apply(space, grid, triples[row])
            if ref is None:
                assert failed[row]
                assert np.array_equal(nxt[row], grids[row].numpy())       # a failing call leaves the grid
                continue
            assert not failed[row]
            assert colours[row] == ref[0]
            assert np.array_equal(masks[row], pad(ref[1].astype(np.int8), (10, 10)) == 1)
            assert np.array_equal(nxt[row], pad(ref[2], (10, 10)))
        assert np.array_equal(pool.get(), nxt)
        pool.close()


def test_interpreter_world_reproduces_recorded_transitions():
    d = data()
    index = rows(3000, seed=5)
    batch = {k: d[k][index] for k in ("state", "next_state", "selection_mask", "colour", "action_colour",
                                       "action_selection", "action_transform")}
    pool = InterpreterPool(4)
    pool.set(batch["state"].numpy())
    colours, f1 = pool.colour(batch["action_colour"].numpy())
    masks, f2 = pool.mask(batch["action_selection"].numpy())
    nxt, f3 = pool.next(batch["action_transform"].numpy())
    pool.close()
    assert not (f1 | f2 | f3).any()
    assert np.array_equal(colours, batch["colour"].numpy())
    assert np.array_equal(masks, batch["selection_mask"].numpy() == 1)
    assert np.array_equal(nxt, batch["next_state"].numpy())


def test_pool_enumeration_matches_the_staged_calls():
    d = data()
    grids = d["state"][rows(5, seed=6)].numpy()
    pool = InterpreterPool(2)
    pool.set(grids)
    colours, masks = pool.enumerate()
    for c in range(23):
        for sel in range(5):
            pool.set(grids)
            got_c, _ = pool.colour(np.full(5, c))
            got_m, _ = pool.mask(np.full(5, sel))
            assert np.array_equal(got_c, colours[:, c])
            assert np.array_equal(got_m, masks[:, c, sel])
    pool.close()


def test_interpreter_world_replaces_rows_and_tokens():
    s = stage("cpu")
    d = data()
    grids = d["state"][rows(8, seed=7)].long()
    other = d["state"][rows(8, seed=8)].long()
    world = InterpreterWorld(Encoder(s), workers=2)
    world.reset(grids)
    world.replace(torch.tensor([1, 6]), other[[1, 6]])
    expected = grids.clone()
    expected[[1, 6]] = other[[1, 6]]
    assert torch.equal(world.grids, expected)
    assert torch.equal(torch.as_tensor(world.pool.get()).long(), expected)
    tokens, _ = Encoder(s)(expected)
    assert torch.allclose(world.tokens, tokens, atol=1e-5)
    world.close()


# ---- the batched reward -------------------------------------------------------------------------------------------- #
def _check_reward(prev, nxt, target):
    from reward import step_outcome
    canvas = max(max(g.shape[0] for g in prev), max(g.shape[1] for g in prev))
    padded = [torch.as_tensor(np.stack([pad(g.astype(np.int8), (canvas, canvas)) for g in grids])) for grids in (prev, nxt, target)]
    reward, solved, one_colour = batched_step_outcome(*padded)
    for i in range(len(prev)):
        r, terminated, truncated = step_outcome(prev[i], nxt[i], target[i])
        assert abs(reward[i].item() - r) < 1e-4, (i, reward[i].item(), r)
        assert bool(solved[i]) == terminated
        assert bool(one_colour[i]) == truncated


def test_reward_equals_step_outcome_on_the_recorded_golden_transitions():
    records = json.loads((ARC3_ROOT / "tests/fixtures/reward_v1_golden.json").read_text())
    same = [r for r in records if np.array(r["prev"]).shape == np.array(r["target"]).shape == np.array(r["next"]).shape]
    assert len(same) >= 600
    grids = [[np.array(r[k], dtype=np.int8) for r in same] for k in ("prev", "next", "target")]
    _check_reward(*grids)
    from reward import step_outcome                           # and the fixture's own values
    for r in same:
        out = step_outcome(*(np.array(r[k], dtype=np.int8) for k in ("prev", "next", "target")))
        assert out == (r["reward"], r["terminated"], r["truncated"])


def test_reward_equals_step_outcome_on_3000_rows_of_data_v2():
    d = data()
    index = rows(3000, seed=9)
    grids = [[unpad(g) for g in d[k][index].numpy()] for k in ("state", "next_state", "target_state")]
    _check_reward(*grids)


def test_reward_hand_built_cases():
    one = np.full((3, 3), 4, dtype=np.int8)
    other = one.copy(); other[0, 0] = 2
    # a no-op on a one-colour grid: -5 and -100, and it ends
    _check_reward([one], [one], [other])
    p = torch.as_tensor(pad(one, (5, 5)))[None]
    t = torch.as_tensor(pad(other, (5, 5)))[None]
    r, solved, one_colour = batched_step_outcome(p, p, t)
    assert r.item() == -105 and one_colour.item() and not solved.item()
    # reaching a target that is itself one colour: +25 and no -100
    r, solved, one_colour = batched_step_outcome(t, p, p)
    assert solved.item() and one_colour.item()
    assert abs(r.item() - (100 / 9 + 25)) < 1e-4
    _check_reward([other], [one], [one])
    # a step that fixes nothing: -1
    a = np.array([[1, 2], [3, 4]], dtype=np.int8)
    b = np.array([[2, 1], [3, 4]], dtype=np.int8)
    c = np.array([[5, 5], [3, 0]], dtype=np.int8)
    _check_reward([a], [b], [c])


def test_reward_rejects_grids_of_different_shapes():
    a = torch.full((1, 4, 4), -1); a[0, :2, :2] = 1
    b = torch.full((1, 4, 4), -1); b[0, :3, :2] = 1
    try:
        batched_step_outcome(a, a, b)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
