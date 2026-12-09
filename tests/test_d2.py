"""D2 plumbing: the real environment's bookkeeping, one full update of the agent, and the evaluation loop."""
from __future__ import annotations

import json

import numpy as np
import torch

from helpers import RUN, DATA, data, rows, stage
from arc3_dreamer.env import RealEnv
from arc3_dreamer.interp_pool import unpad
from arc3_dreamer.world import Encoder, InterpreterWorld


def _pairs(seed):
    d = data()
    gen = np.random.default_rng(seed)
    first = ((d["kind"] == 0) & (d["step_index"] == 0)).nonzero().flatten().numpy()

    def sample(n):
        pick = torch.as_tensor(gen.choice(first, n))
        return d["state"][pick].long(), d["target_state"][pick].long()
    return sample


def test_real_env_cuts_at_the_limit_and_restarts():
    from reward import step_outcome
    world = InterpreterWorld(Encoder(stage("cpu")), workers=0)
    env = RealEnv(world, 6, _pairs(0), limit=3)
    g = torch.Generator().manual_seed(0)
    for _ in range(7):
        prev, targets = world.grids.clone(), env.targets.clone()
        actions = torch.stack([torch.randint(s, (6,), generator=g) for s in (23, 5, 18)], 1)
        world.apply(actions)
        nxt = world.grids.clone()
        reward, terminal, cut = env.record(prev, actions)
        for i in range(6):
            r, t, tr = step_outcome(unpad(prev[i].numpy().astype(np.int8)), unpad(nxt[i].numpy().astype(np.int8)),
                                    unpad(targets[i].numpy().astype(np.int8)))
            assert abs(reward[i].item() - r) < 1e-4 and bool(terminal[i]) == (t or tr)
    episodes = env.take_finished()
    assert episodes and all(len(e.actions) <= 3 and len(e.grids) == len(e.actions) + 1 for e in episodes)
    assert all(e.terminal or len(e.actions) == 3 for e in episodes)
    assert (env.steps < 3).all()


def test_one_update_of_each_actor_runs_and_is_finite(tmp_path=None):
    import tempfile
    from pathlib import Path
    from arc3_dreamer.data import make_eval_set
    from arc3_dreamer.train import main
    tmp = Path(tmp_path or tempfile.mkdtemp())
    eval_set, _ = make_eval_set([DATA], per_cell=2, quick_per_cell=1)
    torch.save(eval_set, tmp / "eval.pt")
    config = tmp / "tiny.yaml"
    config.write_text(json.dumps({
        "model_run": str(RUN), "data": str(DATA), "eval_set": str(tmp / "eval.pt"), "device": "cpu",
        "workers": 0, "act_workers": 0, "batch": 8, "act_envs": 8, "loss_chunk": 4, "updates": 2, "evaluations": 1,
        "warmup": 2, "supervised_updates": 2, "supervised_batch": 8, "actor_dim": 32, "actor_depth": 1,
        "critic_dim": 32, "critic_depth": 1, "heads": 4, "mlp_dim": 64, "embed": 8, "repval_episodes": 2,
        "eval_batch": 16, "eval_chunk": 4, "log_every": 1, "horizon": 4}))
    for actor, supervised, time_aware in (("chained", True, False), ("flat", False, False), ("chained", True, True)):
        out = tmp / f"{actor}_{time_aware}"
        main(["--config", str(config), "--set", f"actor={actor}", f"supervised_start={str(supervised).lower()}",
              f"time_aware={str(time_aware).lower()}", f"out={out}"])
        log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
        rl = [r for r in log if r.get("phase") == "rl"]
        assert len(rl) == 2
        for r in rl:
            for key in ("actor_loss", "value_loss", "grad_actor", "grad_critic", "entropy"):
                assert np.isfinite(r[key]), (actor, key, r[key])
        final = json.loads((out / "final_eval.json").read_text())
        assert len(final["pairs"]["solved"]) == len(eval_set["quick"])
        assert all(0 <= k <= n for k, n in zip(final["pairs"]["noop_steps"], final["pairs"]["steps"]))
        # resume: a second call with more updates continues from the checkpoint
        main(["--config", str(config), "--set", f"actor={actor}", f"time_aware={str(time_aware).lower()}", "updates=3",
              f"out={out}"])
        log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
        assert any(r.get("phase") == "resume" and r["update"] == 2 for r in log)
        assert [r for r in log if r.get("phase") == "rl"][-1]["update"] == 3


def _agent(time_aware, horizon=4):
    from arc3_dreamer.train import DEFAULTS, Agent
    cfg = dict(DEFAULTS, model_run=str(RUN), time_aware=time_aware, horizon=horizon, actor_dim=32, actor_depth=1,
               critic_dim=32, critic_depth=1, heads=4, mlp_dim=64, embed=8)
    return Agent(cfg, torch.device("cpu"))


def test_time_aware_dream_ends_at_the_step_limit():
    torch.manual_seed(0)
    agent = _agent(True)
    world = InterpreterWorld(agent.encoder, workers=0)
    starts, targets = _pairs(1)(6)
    left = torch.tensor([1, 2, 3, 16, 16, 2])
    d = agent.dream(world, starts, targets, left)
    H = d["reward"].shape[1]
    for i, l in enumerate(left.tolist()):
        assert d["left"][i].tolist() == [max(0, l - k) for k in range(H + 1)]
        if l <= H:
            assert d["cont"][i, l - 1] == 0                      # the step that uses the last step ends the dream


def test_time_aware_makes_a_cut_episode_terminal_in_replay():
    from arc3_dreamer.env import Episode
    from arc3_dreamer.train import episode_continues
    cut = Episode(actions=[torch.zeros(3)] * 3, terminal=False)
    ended = Episode(actions=[torch.zeros(3)] * 2, terminal=True)
    assert episode_continues([cut, ended], 3, False).tolist() == [[1, 1, 1], [1, 0, 0]]
    assert episode_continues([cut, ended], 3, True).tolist() == [[1, 1, 0], [1, 0, 0]]


def test_steps_left_embedding_starts_neutral():
    from arc3_dreamer.actor import Obs
    torch.manual_seed(0)
    agent = _agent(True)
    grids, targets = _pairs(2)(4)
    tokens, pad = agent.encoder(grids)
    target_tokens, _ = agent.encoder(targets)
    early = Obs(tokens, target_tokens, pad, grids, targets, torch.full((4,), 16))
    late = Obs(tokens, target_tokens, pad, grids, targets, torch.full((4,), 1))
    for net in (agent.actor.trunk, agent.critic.trunk):
        assert torch.equal(net(early), net(late))                # zero at the start
        with torch.no_grad():
            net.time.weight.normal_()
        assert not torch.allclose(net(early), net(late))         # and read once it is learned
