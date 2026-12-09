"""D3 plumbing (docs/project/plan.md, section 3.3): the dream audit, the holdout table, and a run that dreams in the
model with the two added measurements, which must leave the training unchanged."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from helpers import RUN, DATA, data
from arc3_dreamer.audit import audit, holdout_table, triple_ids
from arc3_dreamer.world import InterpreterWorld


def _pairs(seed):
    d = data()
    gen = np.random.default_rng(seed)
    first = ((d["kind"] == 0) & (d["step_index"] == 0)).nonzero().flatten().numpy()
    pick = torch.as_tensor(gen.choice(first, 12))
    return d["state"][pick].long(), d["target_state"][pick].long()


def _agent(horizon=5):
    from arc3_dreamer.train import DEFAULTS, Agent
    cfg = dict(DEFAULTS, model_run=str(RUN), time_aware=True, horizon=horizon, actor_dim=32, actor_depth=1,
               critic_dim=32, critic_depth=1, heads=4, mlp_dim=64, embed=8)
    return Agent(cfg, torch.device("cpu"))


def _interpreter_dreams(seed=0):
    torch.manual_seed(seed)
    agent = _agent()
    world = InterpreterWorld(agent.encoder, workers=0)
    starts, targets = _pairs(seed)
    left = torch.tensor([16] * 9 + [2, 3, 1])
    return agent, agent.dream(world, starts, targets, left)


def test_audit_of_interpreter_dreams_is_exact():
    agent, d = _interpreter_dreams()
    a = audit(d, InterpreterWorld(agent.encoder, workers=0), holdout_table(RUN))
    assert a["steps_live"] > 0
    assert all(x in (None, 1.0) for x in a["exact"] + a["exact_so_far"])
    assert all(x in (None, 1.0) for x in a["exact_given_before_seen"] + a["exact_given_before_heldout"])
    assert a["dream_success_real"] in (None, 1.0) and a["real_success_missed"] in (None, 0.0)
    assert a["dream_one_colour_real"] in (None, 1.0)
    assert a["return_difference"] == 0 and a["return_difference_abs"] == 0
    # the step limit ends both: a pair with 1 step left has one live step in the dream and in the interpreter
    assert a["live"][0] == 12 and a["live"][1] <= 11


def test_audit_sees_a_wrong_grid():
    agent, d = _interpreter_dreams(1)
    alive = (d["cont"][:, :2] == 1).all(1).nonzero().flatten()
    assert len(alive) > 0
    r = int(alive[0])
    grid = d["grids"][r, 2]
    cell = (grid >= 0).nonzero()[0]
    grid[cell[0], cell[1]] = (grid[cell[0], cell[1]] + 1) % 10          # the dream is wrong after its second step
    a = audit(d, InterpreterWorld(agent.encoder, workers=0), holdout_table(RUN), rows=True)
    exact = a["_rows"]["exact"][r]
    assert bool(exact[0]) and not bool(exact[1])
    assert a["exact"][1] < 1.0 and a["exact_so_far"][1] < 1.0
    if d["cont"][r, 2] == 1:                                             # the dream's next grid came from the true one
        assert bool(exact[2]) and a["exact_so_far"][2] < 1.0


def test_holdout_table_matches_the_model_run():
    from src.dreamer.data.holdout import triple_ids as dreamer_triple_ids
    table = holdout_table(RUN)
    assert table.shape == (2070,) and int(table.sum()) == 207
    g = torch.Generator().manual_seed(0)
    triples = torch.stack([torch.randint(n, (50,), generator=g) for n in (23, 5, 18)], 1)
    theirs = dreamer_triple_ids({"action_colour": triples[:, 0], "action_selection": triples[:, 1],
                                 "action_transform": triples[:, 2]}, 5, 18)
    assert torch.equal(triple_ids(triples), theirs)


def test_a_model_run_with_the_audits_trains_as_one_without():
    from arc3_dreamer.data import make_eval_set
    from arc3_dreamer.train import main
    tmp = Path(tempfile.mkdtemp())
    eval_set, _ = make_eval_set([DATA], per_cell=2, quick_per_cell=1)
    torch.save(eval_set, tmp / "eval.pt")
    config = tmp / "tiny.yaml"
    config.write_text(json.dumps({
        "model_run": str(RUN), "data": str(DATA), "eval_set": str(tmp / "eval.pt"), "device": "cpu",
        "world": "model", "actor": "chained", "supervised_start": True, "time_aware": True,
        "workers": 0, "act_workers": 0, "batch": 8, "act_envs": 8, "loss_chunk": 4, "updates": 2, "evaluations": 1,
        "warmup": 2, "supervised_updates": 2, "supervised_batch": 8, "actor_dim": 32, "actor_depth": 1,
        "critic_dim": 32, "critic_depth": 1, "heads": 4, "mlp_dim": 64, "embed": 8, "repval_episodes": 2,
        "eval_batch": 16, "eval_chunk": 4, "log_every": 1, "horizon": 4}))
    logs = {}
    for name, extra in (("with", ["eval_start=true", "audit_every=1", "audit_eval=true"]), ("without", [])):
        out = tmp / name
        main(["--config", str(config), "--set", f"out={out}", *extra])
        logs[name] = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    rl = {k: [r for r in v if r.get("phase") == "rl"] for k, v in logs.items()}
    for a, b in zip(rl["with"], rl["without"]):
        for key in ("actor_loss", "value_loss", "dream_return", "grad_actor"):
            assert a[key] == b[key], (key, a[key], b[key])
    audits = [r for r in logs["with"] if r.get("phase") == "audit"]
    assert [(r["source"], r["update"]) for r in audits] == [("validation", 0), ("train", 1), ("train", 2),
                                                            ("validation", 2)]
    for r in audits:
        assert all(x is None or 0.0 <= x <= 1.0 for x in r["exact"] + r["exact_so_far"])
    assert any(r.get("phase") == "eval_start" for r in logs["with"])
    start = json.loads((tmp / "with" / "start_eval.json").read_text())
    assert len(start["pairs"]["solved"]) == len(eval_set["quick"])
    assert not (tmp / "without" / "start_eval.json").exists()
