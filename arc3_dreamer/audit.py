"""The dream audit (docs/project/plan.md, sections 2.7 and 3.3): run each dream's triples again from its real start in
the interpreter and compare.

A dream step counts while the dream has not ended before it. Per step 1 to H the audit reports the share of live dreams
whose grid is exact, the share whose grids have been exact at every step so far (consideration 3's gate), and the share
exact given exact at the step before, split by whether the step's triple is one the model never trained on. Over the
whole batch it reports the share of dreamed successes (and one-colour endings) that are real, the share of real
successes the dream missed, and the dreamed minus the real return, each undiscounted over its own live steps.

The interpreter world must not be the real environment's (`act_world`): `reset` replaces its pool's grids.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import yaml

from arc3_dreamer import paths
from arc3_dreamer.reward import batched_step_outcome
from arc3_dreamer.world import SIZES

NUM_TRIPLES = SIZES[0] * SIZES[1] * SIZES[2]


def triple_ids(actions: torch.Tensor) -> torch.Tensor:
    """(..., 3) triples -> one integer each, numbered as I-have-a-dreamer's `triple_ids`."""
    return (actions[..., 0].long() * SIZES[1] + actions[..., 1].long()) * SIZES[2] + actions[..., 2].long()


def holdout_table(model_run, dreamer_root: Optional[Path] = None) -> torch.Tensor:
    """(2070,) bool: the triples the model run held out of training, read from the file its config names."""
    root = Path(dreamer_root or paths.DREAMER_ROOT)
    config = yaml.safe_load((Path(model_run) / "config.yaml").read_text())
    spec = config["holdout"]
    name = f"{Path(config['buffer_path']).stem}_holdout{spec['fraction']}_seed{spec['seed']}.json"
    record = json.loads((root / config["split_dir"] / name).read_text())
    table = torch.zeros(NUM_TRIPLES, dtype=torch.bool)
    table[torch.as_tensor(record["heldout_triples"], dtype=torch.long)] = True
    return table


def _alive(ended: torch.Tensor) -> torch.Tensor:
    """(B, H) bool `ended` at each step -> (B, H) bool: no end before the step."""
    before = torch.cumsum(ended.long(), 1) - ended.long()
    return before == 0


def _share(num, den):
    den = float(den)
    return None if den == 0 else round(float(num) / den, 4)


@torch.no_grad()
def audit(d: Dict[str, torch.Tensor], world, heldout: torch.Tensor, groups: Optional[np.ndarray] = None,
          group_names: Optional[Dict[int, str]] = None, rows: bool = False) -> Dict[str, object]:
    """Audit the dreams `d` (as returned by `Agent.dream`) in the interpreter world `world`."""
    grids, actions, targets = d["grids"], d["actions"], d["targets"]
    device = grids.device
    B, H = actions.shape[:2]
    left = d["left"][:, :H]

    # the dream's own outcomes, recomputed from its grids with the same reward function
    dream_reward, dream_solved, dream_oc = [], [], []
    for t in range(H):
        r, s, oc = batched_step_outcome(grids[:, t], grids[:, t + 1], targets)
        dream_reward.append(r); dream_solved.append(s); dream_oc.append(oc)
    dream_reward, dream_solved, dream_oc = (torch.stack(x, 1) for x in (dream_reward, dream_solved, dream_oc))
    alive_d = _alive(d["cont"] == 0)

    # the same triples from the same real start, in the interpreter
    world.reset(grids[:, 0], encode=False)
    real, real_reward, real_solved, real_oc = [grids[:, 0]], [], [], []
    for t in range(H):
        nxt = world.apply(actions[:, t]).to(device).long()
        r, s, oc = batched_step_outcome(real[-1], nxt, targets)
        real.append(nxt); real_reward.append(r); real_solved.append(s); real_oc.append(oc)
    real = torch.stack(real, 1)
    real_reward, real_solved, real_oc = (torch.stack(x, 1) for x in (real_reward, real_solved, real_oc))
    alive_r = _alive(real_solved | real_oc) & (left > 0)

    exact = (grids[:, 1:] == real[:, 1:]).flatten(2).all(-1)                       # (B, H): grid after step t
    so_far = torch.cumprod(exact.long(), 1).bool()
    before = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=device), exact[:, :-1]], 1)
    held = heldout.to(device)[triple_ids(actions)]

    live_n = alive_d.sum(0)
    out = {
        "dreams": B,
        "live": live_n.tolist(),
        "exact": [_share(n, m) for n, m in zip((exact & alive_d).sum(0).tolist(), live_n.tolist())],
        "exact_so_far": [_share(n, m) for n, m in zip((so_far & alive_d).sum(0).tolist(), live_n.tolist())],
    }
    for name, cls in (("seen", ~held), ("heldout", held)):
        base = alive_d & before & cls
        out[f"exact_given_before_{name}"] = [_share(n, m) for n, m in zip((exact & base).sum(0).tolist(),
                                                                           base.sum(0).tolist())]
        out[f"n_given_before_{name}"] = base.sum(0).tolist()
    dream_success = dream_solved & alive_d
    real_success = real_solved & alive_r
    dream_end_oc = dream_oc & ~dream_solved & alive_d
    out.update({
        "steps_live": int(alive_d.sum()),
        "exact_all_steps": _share((exact & alive_d).sum(), alive_d.sum()),
        "dream_successes": int(dream_success.sum()),
        "dream_success_real": _share((dream_success & real_success).sum(), dream_success.sum()),
        "real_successes_in_dream": int((real_success & alive_d).sum()),
        "real_success_missed": _share((real_success & alive_d & ~dream_solved).sum(), (real_success & alive_d).sum()),
        "dream_one_colour": int(dream_end_oc.sum()),
        "dream_one_colour_real": _share((dream_end_oc & real_oc & alive_r).sum(), dream_end_oc.sum()),
    })
    dream_return = (dream_reward * alive_d).sum(1)
    real_return = (real_reward * alive_r).sum(1)
    out["return_dream"] = round(float(dream_return.mean()), 3)
    out["return_real"] = round(float(real_return.mean()), 3)
    out["return_difference"] = round(float((dream_return - real_return).mean()), 3)
    out["return_difference_abs"] = round(float((dream_return - real_return).abs().mean()), 3)
    if groups is not None:
        groups_t = torch.as_tensor(groups, device=device)
        for g in sorted(set(groups.tolist())):
            sel = (groups_t == g)[:, None] & alive_d
            name = (group_names or {}).get(g, str(g))
            out[f"exact_so_far/{name}"] = [_share(n, m) for n, m in zip((so_far & sel).sum(0).tolist(),
                                                                        sel.sum(0).tolist())]
            out[f"live/{name}"] = sel.sum(0).tolist()
    if rows:
        out["_rows"] = {"exact": exact, "alive_dream": alive_d, "alive_real": alive_r, "real": real,
                        "real_reward": real_reward, "dream_reward": dream_reward}
    return out
