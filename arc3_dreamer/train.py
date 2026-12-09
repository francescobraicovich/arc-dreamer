"""One run of the agent (docs/project/plan.md, sections 2.6, 2.7 and 3.1).

    python -m arc3_dreamer.train --config configs/d2_cluster.yaml --set actor=chained supervised_start=true out=...

The loop is the same for the control arm and for dreaming; the only switch is the world the dreams run in
(`world: interpreter` or `world: model`). Episodes ("act") always run in the interpreter.

Each update:
  act      every real environment takes `act_steps` steps with the sampling actor; finished episodes are kept for the
           replay value loss, and every non-terminal pair reached goes to the online part of the start pairs
  dream    `batch` start pairs, H steps in the world, rewards and continues computed by arc3's reward
  learn    lambda-returns, the actor's REINFORCE loss, the critic's two-hot loss (to the returns and to the slow copy),
           the critic's auxiliary outputs, and the replay value loss on real episodes (weight 0.3)
Gradients are accumulated over chunks of start pairs, so memory does not grow with the batch.

With `time_aware: true` (plan.md, section 2.9) actor and critic read the steps left in the episode; a dream's
continue is 0 when no step is left, an episode cut at the limit is terminal in the replay value loss, and only pairs
with a step left join the online start pairs. Without it the agent is the one of the first D2 runs.

Two measurements for D3 (plan.md, section 3.3), off by default; neither changes the training. `eval_start` evaluates the
full set after the supervised start, before the first update. With `world: model`, `audit_every` audits that update's
dreams in the interpreter every so many updates, and `audit_eval` audits dreams from the quick validation pairs at every
evaluation point, drawing from a forked random generator.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import os
import random
import socket
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from arc3_dreamer import paths
from arc3_dreamer.actor import Obs, Step, build_actor
from arc3_dreamer.audit import audit, holdout_table
from arc3_dreamer.core import (ReturnNorm, dream_weights, ema_update, episode_returns, lambda_return, twohot_bins,
                               twohot_loss, twohot_mean)
from arc3_dreamer.critic import MAX_DISTANCE, Critic
from arc3_dreamer.data import PairSampler, load_train
from arc3_dreamer.env import LIMIT, RealEnv
from arc3_dreamer.evaluate import run_episodes, summarise
from arc3_dreamer.reward import batched_step_outcome
from arc3_dreamer.world import Encoder, InterpreterWorld, ModelWorld, load_stage

DEFAULTS = {
    "model_run": None, "data": None, "eval_set": None, "out": None,
    "world": "interpreter", "actor": "chained", "supervised_start": False,
    "device": "auto", "workers": 8, "act_workers": 2, "seed": 0,
    "batch": 1024, "horizon": 15, "gamma": 0.997, "lam": 0.95, "entropy": 3e-4,
    "lr": 1e-4, "warmup": 200, "clip": 1.0, "updates": 10000, "evaluations": 10,
    "act_envs": 256, "act_steps": 1, "repval_weight": 0.3, "repval_episodes": 64, "episode_buffer": 2000,
    "slow_mix": 0.02, "aux_weight": 1.0, "loss_chunk": 256, "online_capacity": 100000,
    "supervised_updates": 2000, "supervised_batch": 1024, "supervised_lr": 3e-4, "supervised_warmup": 100,
    "actor_dim": 256, "actor_depth": 3, "critic_dim": 256, "critic_depth": 2, "heads": 8, "mlp_dim": 512,
    "embed": 32, "eval_batch": 512, "eval_chunk": 32, "log_every": 10, "max_hours": 23.0, "threads": 0,
    "time_aware": False, "eval_start": False, "audit_every": 0, "audit_eval": False,
}


def parse_config(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], help="key=value overrides (YAML values)")
    args = p.parse_args(argv)
    cfg = dict(DEFAULTS)
    cfg.update(yaml.safe_load(Path(args.config).read_text()) or {})
    for item in args.set:
        key, value = item.split("=", 1)
        if key not in DEFAULTS:
            raise KeyError(f"unknown setting {key}")
        cfg[key] = yaml.safe_load(value)
    for key in ("model_run", "data", "eval_set", "out"):
        if not cfg[key]:
            raise ValueError(f"{key} must be set")
    return cfg


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def episode_continues(episodes, L: int, time_aware: bool) -> torch.Tensor:
    """(N, L) continue flags of real episodes padded to L steps: 1 inside an episode, 0 after its last step if it ended
    at the target or a one-colour grid, and, when time-aware, also if it was cut at the step limit."""
    cont = torch.zeros(len(episodes), L)
    for i, e in enumerate(episodes):
        T = len(e.actions)
        cont[i, :T] = 1.0
        cont[i, T - 1] = 0.0 if e.terminal or time_aware else 1.0
    return cont


def warmup_schedule(optimiser, steps):
    return torch.optim.lr_scheduler.LambdaLR(optimiser, lambda i: min(1.0, (i + 1) / max(1, steps)))


class Agent:
    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, device
        self.stage = load_stage(cfg["model_run"], device)
        self.encoder = Encoder(self.stage)
        probe, _ = self.encoder(torch.full((1, 10, 10), -1, dtype=torch.long).index_fill_(1, torch.tensor([0]), 0))
        enc_dim, prefix = probe.shape[-1], self.encoder.prefix
        dims = {"heads": cfg["heads"], "mlp_dim": cfg["mlp_dim"]}
        self.actor = build_actor(cfg["actor"], enc_dim, prefix, dim=cfg["actor_dim"], depth=cfg["actor_depth"],
                                 embed=cfg["embed"], time_aware=cfg["time_aware"], **dims).to(device)
        self.critic = Critic(enc_dim, prefix, dim=cfg["critic_dim"], depth=cfg["critic_depth"],
                             time_aware=cfg["time_aware"], **dims).to(device)
        self.slow = copy.deepcopy(self.critic).requires_grad_(False)
        self.bins = twohot_bins(255, device)
        self.norm = ReturnNorm().to(device)
        self.opt_actor = torch.optim.AdamW(self.actor.parameters(), lr=cfg["lr"], weight_decay=0.0)
        self.opt_critic = torch.optim.AdamW(self.critic.parameters(), lr=cfg["lr"], weight_decay=0.0)
        self.sched_actor = warmup_schedule(self.opt_actor, cfg["warmup"])
        self.sched_critic = warmup_schedule(self.opt_critic, cfg["warmup"])

    def value(self, net, obs):
        return twohot_mean(net(obs), self.bins)

    # ---- dreams ------------------------------------------------------------------------------------------------- #
    @torch.no_grad()
    def dream(self, world, starts, targets, left=None):
        """`left`: (B,) steps left in each start pair's episode (default: the limit)."""
        H = self.cfg["horizon"]
        world.reset(starts.to(self.device))
        targets = targets.to(self.device).long()
        target_tokens, _ = self.encoder(targets)
        left = torch.full((len(targets),), LIMIT, device=self.device) if left is None else left.to(self.device).long()
        grids, actions, colours, masks, rewards, conts, values, slows, solveds = [world.grids.clone()], [], [], [], [], [], [], [], []
        tokens, pads, lefts = [world.tokens], [world.pad], [left]   # kept for the learning step: no second encoder pass
        for _ in range(H):
            obs = Obs(world.tokens, target_tokens, world.pad, world.grids, targets, left)
            values.append(self.value(self.critic, obs))
            slows.append(self.value(self.slow, obs))
            prev = world.grids.clone()
            step = self.actor.act(obs, world)
            reward, solved, one_colour = batched_step_outcome(prev, world.grids, targets)
            left = (left - 1).clamp(min=0)
            cont = 1.0 - (solved | one_colour).float()
            if self.cfg["time_aware"]:
                cont = cont * (left > 0).float()            # the step limit ends the episode, as in the real one
            actions.append(step.actions); colours.append(step.colour); masks.append(step.mask)
            rewards.append(reward); conts.append(cont); solveds.append(solved)
            grids.append(world.grids.clone())
            tokens.append(world.tokens); pads.append(world.pad); lefts.append(left)
        obs = Obs(world.tokens, target_tokens, world.pad, world.grids, targets, left)
        values.append(self.value(self.critic, obs))
        slows.append(self.value(self.slow, obs))
        stack = lambda xs: torch.stack(xs, 1)
        return {"grids": stack(grids), "actions": stack(actions), "colour": stack(colours), "mask": stack(masks),
                "reward": stack(rewards), "cont": stack(conts), "value": stack(values), "slow": stack(slows),
                "solved": stack(solveds), "targets": targets, "target_tokens": target_tokens,
                "tokens": stack(tokens), "pad": stack(pads), "left": stack(lefts)}

    def learn_from_dream(self, d, distance):
        cfg, bins = self.cfg, self.bins
        B, H = d["reward"].shape
        returns = lambda_return(d["reward"], d["cont"], d["value"], cfg["gamma"], cfg["lam"])
        weights = dream_weights(d["cont"], cfg["gamma"])
        live = weights[:, :H] > 0
        scale = self.norm(returns[live])                  # percentiles of the live returns only (plan.md 2.8)
        advantage = (returns - d["value"][:, :H]) / scale
        distance = distance.to(self.device)
        known = int((distance >= 0).sum())
        total = B * H
        stats = collections.defaultdict(float)
        for lo in range(0, B, cfg["loss_chunk"]):
            rows = slice(lo, min(B, lo + cfg["loss_chunk"]))
            b = rows.stop - rows.start
            grids = d["grids"][rows].reshape(b * (H + 1), *d["grids"].shape[2:])
            tokens = d["tokens"][rows].reshape(b * (H + 1), *d["tokens"].shape[2:])
            pad = d["pad"][rows].reshape(b * (H + 1), -1)
            target_grids = d["targets"][rows].repeat_interleave(H + 1, 0)
            target_tokens = d["target_tokens"][rows].repeat_interleave(H + 1, 0)
            obs = Obs(tokens, target_tokens, pad, grids, target_grids, d["left"][rows].reshape(-1))
            acting = (torch.arange(H + 1, device=self.device) < H).repeat(b)
            step = Step(d["actions"][rows].reshape(-1, 3), d["colour"][rows].reshape(-1),
                        d["mask"][rows].reshape(-1, *d["mask"].shape[2:]))
            logp, ent = self.actor.log_prob_entropy(obs.take(acting), step)
            w = weights[rows, :H].reshape(-1)
            actor_loss = -(w * (advantage[rows].reshape(-1) * logp + cfg["entropy"] * ent)).sum() / total

            out = self.critic(obs, aux=True)
            value_logits = out["value"].view(b, H + 1, -1)[:, :H]
            value_loss = (weights[rows, :H] * (twohot_loss(value_logits, returns[rows], bins)
                                               + twohot_loss(value_logits, d["slow"][rows, :H], bins))).sum() / total
            incoming = weights[rows, :H]                        # the step into s_t (t >= 1) was taken from a live state
            reward_loss = (incoming * twohot_loss(out["reward"].view(b, H + 1, -1)[:, 1:], d["reward"][rows], bins)).sum() / total
            cont_loss = (incoming * F.binary_cross_entropy_with_logits(out["cont"].view(b, H + 1)[:, 1:], d["cont"][rows],
                                                                      reduction="none")).sum() / total
            dist_rows = distance[rows]
            has = dist_rows >= 0
            dist_loss = torch.zeros((), device=self.device)
            if has.any():
                dist_logits = out["distance"].view(b, H + 1, -1)[:, 0][has]
                dist_loss = F.cross_entropy(dist_logits, dist_rows[has].clamp(max=MAX_DISTANCE), reduction="sum") / known
            loss = actor_loss + value_loss + cfg["aux_weight"] * (reward_loss + cont_loss + dist_loss)
            loss.backward()
            stats["actor_loss"] += actor_loss.item()
            stats["value_loss"] += value_loss.item()
            stats["aux_reward_loss"] += reward_loss.item()
            stats["aux_cont_loss"] += cont_loss.item()
            stats["aux_distance_loss"] += dist_loss.item()
            stats["entropy"] += (w * ent).sum().item() / max(1.0, weights[:, :H].sum().item())
        live_w = weights[:, :H]
        stats.update({
            "return_scale": float(scale), "dream_return": float(returns[:, 0].mean()),
            "dream_reward": float((live_w * d["reward"]).sum() / live_w.sum()),
            "dream_solved": float((d["solved"] & live).any(1).float().mean()),
            "dream_ended": float(((d["cont"] == 0) & live).any(1).float().mean()),
            "dream_length": float(live.float().sum(1).mean()),
            "value_max": float(d["value"].max()), "value_min": float(d["value"].min()),
            "advantage_abs": float((advantage.abs() * live).sum() / live.sum()),
        })
        return stats

    # ---- real episodes --------------------------------------------------------------------------------------------- #
    def replay_value_loss(self, episodes):
        cfg, bins = self.cfg, self.bins
        n = len(episodes)
        L = max(len(e.actions) for e in episodes)
        shape = episodes[0].grids[0].shape
        grids = torch.empty(n, L + 1, *shape, dtype=torch.long)
        reward = torch.zeros(n, L)
        cont = episode_continues(episodes, L, cfg["time_aware"])
        lengths = torch.tensor([len(e.actions) for e in episodes])
        for i, e in enumerate(episodes):
            T = len(e.actions)
            grids[i, : T + 1] = torch.stack(e.grids)
            grids[i, T + 1:] = e.grids[-1]
            reward[i, :T] = torch.tensor(e.rewards)
        targets = torch.stack([e.target for e in episodes]).long().to(self.device)
        grids, reward, cont, lengths = grids.to(self.device), reward.to(self.device), cont.to(self.device), lengths.to(self.device)
        flat = grids.reshape(n * (L + 1), *shape)
        tokens, pad = self.encoder(flat)
        target_tokens, _ = self.encoder(targets)
        left = (LIMIT - torch.arange(L + 1, device=self.device)).clamp(min=0).repeat(n)  # episodes start at the limit
        obs = Obs(tokens, target_tokens.repeat_interleave(L + 1, 0), pad, flat, targets.repeat_interleave(L + 1, 0), left)
        logits = self.critic(obs).view(n, L + 1, -1)
        with torch.no_grad():
            values = twohot_mean(logits.detach(), bins)
            slow = self.value(self.slow, obs).view(n, L + 1)
        returns = episode_returns(reward, cont, values, lengths, cfg["gamma"], cfg["lam"])
        valid = (torch.arange(L, device=self.device)[None] < lengths[:, None]).float()
        per = twohot_loss(logits[:, :L], returns, bins) + twohot_loss(logits[:, :L], slow[:, :L], bins)
        loss = cfg["repval_weight"] * (valid * per).sum() / valid.sum()
        loss.backward()
        return {"repval_loss": loss.item(), "repval_value_max": float(values.max())}

    def act(self, env: RealEnv, sampler: PairSampler):
        world = env.world
        with torch.no_grad():
            target_tokens, _ = self.encoder(env.targets)
            left = env.limit - env.steps
            obs = Obs(world.tokens, target_tokens, world.pad, world.grids, env.targets, left)
            prev = world.grids.clone()
            targets = env.targets.clone()
            step = self.actor.act(obs, world)
            reached = world.grids.clone()
            reward, terminal, cut = env.record(prev, step.actions)
        keep = ~terminal
        if self.cfg["time_aware"]:
            keep = keep & ~cut                                   # no step is left from a pair reached at the cut
        if keep.any():
            sampler.add_online(reached[keep], targets[keep], (left - 1)[keep])

    def optimiser_step(self):
        cfg = self.cfg
        grad_actor = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg["clip"])
        grad_critic = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg["clip"])
        self.opt_actor.step(); self.opt_critic.step()
        self.sched_actor.step(); self.sched_critic.step()
        self.opt_actor.zero_grad(set_to_none=True); self.opt_critic.zero_grad(set_to_none=True)
        ema_update(self.slow, self.critic, cfg["slow_mix"])
        return {"grad_actor": float(grad_actor), "grad_critic": float(grad_critic)}

    # ---- the supervised start ------------------------------------------------------------------------------------- #
    def supervised_start(self, sampler, log):
        cfg = self.cfg
        opt = torch.optim.AdamW(self.actor.parameters(), lr=cfg["supervised_lr"], weight_decay=0.0)
        sched = warmup_schedule(opt, cfg["supervised_warmup"])
        chunk = cfg["loss_chunk"]
        for i in range(cfg["supervised_updates"]):
            s, t, a, col, m = sampler.supervised(cfg["supervised_batch"])
            total = 0.0
            for lo in range(0, len(s), chunk):
                rows = slice(lo, lo + chunk)
                grids, targets = s[rows].to(self.device), t[rows].to(self.device)
                tokens, pad = self.encoder(grids)
                target_tokens, _ = self.encoder(targets)
                left = None
                if cfg["time_aware"]:                             # every steps-left value, so none is unseen later
                    left = torch.randint(1, LIMIT + 1, (len(grids),), device=self.device)
                obs = Obs(tokens, target_tokens, pad, grids, targets, left)
                step = Step(a[rows].to(self.device), col[rows].to(self.device), m[rows].to(self.device))
                loss = self.actor.supervised_loss(obs, step) * (len(grids) / len(s))
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg["clip"])
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if i % 50 == 0 or i == cfg["supervised_updates"] - 1:
                log({"phase": "supervised", "update": i, "loss": total})

    # ---- checkpoints -------------------------------------------------------------------------------------------------- #
    def state(self, update):
        return {"update": update, "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "slow": self.slow.state_dict(), "opt_actor": self.opt_actor.state_dict(),
                "opt_critic": self.opt_critic.state_dict(), "sched_actor": self.sched_actor.state_dict(),
                "sched_critic": self.sched_critic.state_dict(), "norm": self.norm.state_dict(),
                "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}}

    def load(self, state):
        for name in ("actor", "critic", "slow", "opt_actor", "opt_critic", "sched_actor", "sched_critic", "norm"):
            getattr(self, name).load_state_dict(state[name])
        torch.set_rng_state(state["rng"]["torch"])
        np.random.set_state(state["rng"]["numpy"])
        random.setstate(state["rng"]["python"])
        return state["update"]


def evaluate(agent, world, eval_set, quick: bool, seed: int):
    mask = eval_set["quick"].numpy() if quick else np.ones(len(eval_set["quick"]), dtype=bool)
    index = torch.as_tensor(np.nonzero(mask)[0])
    agent.actor.eval()
    results = run_episodes(eval_set["state"][index], eval_set["target"][index], world, agent.encoder, agent.actor,
                           batch=agent.cfg["eval_batch"], seed=seed, chunk=agent.cfg["eval_chunk"])
    agent.actor.train()
    sub = {k: v[index] for k, v in eval_set.items()}
    return results, summarise(results, sub)


def audit_validation(agent, world, eval_world, eval_set, heldout, device):
    """Dreams from the quick validation pairs (every pair at the step limit), audited in the interpreter. The dreams
    draw from a forked generator, so the training's random stream is the same with or without this audit."""
    from arc3_dreamer.data import CATEGORIES
    index = torch.as_tensor(np.nonzero(eval_set["quick"].numpy())[0])
    starts, targets = eval_set["state"][index].long(), eval_set["target"][index].long()
    categories = eval_set["category"][index].numpy()
    forked = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=forked):
        torch.manual_seed(agent.cfg["seed"] + 2)
        d = agent.dream(world, starts, targets, torch.full((len(index),), LIMIT))
    return audit(d, eval_world, heldout, groups=categories,
                 group_names={int(c): CATEGORIES[int(c)] for c in set(categories.tolist())})


def main(argv=None):
    cfg = parse_config(argv)
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(cfg["device"])
    if cfg["threads"]:
        torch.set_num_threads(cfg["threads"])
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    started = time.time()
    log_file = open(out / "log.jsonl", "a")

    def log(record):
        record = {"time": round(time.time() - started, 1), **record}
        log_file.write(json.dumps(record) + "\n"); log_file.flush()

    agent = Agent(cfg, device)
    train = load_train(cfg["data"])
    sampler = PairSampler(train, cfg["online_capacity"], seed=cfg["seed"])
    eval_set = torch.load(cfg["eval_set"], weights_only=False)
    eval_world = InterpreterWorld(agent.encoder, workers=cfg["workers"])
    dream_world = eval_world if cfg["world"] == "interpreter" else ModelWorld(agent.stage)
    act_world = InterpreterWorld(agent.encoder, workers=cfg["act_workers"])

    checkpoint = out / "checkpoint.pt"
    update = 0
    if checkpoint.exists():
        update = agent.load(torch.load(checkpoint, map_location=device, weights_only=False))
        log({"phase": "resume", "update": update})
    else:
        meta = {"config": cfg, "provenance": paths.all_provenance(), "host": socket.gethostname(),
                "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                "slurm_job": os.environ.get("SLURM_JOB_ID"), "torch": torch.__version__,
                "train_rows": int(train["state"].shape[0]), "supervised_rows": int(len(train["sup_index"])),
                "eval_pairs": int(len(eval_set["quick"])), "eval_quick_pairs": int(eval_set["quick"].sum()),
                "actor_parameters": sum(p.numel() for p in agent.actor.parameters()),
                "critic_parameters": sum(p.numel() for p in agent.critic.parameters())}
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        if cfg["supervised_start"]:
            agent.supervised_start(sampler, log)
        if cfg["eval_start"]:
            results, summary = evaluate(agent, eval_world, eval_set, quick=False, seed=cfg["seed"])
            log({"phase": "eval_start", "update": 0, "summary": summary})
            (out / "start_eval.json").write_text(json.dumps({
                "update": 0, "summary": summary, "pairs": {k: v.tolist() for k, v in results.items()}}, indent=None))
    heldout = None
    if cfg["world"] == "model" and (cfg["audit_every"] or cfg["audit_eval"]):
        heldout = holdout_table(cfg["model_run"])
        if cfg["audit_eval"] and update == 0:
            log({"phase": "audit", "source": "validation", "update": 0,
                 **audit_validation(agent, dream_world, eval_world, eval_set, heldout, device)})

    env = RealEnv(act_world, cfg["act_envs"], lambda n: sampler(n), limit=LIMIT)
    episodes = collections.deque(maxlen=cfg["episode_buffer"])
    eval_every = max(1, cfg["updates"] // cfg["evaluations"])
    rng = np.random.default_rng(cfg["seed"] + 1)
    while update < cfg["updates"]:
        tick = time.time()
        for _ in range(cfg["act_steps"]):
            agent.act(env, sampler)
        episodes.extend(env.take_finished())
        t_act = time.time() - tick

        starts, targets, distance, left = sampler(cfg["batch"], with_distance=True)
        tick = time.time()
        d = agent.dream(dream_world, starts, targets, left)
        t_dream = time.time() - tick
        tick = time.time()
        stats = agent.learn_from_dream(d, distance)
        if len(episodes) >= cfg["repval_episodes"]:
            pick = rng.choice(len(episodes), cfg["repval_episodes"], replace=False)
            stats.update(agent.replay_value_loss([episodes[i] for i in pick]))
        stats.update(agent.optimiser_step())
        t_learn = time.time() - tick
        update += 1
        if heldout is not None and cfg["audit_every"] and (update % cfg["audit_every"] == 0 or update == 1):
            log({"phase": "audit", "source": "train", "update": update, **audit(d, eval_world, heldout)})
        if update % cfg["log_every"] == 0 or update == 1:
            counts = env.counts
            stats.update({"phase": "rl", "update": update, "t_act": round(t_act, 3), "t_dream": round(t_dream, 3),
                          "t_learn": round(t_learn, 3), "act_episodes": counts["episodes"],
                          "act_success": counts["solved"] / max(1, counts["episodes"]),
                          "act_one_colour": counts["one_colour"] / max(1, counts["episodes"]),
                          "online_pairs": sampler.online_size, "lr": agent.sched_actor.get_last_lr()[0]})
            log(stats)
            for key in ("episodes", "solved", "one_colour", "cut"):
                env.counts[key] = 0
        if update % eval_every == 0 or update == cfg["updates"]:
            final = update == cfg["updates"]
            results, summary = evaluate(agent, eval_world, eval_set, quick=not final, seed=cfg["seed"])
            log({"phase": "eval_full" if final else "eval_quick", "update": update, "summary": summary})
            if heldout is not None and cfg["audit_eval"]:
                log({"phase": "audit", "source": "validation", "update": update,
                     **audit_validation(agent, dream_world, eval_world, eval_set, heldout, device)})
            torch.save(agent.state(update), str(checkpoint) + ".tmp")
            os.replace(str(checkpoint) + ".tmp", checkpoint)
            if final:
                (out / "final_eval.json").write_text(json.dumps({
                    "update": update, "summary": summary,
                    "pairs": {k: v.tolist() for k, v in results.items()}}, indent=None))
        if (time.time() - started) / 3600 > cfg["max_hours"]:
            torch.save(agent.state(update), str(checkpoint) + ".tmp")
            os.replace(str(checkpoint) + ".tmp", checkpoint)
            log({"phase": "stopped_for_time", "update": update})
            break
    eval_world.close(); act_world.close()
    log({"phase": "done", "update": update, "hours": (time.time() - started) / 3600})


if __name__ == "__main__":
    main()
