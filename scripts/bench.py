"""The D0 speed table: interpreter steps per second per core and through the worker pool, against world-model passes
per second (encoder alone, and the full three-call step), on this machine. Writes results/speed_<host>.json.

    python scripts/bench.py --run <I-have-a-dreamer run dir> --data <data .pt> [--device cuda] [--workers 16]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from arc3_dreamer import paths  # noqa: E402
from arc3_dreamer.interp_pool import InterpreterPool  # noqa: E402
from arc3_dreamer.world import Encoder, ModelWorld, load_stage  # noqa: E402


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def random_triples(rng, n):
    return np.stack([rng.integers(23, size=n), rng.integers(5, size=n), rng.integers(18, size=n)], 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    device = torch.device(args.device)
    rng = np.random.default_rng(0)

    data = torch.load(args.data, map_location="cpu", weights_only=False, mmap=True)
    total = data["state"].shape[0]
    grids = data["state"][torch.as_tensor(np.sort(rng.choice(total, args.batch, replace=False)))].numpy().astype(np.int8)
    result = {"host": socket.gethostname(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
              "slurm_cpus": os.environ.get("SLURM_CPUS_PER_TASK"), "slurm_job": os.environ.get("SLURM_JOB_ID"),
              "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "batch": args.batch, "run": args.run, "data": args.data, "provenance": paths.all_provenance()}

    # ---- interpreter, one core ------------------------------------------------------------------------------------ #
    pool = InterpreterPool(0)
    pool.set(grids[:256])
    triples = random_triples(rng, 256)
    start = time.perf_counter()
    for _ in range(4):
        pool.set(grids[:256])
        pool.colour(triples[:, 0]); pool.mask(triples[:, 1]); pool.next(triples[:, 2])
    seconds = time.perf_counter() - start
    result["interpreter_steps_per_second_one_core"] = 4 * 256 / seconds

    # ---- interpreter through the worker pool ---------------------------------------------------------------------- #
    pool = InterpreterPool(args.workers)
    pool.set(grids)
    for _ in range(2):                                                  # warm the workers
        t = random_triples(rng, args.batch)
        pool.colour(t[:, 0]); pool.mask(t[:, 1]); pool.next(t[:, 2])
    steps = 10
    start = time.perf_counter()
    for _ in range(steps):
        t = random_triples(rng, args.batch)
        pool.colour(t[:, 0]); pool.mask(t[:, 1]); pool.next(t[:, 2])
    seconds = time.perf_counter() - start
    result["pool_workers"] = args.workers
    result["pool_steps_per_second"] = steps * args.batch / seconds
    pool.set(grids[:64])
    start = time.perf_counter()
    pool.enumerate()
    result["pool_enumerations_per_second"] = 64 / (time.perf_counter() - start)
    pool.close()

    # ---- the model ------------------------------------------------------------------------------------------------- #
    stage = load_stage(args.run, device)
    for autocast in ([False, True] if device.type == "cuda" else [False]):
        tag = "bf16" if autocast else "fp32"
        encoder = Encoder(stage, autocast)
        world = ModelWorld(stage, autocast)
        g = torch.as_tensor(grids, device=device).long()
        for _ in range(2):
            encoder(g)
        sync(device)
        start = time.perf_counter()
        for _ in range(steps):
            encoder(g)
        sync(device)
        result[f"encoder_grids_per_second_{tag}"] = steps * args.batch / (time.perf_counter() - start)
        world.reset(g)
        t = torch.as_tensor(random_triples(rng, args.batch), device=device)
        for _ in range(2):
            world.reset(g); world.apply(t)
        sync(device)
        start = time.perf_counter()
        for _ in range(steps):
            world.reset(g)
            world.apply(t)                       # three heads + the encoder pass of the new grid (and reset's)
        sync(device)
        result[f"model_steps_per_second_{tag}"] = steps * args.batch / (time.perf_counter() - start)
        world.reset(g[:64])
        world.enumerate(chunk=64)                # warm-up: new shapes
        sync(device)
        start = time.perf_counter()
        world.enumerate(chunk=64)
        sync(device)
        result[f"model_enumerations_per_second_{tag}"] = 64 / (time.perf_counter() - start)

    out = Path(args.out or ROOT / "results" / f"speed_{socket.gethostname().split('.')[0]}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "provenance"}, indent=1))


if __name__ == "__main__":
    main()
