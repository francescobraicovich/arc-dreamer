"""The random policy on the D2 evaluation set: uniform over the 2,070 triples, 16-step limit, `--runs` runs per pair
(eight in the protocol), in the interpreter. Writes per-pair success rates and the summary.

    python scripts/evaluate_random.py --eval-set results/d2_eval_set.pt --model-run <run> --out results/d2_random.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from arc3_dreamer import paths  # noqa: E402
from arc3_dreamer.evaluate import run_episodes, summarise  # noqa: E402
from arc3_dreamer.train import pick_device  # noqa: E402
from arc3_dreamer.world import Encoder, InterpreterWorld, load_stage  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-set", required=True)
    p.add_argument("--model-run", required=True, help="only its encoder is used (the world needs tokens)")
    p.add_argument("--out", required=True)
    p.add_argument("--runs", type=int, default=8)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    device = pick_device(args.device)
    eval_set = torch.load(args.eval_set, weights_only=False)
    encoder = Encoder(load_stage(args.model_run, device))
    world = InterpreterWorld(encoder, workers=args.workers)
    n = len(eval_set["quick"])
    solved = np.zeros((args.runs, n))
    for run in range(args.runs):
        res = run_episodes(eval_set["state"], eval_set["target"], world, encoder, None, seed=1000 + run)
        solved[run] = res["solved"]
    world.close()
    rate = solved.mean(0)
    summary = summarise({"solved": rate}, eval_set)
    Path(args.out).write_text(json.dumps({"runs": args.runs, "summary": summary, "pairs": {"solved_rate": rate.tolist()},
                                          "provenance": paths.all_provenance()}))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
