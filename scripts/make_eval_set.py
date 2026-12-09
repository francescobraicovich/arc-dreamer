"""Write the fixed D2 evaluation set before any training (docs/project/plan.md, section 3.1).

    python scripts/make_eval_set.py --sources <v2_full.pt> <v2_eval.pt> --out results/d2_eval_set.pt

One pair per validation group (first grid of the success trajectory, and its target), at most 500 per (category,
pruned_depth stratum), seed 0; the first 50 of each cell form the quick subset used during training. Writes the
tensors and a JSON manifest with their md5 and the cell counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from arc3_dreamer import paths  # noqa: E402
from arc3_dreamer.data import make_eval_set, tensor_md5  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sources", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-cell", type=int, default=500)
    p.add_argument("--quick-per-cell", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} exists; the evaluation set is written once")
    eval_set, cells = make_eval_set(args.sources, args.per_cell, args.quick_per_cell, args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(eval_set, out)
    manifest = {"sources": [str(Path(s).resolve()) for s in args.sources], "per_cell": args.per_cell,
                "quick_per_cell": args.quick_per_cell, "seed": args.seed, "split": "validation (1)",
                "pairs": int(len(eval_set["quick"])), "quick_pairs": int(eval_set["quick"].sum()),
                "md5": tensor_md5(eval_set), "cells": cells, "provenance": paths.all_provenance()}
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k != "provenance"}, indent=1))


if __name__ == "__main__":
    main()
