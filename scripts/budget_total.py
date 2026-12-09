"""The GPU-hours used so far, summed from the budget files (docs/project/progress.md, jobs table).

    python scripts/budget_total.py [--tags d2,d2b,d3]

Reads results/<tag>_budget.json for each tag, in order (each written by scripts/budget_d2.py from sacct), and writes
results/budget_total.json: each tag's sacct hours, the running total after it, and the total. Jobs cancelled before
they started have no budget file entry and count 0.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="d2,d2b,d3")
    args = ap.parse_args()
    results = ROOT / "results"
    rows, total = [], 0.0
    for tag in args.tags.split(","):
        budget = json.loads((results / f"{tag}_budget.json").read_text())
        hours = budget["slurm_hours_total"]
        total += hours
        rows.append({"tag": tag, "jobs": sorted(budget["slurm_jobs"]), "hours": hours, "running_total": total})
    out = {"source": "results/<tag>_budget.json, slurm_hours_total", "tags": rows, "total_hours": total}
    (results / "budget_total.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in rows:
        print(f"{r['tag']:>4}  {r['hours']:.3f}  running total {r['running_total']:.3f}  jobs {', '.join(r['jobs'])}")


if __name__ == "__main__":
    main()
