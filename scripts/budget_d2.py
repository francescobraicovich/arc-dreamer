"""The D2 budget figures, from the raw files only (docs/project/plan.md, section 3.1; docs/project/results/).

    python scripts/budget_d2.py [--tag d2] [--pilot runs/d2_pilot] [--runs runs/<tag>] [--jobs 812513,812560,...]

Reads the check job's pilot run (log.jsonl, final_eval.json; tag d2 only) and the runs' logs; with --jobs, also asks
sacct for each job's elapsed time (run it on the cluster for that). Copies the pilot's log, final evaluation and meta
into results/d2_pilot/ and writes results/<tag>_budget.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ("chained", "chained_sup", "flat")


def read_log(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def pilot_figures(pilot: Path, results: Path):
    copy = results / "d2_pilot"
    copy.mkdir(parents=True, exist_ok=True)
    for f in ("log.jsonl", "final_eval.json", "meta.json"):
        if (pilot / f).resolve() != (copy / f).resolve():
            shutil.copy(pilot / f, copy / f)
    log = read_log(pilot / "log.jsonl")
    rl = {r["update"]: r for r in log if r.get("phase") == "rl"}
    first, last = min(u for u in rl if u >= 10), max(rl)
    full = next(r for r in log if r.get("phase") == "eval_full")
    before = max((r for r in log if r["time"] < full["time"] and r.get("phase") != "eval_full"), key=lambda r: r["time"])
    steps = json.loads((pilot / "final_eval.json").read_text())["pairs"]["steps"]
    return {
        "seconds_per_update": (rl[last]["time"] - rl[first]["time"]) / (last - first),
        "updates_timed": [first, last],
        "full_eval_seconds": full["time"] - before["time"],
        "greedy_mean_steps": sum(steps) / len(steps),
        "hours": next(r["hours"] for r in log if r.get("phase") == "done"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="d2")
    p.add_argument("--pilot", default=None)
    p.add_argument("--runs", default=None)
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--jobs", default="")
    args = p.parse_args()
    tag = args.tag
    if args.pilot is None:
        args.pilot = str(ROOT / "runs/d2_pilot") if tag == "d2" else ""
    runs, results = Path(args.runs or ROOT / "runs" / tag), Path(args.results)
    out = {}
    if args.pilot:
        out["pilot"] = pilot_figures(Path(args.pilot), results)

    out["runs"] = {}
    for name in RUNS:
        path = runs / name / "log.jsonl"
        if not path.exists():
            path = results / tag / name / "log.jsonl"
        if path.exists():
            log = read_log(path)
            done = [r for r in log if r.get("phase") == "done"]
            rl = {r["update"]: r["time"] for r in log if r.get("phase") == "rl"}
            out["runs"][name] = {"hours": done[-1]["hours"] if done else None,
                                 # the timing check of section 3.1: updates 10 to 20, before any evaluation
                                 "seconds_per_update_10_to_20": (rl[20] - rl[10]) / 10 if 10 in rl and 20 in rl else None}
    out["runs_hours_total"] = sum(r["hours"] for r in out["runs"].values() if r["hours"] is not None)

    if args.jobs:
        lines = subprocess.run(["sacct", "-j", args.jobs, "-X", "-n", "-P", "-o", "JobID,ElapsedRaw,State"],
                               capture_output=True, text=True, check=True).stdout.split()
        jobs = {}
        for line in lines:
            job, seconds, state = line.split("|")
            jobs[job] = {"hours": int(seconds) / 3600, "state": state}
        out["slurm_jobs"] = jobs
        out["slurm_hours_total"] = sum(j["hours"] for j in jobs.values())
    elif (results / f"{tag}_budget.json").exists():      # keep the sacct figures when rerun off the cluster
        old = json.loads((results / f"{tag}_budget.json").read_text())
        for key in ("slurm_jobs", "slurm_hours_total"):
            if key in old:
                out[key] = old[key]

    (results / f"{tag}_budget.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
