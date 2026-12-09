"""The D2 tables and the stop rule, from the raw files only (docs/project/plan.md, section 3.1).

    python scripts/report_d2.py [--tag d2] [--runs runs/<tag>] [--results results]

Reads the evaluation set, the random policy's per-pair success rates and each run's final_eval.json and log.jsonl;
copies the run files it used into results/<tag>/<run>/; writes results/<tag>_report.json and results/<tag>.md (the
same tables in markdown) and prints the markdown. The tag is d2 for the first runs, d2b for the time-aware ones
(plan.md, sections 2.9 and 3.2); both use the same evaluation set and random baseline.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from arc3_dreamer.data import CATEGORIES, DEPTH_STRATA, stratum_name  # noqa: E402

RUNS = ("chained", "chained_sup", "flat")
CHAINED = ("chained", "chained_sup")
RESAMPLES = 2000
# Added after the results, to diagnose the collapse of two actors; read by no rule.
DRIFT_EVERY = 200
DRIFT_KEYS = ("update", "dream_reward", "dream_return", "dream_ended", "value_min", "entropy", "grad_actor",
              "act_one_colour")
DRIFT_UPDATES = (100,)                                  # one early row as well, for the baseline's start


def bootstrap_interval(values: np.ndarray, seed: int = 0):
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(RESAMPLES, len(values)))].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="d2")
    p.add_argument("--runs", default=None)
    p.add_argument("--results", default=str(ROOT / "results"))
    args = p.parse_args()
    tag = args.tag
    runs_dir, results = Path(args.runs or ROOT / "runs" / tag), Path(args.results)
    eval_set = torch.load(results / "d2_eval_set.pt", weights_only=False)
    manifest = json.loads((results / "d2_eval_set.json").read_text())
    category = eval_set["category"].numpy()
    depth = eval_set["pruned_depth"].numpy()
    random_rate = np.asarray(json.loads((results / "d2_random.json").read_text())["pairs"]["solved_rate"])

    policies = {"random": random_rate}
    value_max, updates, noop_share, curves, drift, endings = {}, {}, {}, {}, {}, {}
    for name in RUNS:
        final = runs_dir / name / "final_eval.json"
        if not final.exists():
            print(f"(no {final})")
            continue
        target = results / tag / name
        target.mkdir(parents=True, exist_ok=True)
        for f in ("final_eval.json", "log.jsonl", "meta.json"):
            if (runs_dir / name / f).resolve() != (target / f).resolve():      # --runs results/d2 reads the copies
                shutil.copy(runs_dir / name / f, target / f)
        record = json.loads(final.read_text())
        policies[name] = np.asarray(record["pairs"]["solved"], dtype=float)
        updates[name] = record["update"]
        pairs = record["pairs"]
        steps = np.asarray(pairs["steps"])
        endings[name] = {"solved": float(np.mean(pairs["solved"])), "one_colour": float(np.mean(pairs["one_colour"])),
                         "mean_steps": float(steps.mean()), "ended_at_step_1": float((steps == 1).mean()),
                         "mean_return": float(np.mean(pairs["returns"]))}
        if "noop_steps" in record["pairs"]:
            noop_share[name] = np.asarray(record["pairs"]["noop_steps"], float) / np.maximum(1, record["pairs"]["steps"])
        peak = -np.inf
        curves[name] = {}
        drift[name] = []
        for line in (runs_dir / name / "log.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("phase") == "rl" and (r["update"] % DRIFT_EVERY == 0 or r["update"] in DRIFT_UPDATES):
                drift[name].append({k: r[k] for k in DRIFT_KEYS})
            if r.get("phase") in ("eval_quick", "eval_full"):
                curves[name][r["update"]] = {k: r["summary"][k]["success"] for k in ("all/1", "all/2") if k in r["summary"]}
            for key in ("value_max", "repval_value_max"):
                if key in r:
                    peak = max(peak, r[key])
        value_max[name] = float(peak)

    def cell_mask(c, low, high):
        m = (depth >= low) & (depth <= high)
        return m if c is None else m & (category == c)

    table = {}
    for low, high in DEPTH_STRATA:
        for c in [None] + sorted(set(category.tolist())):
            m = cell_mask(c, low, high)
            if not m.any():
                continue
            key = f"{'all' if c is None else CATEGORIES[c]}/{stratum_name(low, high)}"
            table[key] = {"n": int(m.sum()), **{name: float(v[m].mean()) for name, v in policies.items()}}

    rule = {}
    for name in CHAINED:
        if name not in policies:
            continue
        checks = {}
        for d in (1, 2):
            m = cell_mask(None, d, d)
            diff = policies[name][m] - random_rate[m]
            low, high = bootstrap_interval(diff, seed=d)
            checks[str(d)] = {"difference": float(diff.mean()), "interval": [low, high],
                              "passes": bool(diff.mean() >= 0.10 and low > 0)}
        mean_1_4 = float(np.mean([policies[name][cell_mask(None, d, d)].mean() for d in (1, 2, 3, 4)]))
        rule[name] = {"depths": checks, "passes": all(c["passes"] for c in checks.values()), "mean_success_1_to_4": mean_1_4}
    passing = [n for n in CHAINED if n in rule and rule[n]["passes"]]
    d3_actor = None
    if passing:
        d3_actor = max(passing, key=lambda n: (rule[n]["mean_success_1_to_4"], n == "chained_sup"))
    # Diagnostic only (section 3.1): the mean share of a pair's steps that left the grid unchanged. No rule reads it.
    noop_table = {f"all/{stratum_name(low, high)}": {name: float(v[cell_mask(None, low, high)].mean())
                                                     for name, v in noop_share.items()}
                  for low, high in DEPTH_STRATA if cell_mask(None, low, high).any()}
    report = {"eval_set_md5": manifest["md5"], "pairs": int(len(depth)), "updates": updates, "table": table,
              "diagnostic_noop_share": noop_table, "diagnostic_quick_curves": curves,
              "diagnostic_after_results_drift": drift, "diagnostic_after_results_endings": endings,
              "stop_rule": rule, "d3_goes_ahead": bool(passing), "d3_actor": d3_actor,
              "value_max": value_max, "value_bound": 125.0,
              "value_check_passes": {k: v <= 125.0 for k, v in value_max.items()}}
    (results / f"{tag}_report.json").write_text(json.dumps(report, indent=1))

    title = {"d2": "D2: the control arm", "d2b": "D2b: the control arm, time-aware agent"}.get(tag, tag)
    lines = [f"# {title}", "",
             f"Generated by `scripts/report_d2.py --tag {tag}` from `results/d2_eval_set.pt` (md5 {manifest['md5']}), "
             f"`results/d2_random.json` and `results/{tag}/<run>/`. Protocol: `docs/project/plan.md`, section 3.1"
             + (", with the change of sections 2.9 and 3.2." if tag == "d2b" else ".") , "",
             f"Updates per actor: {updates}. Greedy actors, final checkpoint; random policy averaged over "
             f"{json.loads((results / 'd2_random.json').read_text())['runs']} runs per pair. Success rate per cell:", ""]
    names = list(policies)
    lines.append("| cell | n | " + " | ".join(names) + " |")
    lines.append("|---|---|" + "---|" * len(names))
    for key, row in table.items():
        lines.append(f"| {key} | {row['n']} | " + " | ".join(f"{row[n]:.3f}" for n in names) + " |")
    lines += ["", "## Stop rule", "",
              "Greedy success minus random success, pooled over categories, with the paired 95% bootstrap interval "
              f"({RESAMPLES} resamples of pairs). A pass needs a difference of at least 0.10 and a lower bound above 0.", "",
              "| actor | depth | difference | 95% interval | result |", "|---|---|---|---|---|"]
    for name, r in rule.items():
        for d, c in r["depths"].items():
            lines.append(f"| {name} | {d} | {c['difference']:+.3f} | [{c['interval'][0]:+.3f}, {c['interval'][1]:+.3f}] | "
                         f"{'pass' if c['passes'] else 'fail'} |")
    lines += ["", f"D3 goes ahead: **{'yes' if report['d3_goes_ahead'] else 'no'}**"
              + (f", with `{d3_actor}`." if d3_actor else "."), "",
              "Mean success over depths 1 to 4: "
              + ", ".join(f"{n} {r['mean_success_1_to_4']:.3f}" for n, r in rule.items()) + ".", "",
              "## Value check", "",
              "Largest value predicted by each critic over training (bound 125): "
              + ", ".join(f"{n} {v:.2f} ({'pass' if v <= 125.0 else 'FAIL'})" for n, v in value_max.items()) + "."]
    if noop_table:
        lines += ["", "## Diagnostic: steps that changed nothing", "",
                  "Declared before any result as a diagnostic only; no rule reads it. Mean share of a pair's steps that "
                  "left the grid unchanged, greedy actors, full set.", "",
                  "| depth | " + " | ".join(noop_share) + " |", "|---|" + "---|" * len(noop_share)]
        for key, row in noop_table.items():
            lines.append(f"| {key} | " + " | ".join(f"{row[n]:.3f}" for n in noop_share) + " |")
    if any(curves.values()):
        lines += ["", "## Diagnostic: success over training", "",
                  "Quick subset (at most 50 pairs per cell) at each tenth of the budget; the last row is the full set. "
                  "Depth 1 / depth 2, pooled over categories. Read by no rule; the final checkpoint is the one reported.",
                  "", "| update | " + " | ".join(curves) + " |", "|---|" + "---|" * len(curves)]
        for u in sorted({u for c in curves.values() for u in c}):
            cells = []
            for n in curves:
                c = curves[n].get(u)
                cells.append(f"{c.get('all/1', float('nan')):.3f} / {c.get('all/2', float('nan')):.3f}" if c else "")
            lines.append(f"| {u} | " + " | ".join(cells) + " |")
    if endings:
        when = ("Added on 2026-12-08, after the D2 table above was seen" if tag == "d2"
                else "Declared before the D2b results")
        lines += ["", f"## Diagnostic{' added after the results' if tag == 'd2' else ''}: how the greedy episodes end", "",
                  f"{when}; read by no rule. Over the full set: the share of "
                  "pairs solved, the share whose episode ended in a one-colour grid, the mean number of steps, the share "
                  "that ended after one step, and the mean return of an episode.", "",
                  "| actor | solved | one-colour | mean steps | ended at step 1 | mean return |", "|---|---|---|---|---|---|"]
        for name, e in endings.items():
            lines.append(f"| {name} | {e['solved']:.3f} | {e['one_colour']:.3f} | {e['mean_steps']:.2f} | "
                         f"{e['ended_at_step_1']:.3f} | {e['mean_return']:.2f} |")
    if any(drift.values()):
        why = ("Added on 2026-12-08, after the D2 table above was seen, to find why two actors end every episode in "
               "one step" if tag == "d2" else "Declared before the D2b results, to compare with D2's (`docs/project/results/d2_control_arm.md`)")
        lines += ["", f"## Diagnostic{' added after the results' if tag == 'd2' else ''}: the drift of the returns", "",
                  f"{why}; read by no rule. Every 200 updates, from each run's log: the mean reward per live dream step, "
                  "the mean λ-return from the dreams' start states, the share of dreams that end, the critic's lowest value in the batch, "
                  "the actor's entropy (nats; uniform over the 2,070 triples is 7.64), the norm of the actor's gradient before "
                  "clipping, and the share of real training episodes that ended in a one-colour grid.", "",
                  "| run | update | reward/step | λ-return | ended | lowest value | entropy | actor gradient | real one-colour |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for name, rows in drift.items():
            for d in rows:
                lines.append(f"| {name} | {d['update']} | {d['dream_reward']:.1f} | {d['dream_return']:.1f} | "
                             f"{d['dream_ended']:.2f} | {d['value_min']:.1f} | {d['entropy']:.2f} | {d['grad_actor']:.2f} | "
                             f"{d['act_one_colour']:.2f} |")
    text = "\n".join(lines) + "\n"
    (results / f"{tag}.md").write_text(text)
    print(text)

if __name__ == "__main__":
    main()
