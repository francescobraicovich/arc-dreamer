"""The D3 tables, from the raw files only (docs/project/plan.md, section 3.3).

    python scripts/report_d3.py [--runs runs/d3] [--d2b results/d2b/chained_sup] [--results results]

Reads the evaluation set, the random policy's per-pair success rates, D2b's `chained_sup` run and the D3 run
(`final_eval.json`, `start_eval.json`, `log.jsonl`); copies the D3 run files it used into results/d3/chained_sup/;
writes results/d3_report.json and results/d3.md (the same tables in markdown) and prints the markdown.
No rule reads these numbers (plan.md 3.3).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from arc3_dreamer.data import CATEGORIES, DEPTH_STRATA, stratum_name  # noqa: E402
from report_d2 import DRIFT_EVERY, DRIFT_KEYS, DRIFT_UPDATES, RESAMPLES, bootstrap_interval  # noqa: E402

NAME = "chained_sup"
LOSS_TOLERANCE = 1e-3          # fixed in plan.md 3.3 before any D3 number
GATE = 0.80                    # consideration 3
AUDIT_EVERY_ROW = 200          # rows of the training-audit table (the audit itself runs every 20 updates)
AUDIT_KEYS = ("exact_all_steps", "dream_success_real", "real_success_missed", "dream_one_colour_real",
              "return_dream", "return_real", "return_difference", "return_difference_abs")


def read_log(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def fmt(x, digits=3):
    return "–" if x is None else f"{x:.{digits}f}"


def signed(x):
    return f"{x:+.3f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=str(ROOT / "runs" / "d3"))
    p.add_argument("--d2b", default=str(ROOT / "results" / "d2b" / NAME))
    p.add_argument("--results", default=str(ROOT / "results"))
    args = p.parse_args()
    run, d2b, results = Path(args.runs) / NAME, Path(args.d2b), Path(args.results)

    eval_set = torch.load(results / "d2_eval_set.pt", weights_only=False)
    manifest = json.loads((results / "d2_eval_set.json").read_text())
    category, depth = eval_set["category"].numpy(), eval_set["pruned_depth"].numpy()
    random_rate = np.asarray(json.loads((results / "d2_random.json").read_text())["pairs"]["solved_rate"])

    target = results / "d3" / NAME
    target.mkdir(parents=True, exist_ok=True)
    for f in ("final_eval.json", "start_eval.json", "log.jsonl", "meta.json"):
        if (run / f).resolve() != (target / f).resolve():               # --runs results/d3 reads the copies
            shutil.copy(run / f, target / f)

    final = json.loads((run / "final_eval.json").read_text())
    start = json.loads((run / "start_eval.json").read_text())
    d2b_final = json.loads((d2b / "final_eval.json").read_text())
    policies = {"random": random_rate,
                "d2b": np.asarray(d2b_final["pairs"]["solved"], float),
                "d3_start": np.asarray(start["pairs"]["solved"], float),
                "d3": np.asarray(final["pairs"]["solved"], float)}
    log, d2b_log = read_log(run / "log.jsonl"), read_log(d2b / "log.jsonl")

    def cell(c, low, high):
        m = (depth >= low) & (depth <= high)
        return m if c is None else m & (category == c)

    table = {}
    for low, high in DEPTH_STRATA:
        for c in [None] + sorted(set(category.tolist())):
            m = cell(c, low, high)
            if m.any():
                key = f"{'all' if c is None else CATEGORIES[c]}/{stratum_name(low, high)}"
                table[key] = {"n": int(m.sum()), **{k: float(v[m].mean()) for k, v in policies.items()}}

    comparisons = {}
    for i, (low, high) in enumerate(DEPTH_STRATA):
        m = cell(None, low, high)
        if not m.any():
            continue
        row = {}
        for name, (a, b) in (("d3_minus_d2b", ("d3", "d2b")), ("d3_minus_start", ("d3", "d3_start")),
                             ("d2b_minus_start", ("d2b", "d3_start"))):
            diff = policies[a][m] - policies[b][m]
            row[name] = {"difference": float(diff.mean()), "interval": list(bootstrap_interval(diff, seed=i + 1))}
        base = policies["d2b"][m].mean()
        row["share_kept"] = None if base == 0 else float(policies["d3"][m].mean() / base)
        comparisons[stratum_name(low, high)] = row

    sup = {r["update"]: r["loss"] for r in log if r.get("phase") == "supervised"}
    sup_d2b = {r["update"]: r["loss"] for r in d2b_log if r.get("phase") == "supervised"}
    gaps = [abs(sup[u] - sup_d2b[u]) for u in sup if u in sup_d2b]
    loss_check = {"updates_compared": len(gaps), "updates_d3": len(sup), "updates_d2b": len(sup_d2b),
                  "largest_difference": max(gaps) if gaps else None, "tolerance": LOSS_TOLERANCE,
                  "holds": bool(gaps) and len(gaps) == len(sup) == len(sup_d2b) and max(gaps) <= LOSS_TOLERANCE}

    def endings(pairs):
        steps = np.asarray(pairs["steps"])
        return {"solved": float(np.mean(pairs["solved"])), "one_colour": float(np.mean(pairs["one_colour"])),
                "mean_steps": float(steps.mean()), "ended_at_step_1": float((steps == 1).mean()),
                "mean_return": float(np.mean(pairs["returns"]))}
    ending = {"d2b": endings(d2b_final["pairs"]), "d3_start": endings(start["pairs"]), "d3": endings(final["pairs"])}
    noop = {}
    for name, rec in (("d2b", d2b_final), ("d3_start", start), ("d3", final)):
        share = np.asarray(rec["pairs"]["noop_steps"], float) / np.maximum(1, rec["pairs"]["steps"])
        noop[name] = {f"all/{stratum_name(lo, hi)}": float(share[cell(None, lo, hi)].mean())
                      for lo, hi in DEPTH_STRATA if cell(None, lo, hi).any()}

    value_max = max(r.get(k, -np.inf) for r in log for k in ("value_max", "repval_value_max"))
    drift = [{k: r[k] for k in DRIFT_KEYS} for r in log
             if r.get("phase") == "rl" and (r["update"] % DRIFT_EVERY == 0 or r["update"] in DRIFT_UPDATES)]
    timing = [r for r in log if r.get("phase") == "rl" and r["update"] in (10, 20)]
    seconds_per_update = (timing[1]["time"] - timing[0]["time"]) / 10 if len(timing) == 2 else None
    curve = {r["update"]: {k: r["summary"][k]["success"] for k in ("all/1", "all/2") if k in r["summary"]}
             for r in log if r.get("phase") in ("eval_start", "eval_quick", "eval_full")}

    audits_train = [r for r in log if r.get("phase") == "audit" and r["source"] == "train"]
    audits_val = [r for r in log if r.get("phase") == "audit" and r["source"] == "validation"]
    train_rows = [{"update": r["update"], "exact_so_far_last": next((x for x in reversed(r["exact_so_far"]) if x is not None), None),
                   **{k: r[k] for k in AUDIT_KEYS}}
                  for r in audits_train if r["update"] == 1 or r["update"] % AUDIT_EVERY_ROW == 0]
    audit_counts = {"train": len(audits_train), "train_dreams_each": sorted({r["dreams"] for r in audits_train}),
                    "validation": len(audits_val), "validation_dreams_each": sorted({r["dreams"] for r in audits_val})}
    gate = {}
    for r in audits_val:
        curve_rearc = r.get("exact_so_far/rearc", [])
        below = [i + 1 for i, x in enumerate(curve_rearc) if x is not None and x < GATE]
        gate[r["update"]] = {"first_step_below": below[0] if below else None,
                             "exact_so_far_rearc": curve_rearc}

    report = {"eval_set_md5": manifest["md5"], "pairs": int(len(depth)), "update": final["update"],
              "table": table, "comparisons": comparisons, "supervised_loss_check": loss_check,
              "endings": ending, "noop_share": noop, "value_max": float(value_max), "value_bound": 125.0,
              "value_check_passes": bool(value_max <= 125.0), "drift": drift, "quick_curve": curve,
              "seconds_per_update_10_to_20": seconds_per_update, "audit_train": train_rows,
              "audit_counts": audit_counts, "audit_validation": audits_val, "gate": gate}
    (results / "d3_report.json").write_text(json.dumps(report, indent=1))

    L = ["# D3: dreaming in the frozen model", "",
         f"Generated by `scripts/report_d3.py` from `results/d2_eval_set.pt` (md5 {manifest['md5']}), "
         f"`results/d2_random.json`, `results/d2b/{NAME}/` and `results/d3/{NAME}/`. Protocol: `docs/project/plan.md`, "
         "section 3.3. No rule reads these numbers.", "",
         f"D3: `{NAME}`, time-aware, {final['update']} updates, dreams in the model. D2b: the same run with dreams in the "
         "interpreter. Start: D3's actor after the supervised start, before any update. All greedy, scored in the "
         "interpreter; random policy averaged over 8 runs per pair. Success rate per cell:", "",
         "| cell | n | random | D2b | D3 start | D3 |", "|---|---|---|---|---|---|"]
    for key, v in table.items():
        L.append(f"| {key} | {v['n']} | {v['random']:.3f} | {v['d2b']:.3f} | {v['d3_start']:.3f} | {v['d3']:.3f} |")
    L += ["", "## Paired differences", "",
          f"Pooled over categories, with the paired 95% bootstrap interval ({RESAMPLES} resamples of pairs). The share "
          "kept is D3's success over D2b's.", "",
          "| depth | D3 − D2b | D3 − start | D2b − start | share kept |", "|---|---|---|---|---|"]
    for key, row in comparisons.items():
        cells = [f"{signed(row[n]['difference'])} [{signed(row[n]['interval'][0])}, {signed(row[n]['interval'][1])}]"
                 for n in ("d3_minus_d2b", "d3_minus_start", "d2b_minus_start")]
        L.append(f"| {key} | " + " | ".join(cells) + f" | {fmt(row['share_kept'])} |")
    lc = loss_check
    L += ["", f"**The supervised-start check.** D3's and D2b's logged supervised losses, compared at "
          f"{lc['updates_compared']} logged updates: largest difference {fmt(lc['largest_difference'], 6)}, tolerance "
          f"{lc['tolerance']}. The check {'holds' if lc['holds'] else 'does not hold'}, so the start evaluation stands for "
          + ("D2b's start too." if lc["holds"] else "D3's start only, and the D2b − start column is not read."),
          "", f"**Value check.** Largest value over training: {value_max:.2f} (bound 125, "
          f"{'pass' if value_max <= 125 else 'fail'}).", "",
          "## How the greedy episodes end", "", "Over the full set.", "",
          "| policy | solved | one-colour | mean steps | ended at step 1 | mean return |", "|---|---|---|---|---|---|"]
    labels = {"d2b": "D2b", "d3_start": "D3 start", "d3": "D3"}
    for name, e in ending.items():
        L.append(f"| {labels[name]} | {e['solved']:.3f} | {e['one_colour']:.3f} | {e['mean_steps']:.2f} | "
                 f"{e['ended_at_step_1']:.3f} | {e['mean_return']:.2f} |")
    L += ["", "Share of a pair's steps that left the grid unchanged:", "", "| depth | D2b | D3 start | D3 |",
          "|---|---|---|---|"]
    for key in noop["d3"]:
        L.append(f"| {key} | " + " | ".join(f"{noop[n][key]:.3f}" for n in ("d2b", "d3_start", "d3")) + " |")
    L += ["", "## The dream audit: training dreams", "",
          f"Each update's dreams run again in the interpreter, every 20 updates: {audit_counts['train']} audits of "
          f"{', '.join(map(str, audit_counts['train_dreams_each']))} dreams each (rows every 200). Exact: share of live "
          "dream steps whose grid is exact. So far, at the last step: share of dreams still live at step 15 whose grids "
          "were exact at every step. Successes real: share of dreamed successes that are real. Missed: share of real "
          "successes, while the dream was live, that it did not predict. One-colour real: the same for one-colour "
          "endings. Returns: undiscounted, each over its own live steps.", "",
          "| update | exact | so far, last step | successes real | missed | one-colour real | dream return | real return | difference | mean abs difference |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in train_rows:
        L.append(f"| {r['update']} | {fmt(r['exact_all_steps'])} | {fmt(r['exact_so_far_last'])} | "
                 f"{fmt(r['dream_success_real'])} | {fmt(r['real_success_missed'])} | {fmt(r['dream_one_colour_real'])} | "
                 f"{r['return_dream']:.2f} | {r['return_real']:.2f} | {r['return_difference']:+.2f} | "
                 f"{r['return_difference_abs']:.2f} |")
    L += ["", "## The dream audit: validation dreams", "",
          "Dreams from the 750 quick-subset validation pairs (16 steps left, the sampling actor) at the start and at every "
          "evaluation point. The gate of consideration 3: the share of re-ARC dreams exact at every step so far should stay "
          f"at or above {GATE} up to step 15. Reported only.", "",
          "| update | exact | successes real | missed | return difference | re-ARC so far, step 15 | first step below the gate |",
          "|---|---|---|---|---|---|---|"]
    for r in audits_val:
        g = gate[r["update"]]
        last = next((x for x in reversed(g["exact_so_far_rearc"]) if x is not None), None)
        L.append(f"| {r['update']} | {fmt(r['exact_all_steps'])} | {fmt(r['dream_success_real'])} | "
                 f"{fmt(r['real_success_missed'])} | {r['return_difference']:+.2f} | {fmt(last)} | "
                 f"{g['first_step_below'] or 'none'} |")
    if audits_val:
        r = audits_val[-1]
        cats = [k.split("/", 1)[1] for k in r if k.startswith("exact_so_far/")]
        L += ["", f"By step, at update {r['update']}: live dreams, exact, exact so far (all and by category), and exact "
              "given exact at the step before, split by the step's triple (seen in training or held out).", "",
              "| step | live | exact | so far | " + " | ".join(f"so far, {c}" for c in cats)
              + " | given before, seen | given before, held out (n) |",
              "|---|---|---|---|" + "---|" * len(cats) + "---|---|"]
        for t in range(len(r["exact"])):
            L.append(f"| {t + 1} | {r['live'][t]} | {fmt(r['exact'][t])} | {fmt(r['exact_so_far'][t])} | "
                     + " | ".join(fmt(r[f'exact_so_far/{c}'][t]) for c in cats)
                     + f" | {fmt(r['exact_given_before_seen'][t])} | {fmt(r['exact_given_before_heldout'][t])} "
                       f"({r['n_given_before_heldout'][t]}) |")
    L += ["", "## Success over training", "",
          "Quick subset at the start and each tenth of the budget; the last row is the full set. Depth 1 / depth 2.", "",
          "| update | D3 |", "|---|---|"]
    for u, v in curve.items():
        L.append(f"| {u} | {fmt(v.get('all/1'))} / {fmt(v.get('all/2'))} |")
    L += ["", "## The drift of the returns", "",
          "From the log, as in D2b: reward per live dream step, λ-return from the start states, share of dreams that end, "
          "the critic's lowest value, the actor's entropy (nats), the actor's gradient norm, the share of real training "
          "episodes that ended in one colour.", "",
          "| update | reward/step | λ-return | ended | lowest value | entropy | actor gradient | real one-colour |",
          "|---|---|---|---|---|---|---|---|"]
    for r in drift:
        L.append(f"| {r['update']} | {r['dream_reward']:.1f} | {r['dream_return']:.1f} | {r['dream_ended']:.2f} | "
                 f"{r['value_min']:.1f} | {r['entropy']:.2f} | {r['grad_actor']:.2f} | {r['act_one_colour']:.2f} |")
    if seconds_per_update is not None:
        L += ["", f"Seconds per update between updates 10 and 20: {seconds_per_update:.2f}."]
    text = "\n".join(L) + "\n"
    (results / "d3.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
