#!/usr/bin/env python3
"""
Project what a full study costs from the spend a light run actually recorded.

Reads every ``*.eval.json`` under a folder (as written by run_variants.py),
groups them by variant (the ``__<variant>`` suffix of the file name, else the
model key), and reports the measured mean cost and tokens per paper. Then it
multiplies out to the planned design:

    projected = mean $/paper  x  papers  x  runs per paper  x  conditions

Only runs recorded after run accounting was added carry token counts; older
eval files are listed as "no accounting".

Usage:
  python scripts/estimate_cost.py -i results/light_run
  python scripts/estimate_cost.py -i results/light_run --papers 95 --runs 3 --conditions 2
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from disscheck.checkers.call_stats import price_for


def load_runs(folder: Path):
    runs = {}
    for f in sorted(folder.rglob("*.eval.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        info = data.get("run_info") or {}
        stem = f.name[: -len(".eval.json")]
        label = stem.split("__", 1)[1] if "__" in stem else (
            info.get("model_key") or data.get("model_used") or "?")
        runs.setdefault(label, []).append((f.name, info))
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser(description="Project full-study cost from a light run.")
    ap.add_argument("-i", "--input", required=True, help="Folder of .eval.json files.")
    ap.add_argument("--papers", type=int, default=95, help="Papers in the full study (default 95).")
    ap.add_argument("--runs", type=int, default=1, help="Repeat runs per paper (default 1).")
    ap.add_argument("--conditions", type=int, default=1,
                    help="Scoring conditions per run, e.g. 2 for cold + anchored (default 1).")
    args = ap.parse_args(argv)

    runs = load_runs(Path(args.input))
    if not runs:
        print(f"No .eval.json files under {args.input}")
        return 1

    mult = args.papers * args.runs * args.conditions
    print(f"Design: {args.papers} papers x {args.runs} run(s) x {args.conditions} "
          f"condition(s) = {mult} evaluations per variant\n")
    print(f"{'variant':<22} {'model id':<26} {'n':>3} {'$/paper':>9} {'sd':>7} "
          f"{'in tok':>10} {'out tok':>10} {'projected $':>12}")
    grand = 0.0
    notes = []
    for label, items in runs.items():
        costs, ins, outs, model_id, incomplete = [], [], [], "", 0
        for name, info in items:
            calls = info.get("calls")
            if not calls:
                continue
            model_id = info.get("model_id", model_id)
            ins.append(calls.get("input_tokens", 0))
            outs.append(calls.get("output_tokens", 0))
            if calls.get("cost_usd") is not None:
                costs.append(calls["cost_usd"])
            if not calls.get("complete", True):
                incomplete += 1
        if not ins:
            print(f"{label:<22} {'(no accounting)':<26} {len(items):>3}")
            continue
        mean_in, mean_out = statistics.mean(ins), statistics.mean(outs)
        if costs:
            mean_cost = statistics.mean(costs)
            sd = statistics.stdev(costs) if len(costs) > 1 else 0.0
            projected = mean_cost * mult
            grand += projected
            cost_cols = f"{mean_cost:9.2f} {sd:7.2f}"
            proj_col = f"{projected:12,.0f}"
        else:
            cost_cols, proj_col = f"{'n/a':>9} {'':>7}", f"{'no price':>12}"
            if price_for(model_id) is None:
                notes.append(f"{label}: no price on file for {model_id} -- add it to "
                             "PRICES_PER_MTOK in disscheck/checkers/call_stats.py")
        print(f"{label:<22} {model_id:<26} {len(ins):>3} {cost_cols} "
              f"{mean_in:10,.0f} {mean_out:10,.0f} {proj_col}")
        if incomplete:
            notes.append(f"{label}: {incomplete} of {len(ins)} measured run(s) were INCOMPLETE "
                         "(lost review passes) -- their cost understates a full run")
        if len(ins) < 3:
            notes.append(f"{label}: only {len(ins)} paper(s) measured -- paper length varies, "
                         "treat the projection as rough")
    print(f"\n{'total projected':<22} {'':<26} {'':>3} {'':>9} {'':>7} {'':>10} {'':>10} "
          f"{grand:12,.0f}")
    for n in notes:
        print(f"  note: {n}")
    print("\nList prices, no batch discount (the Batch APIs bill ~50% but this tool "
          "calls synchronously). Re-check vendor prices before budgeting.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
