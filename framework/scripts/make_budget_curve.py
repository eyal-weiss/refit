#!/usr/bin/env python
"""Sensitivity check "budget curve" (plan_table_v1.md §8): each run's champion after 2, 4, 6, 8 and 10 rounds, tested
at the setting's target density on the recipe-v1 test sets (same set names and seeds as the table). Performance
against Claude calls, and whether 10 rounds is a reasonable stopping point. No Claude calls.

    python scripts/make_budget_curve.py --runs v1-S2-pibt-r1,v1-S2-pibt-r2,v1-S2-pibt-r3 --name curve-v1-S2-pibt

A champion that holds over several checkpoints is tested once; `checkpoints` in the spec maps (run, rounds) to its
candidate label and records the run's Claude calls up to that point.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402
from advevolve.settings import SETTINGS  # noqa: E402
from run_recipe import RECIPE, SKIPPED, headroom, test_densities, test_sets  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--rounds", default="2,4,6,8,10")
    a = ap.parse_args()
    cands, checkpoints, setting = {}, [], None
    for run in a.runs.split(","):
        args = json.loads((FW / "runs" / run / "args.json").read_text())
        setting = setting or args["setting"]
        if args["setting"] != setting:
            raise SystemExit("one setting per spec")
        des = json.loads((FW / "runs" / run / "designer" / "designer.json").read_text())
        progs = {p["key"]: p for p in des["programs"]}
        hist = json.loads((FW / "runs" / run / "coevo.json").read_text())["history"]
        for k in (int(x) for x in a.rounds.split(",")):
            if k > len(hist):
                continue
            calls = hist[k - 1].get("llm_calls", 0)          # cumulative in the run history
            key = hist[k - 1]["champion"]
            lab = f"{run}:{key[:8]}"
            if lab not in cands:
                cands[lab] = M.candidate(des["family"], {des["slot"]: progs[key]["source"]}, json.loads(args["params"]),
                                         run=run, key=key, role="program")
            checkpoints.append({"run": run, "rounds": k, "claude_calls": calls, "label": lab})
    st = SETTINGS[setting]
    dens = [d for d in test_densities(setting) if d[0] == "target"]
    T = RECIPE["test"]
    sets = test_sets(st, dens, headroom(setting)["kept"], T["structures"], T["per_combination"])
    labs = {f"{setting}-target|{lab}": dict(c, meta=dict(c["meta"], setting=f"{setting}-target")) for lab, c in cands.items()}
    spec = {"name": a.name, "code_hash": M.CODE_HASH, "kind": "budget-curve", "recipe": RECIPE["version"],
            "sets": sets, "candidates": labs, "checkpoints": checkpoints, "skipped": list(SKIPPED),
            "groups": [{"sets": list(sets), "candidates": list(labs), "time_limit": float(RECIPE["time_limit"]["test"]),
                        "metric": "success", "setting": f"{setting}-target"}]}
    out = FW / "experiments" / f"{a.name}.json"
    out.write_text(json.dumps(spec, indent=1))
    runs = len(labs) * sum(s["n"] for s in sets.values())
    print(f"{out}: {len(cands)} distinct champions for {len(checkpoints)} checkpoints, {sum(s['n'] for s in sets.values())} "
          f"task sets, {runs} planner runs; code {M.CODE_HASH}")


if __name__ == "__main__":
    main()
