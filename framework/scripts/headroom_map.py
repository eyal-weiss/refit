#!/usr/bin/env python
"""The headroom map (plan_table_v1.md, Phase 0 item 6 and the fixed rules of §5) from a suite sweep
(scripts/make_suite_sweep.py). No planner runs: reads results and applies the rules.

    python scripts/headroom_map.py runs/exp/suite-sweep-1/results.json [more results.json ...] --out docs/metrics_reports/headroom_suite.md

Per setting and density: the certified share (solved by any planner), each planner's share of certified sets, and per
map type the certified share. Then the rules (guidelines for recognising a regime, not strict cutoffs):
  target density  the largest density where the best baseline (PP, `pp_pibt`, the LaCAM port) solves 30-85% of ALL
                  task sets. (Corrected <date> from "of certified sets": with only baselines as certifiers, the best
                  baseline's share of certified sets stays near 100% at every density, so that version never fires.)
  map types kept  baselines certify 20-95% of the type's sets at the target density
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))

from advevolve.eval.compare import solved  # noqa: E402

BASELINES = ("pp", "pp_pibt", "lacam-port")
TARGET = (0.30, 0.85)
KEEP = (0.20, 0.95)


def load(paths):
    """{(setting, n): {"sets": {set: (map type, [ids])}, "rec": {planner: {id: record}}}} merged over files."""
    cells = collections.defaultdict(lambda: {"sets": {}, "rec": collections.defaultdict(dict)})
    for p in paths:
        res = json.loads(Path(p).read_text())
        spec = json.loads((FW / "experiments" / f"{res['spec']}.json").read_text())
        for g in res["groups"]:
            s0 = spec["sets"][g["sets"][0]]
            key = (s0["setting"], s0["coverage"] if "coverage" in s0 else int(s0["agents"]))
            for sname in g["sets"]:
                cells[key]["sets"][sname] = (spec["sets"][sname]["map_type"], res["sets"][sname])
            for lab in g["candidates"]:
                planner = lab.split("|")[1]
                for sname in g["sets"]:
                    cells[key]["rec"][planner].update(res["records"].get(lab, {}).get(sname, {}))
    return cells


def summarise(cell):
    ids = [i for _, (mt, ii) in cell["sets"].items() for i in ii]
    rec = cell["rec"]
    cert = [i for i in ids if any(solved(rec[p].get(i)) for p in rec)]
    share = {p: (sum(solved(rec[p].get(i)) for i in cert) / len(cert) if cert else 0.0) for p in rec}
    by_type = collections.defaultdict(list)
    for _, (mt, ii) in cell["sets"].items():
        by_type[mt] += ii
    types = {mt: sum(any(solved(rec[p].get(i)) for p in rec) for i in ii) / len(ii) for mt, ii in by_type.items()}
    best = max((share.get(p, 0.0) for p in BASELINES), default=0.0)
    best_abs = max((sum(solved(rec[p].get(i)) for i in ids) / len(ids) for p in BASELINES if p in rec), default=0.0)
    return {"n_sets": len(ids), "certified": len(cert) / len(ids) if ids else 0.0, "share": share, "best": best,
            "best_abs": best_abs, "types": types}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    cells = load(args.results)
    by_setting = collections.defaultdict(dict)
    for (s, n), c in cells.items():
        by_setting[s][n] = summarise(c)
    planners = ["pibt-port", "lacam-port", "pp", "pp_pibt"]
    L = ["# Headroom map on the well-formed generator and the map suite (`scripts/headroom_map.py`)", "",
         "Certified = solved by any planner (60 s). Planner columns: share of certified sets solved. "
         f"Target density: the largest density where the best baseline ({', '.join(BASELINES)}) solves "
         f"{TARGET[0]:.0%}-{TARGET[1]:.0%} of all task sets (last column). Map types kept: certified "
         f"{KEEP[0]:.0%}-{KEEP[1]:.0%} at the target.", ""]
    decisions = {}
    for s in sorted(by_setting):
        rows = by_setting[s]
        L += [f"## {s}", "", "| density (agents or coverage) | task sets | certified | " + " | ".join(planners) +
              " | best baseline, of certified | best baseline, of all |", "|---|---|---|" + "---|" * len(planners) + "---|---|"]
        for n in sorted(rows):
            r = rows[n]
            L.append(f"| {n} | {r['n_sets']} | {r['certified']:.0%} | " +
                     " | ".join(f"{r['share'].get(p, 0):.0%}" for p in planners) + f" | {r['best']:.0%} | {r['best_abs']:.0%} |")
        in_range = [n for n in sorted(rows) if TARGET[0] <= rows[n]["best_abs"] <= TARGET[1]]
        target = max(in_range) if in_range else None
        types = rows[target]["types"] if target else {}
        kept = sorted(t for t, v in types.items() if KEEP[0] <= v <= KEEP[1])
        dropped = sorted(t for t in types if t not in kept)
        decisions[s] = {"target": target, "kept": kept, "dropped": dropped, "types": types}
        L += ["", f"Target density: **{target if target else 'none in range (see table)'}**."]
        if target:
            L.append("Certified share per map type at the target: " +
                     ", ".join(f"{t} {v:.0%}" for t, v in sorted(types.items())) + ".")
            L.append(f"Kept: {', '.join(kept) or 'none'}; dropped: {', '.join(dropped) or 'none'}.")
        L.append("")
    text = "\n".join(L)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
        Path(args.out).with_suffix(".json").write_text(json.dumps(decisions, indent=1))


if __name__ == "__main__":
    main()
