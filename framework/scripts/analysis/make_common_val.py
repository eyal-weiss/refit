#!/usr/bin/env python
"""Common validation sets per cell: each run of a cell was validated on its own 50
sets, so picking the tool's output among runs compared counts on different sets. This spec tests every run's chosen
program (frozen v1 rule) and most-covering program on one fresh set of 50 validation sets per cell (same distribution
as recipe selection: the cell's training map types and structures, on validation maps, at its training density; 60 s).
No Claude calls.

    python scripts/analysis/make_common_val.py --name valc-v1
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

FW = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402
from advevolve.adversary import map_suite  # noqa: E402
from advevolve.settings import SETTINGS  # noqa: E402
from run_recipe import RECIPE, balanced  # noqa: E402
from select_final import choose  # noqa: E402

RUN = re.compile(r"^(v1[^/]*)-r([123])$")


def picks(run: str):
    res = json.loads((FW / "runs" / "exp" / f"sel-{run}" / "results.json").read_text())
    meta = res["spec_meta"]["runs"][run]
    progs = [lab for lab, c in res["candidates"].items() if c["meta"].get("run") == run]
    recs = {lab: {} for lab in progs}
    for lab in progs:
        for s in meta["val_sets"]:
            recs[lab].update(res["records"].get(lab, {}).get(s, {}))
    val = [i for s in meta["val_sets"] for i in res["sets"][s]]
    chosen, best, _ = choose(progs, recs, val)
    return res["candidates"][chosen]["meta"]["key"], res["candidates"][best]["meta"]["key"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=RECIPE["selection"]["val_sets"])
    a = ap.parse_args()
    cells = defaultdict(list)
    for d in sorted((FW / "runs").iterdir()):
        m = RUN.match(d.name)
        if m and (FW / "runs" / "exp" / f"sel-{d.name}" / "results.json").exists():
            cells[m.group(1)].append(d.name)
    sets, cands, groups = {}, {}, []
    for cell, runs in sorted(cells.items()):
        args = json.loads((FW / "runs" / runs[0] / "args.json").read_text())
        st = SETTINGS[args["setting"]]
        n = json.loads(args["agents_by_type"]) if args.get("agents_by_type") else (
            float(args["coverage"]) if args.get("coverage") else int(args["agents"]))
        types = [t for t in args["suite_types"].split(",") if t] or map_suite.types_for("train", st.held_out_maps)
        cs = balanced(st, n, types, args["structures"].split(","), "val", a.n, f"valc-{cell}")
        sets.update(cs)
        labs = []
        for run in runs:
            des = json.loads((FW / "runs" / run / "designer" / "designer.json").read_text())
            progs = {p["key"]: p for p in des["programs"]}
            chosen, best = picks(run)
            for key, role in ((chosen, "chosen"), (best, "most-covering")):
                lab = f"{cell}|{run}:{key[:8]}"
                if lab in cands:
                    cands[lab]["meta"]["roles"].append(role)
                    continue
                c = M.candidate(des["family"], {des["slot"]: progs[key]["source"]}, json.loads(args["params"]),
                                run=run, key=key, role="program", setting=cell)
                c["meta"]["roles"] = [role]
                cands[lab] = c
                labs.append(lab)
        groups.append({"sets": list(cs), "candidates": labs, "time_limit": float(RECIPE["time_limit"]["select"]),
                       "metric": "success", "setting": cell})
    spec = {"name": a.name, "code_hash": M.CODE_HASH, "kind": "common-validation", "recipe": RECIPE["version"],
            "sets": sets, "candidates": cands, "groups": groups}
    out = FW / "experiments" / f"{a.name}.json"
    out.write_text(json.dumps(spec, indent=1))
    jobs = sum(len(g["candidates"]) * sum(sets[s]["n"] for s in g["sets"]) for g in groups)
    print(f"{out}: {len(groups)} cells, {len(cands)} programs, {sum(s['n'] for s in sets.values())} task sets, {jobs} "
          f"runs at {RECIPE['time_limit']['select']} s; code {M.CODE_HASH}")


if __name__ == "__main__":
    main()
