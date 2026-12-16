#!/usr/bin/env python
"""Common validation for a variant's cells on the SAME instances as the matching v1 cell's common validation (valc-v1),
so the variant's output is picked exactly as v1's was and on the same sets (analysis plan addendum, <date>; first used
for the independent-sampling cells v1+sampling-S2-pibt and v1+sampling-H-lacam). No Claude calls.

    python scripts/analysis/make_common_val_variant.py --cells v1+sampling-S2-pibt --name valc-sampling-S2
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))
sys.path.insert(0, str(FW / "scripts" / "analysis"))

import make_specs as M  # noqa: E402
from make_common_val import picks  # noqa: E402
from run_recipe import RECIPE  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True, help="comma-separated variant cells, e.g. v1+sampling-S2-pibt")
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default="valc-v1", help="the common-validation spec whose sets are reused")
    a = ap.parse_args()
    base = json.loads((FW / "experiments" / f"{a.base}.json").read_text())
    sets, cands, groups = {}, {}, []
    for cell in a.cells.split(","):
        v1cell = re.sub(r"^v1\+[a-z0-9]+-", "v1-", cell)              # v1+sampling-S2-pibt -> v1-S2-pibt
        g0 = next(g for g in base["groups"] if g["setting"] == v1cell)
        sets.update({s: base["sets"][s] for s in g0["sets"]})
        labs = []
        for r in (1, 2, 3):
            run = f"{cell}-r{r}"
            args = json.loads((FW / "runs" / run / "args.json").read_text())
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
        groups.append({"sets": list(g0["sets"]), "candidates": labs, "time_limit": float(RECIPE["time_limit"]["select"]),
                       "metric": "success", "setting": cell})
    spec = {"name": a.name, "code_hash": M.CODE_HASH, "kind": "common-validation", "recipe": RECIPE["version"],
            "base": a.base, "sets": sets, "candidates": cands, "groups": groups}
    out = FW / "experiments" / f"{a.name}.json"
    out.write_text(json.dumps(spec, indent=1))
    jobs = sum(len(g["candidates"]) * sum(sets[s]["n"] for s in g["sets"]) for g in groups)
    print(f"{out}: {len(groups)} cells, {len(cands)} programs, {jobs} runs; code {M.CODE_HASH}")


if __name__ == "__main__":
    main()
