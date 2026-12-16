#!/usr/bin/env python
"""Build a bank of certified-hard task sets from adversary searches. No LLM calls.

    # 1. candidates: every task set a search's target program failed, run by a portfolio at a long limit
    python scripts/hard_bank.py candidates --name bank120-cert --searches bank120-s0 bank120-s1 ... \\
        --program seed=claude-e1random-sq-r12-2:9c6d818e --program pilotA=claude-dens-m1mix100-r10-A:7aade8c3 ... \\
        --refs pp_pibt --time-limit 240
    scripts/server_spec.sh launch host_a experiments/bank120-cert.json 32 ; ... fetch ...
    # 2. the bank: certified (some planner other than the start program solves it) and hard (the start program fails
    #    it even at the long limit); split into training and test banks by the search that found each set
    python scripts/hard_bank.py build runs/exp/bank120-cert/results.json --start seed \\
        --train bank120-s0,bank120-s1,bank120-s4 --out experiments/bank120

Writes <out>-train.json and <out>-test.json (lists of instance JSON, for run_coevo --hard-bank and for tests).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402
from advevolve.eval.compare import solved  # noqa: E402
from headroom_gate import source  # noqa: E402


def cmd_candidates(args) -> None:
    insts, origin, seen = [], [], set()
    for name in args.searches:
        for f in sorted(glob.glob(str(FW / "runs" / "exp" / name / "*" / "search" / "elites.json"))):
            for e in json.loads(Path(f).read_text())["elites"]:
                if e["target_quality"] != 0:
                    continue
                d = json.loads(Path(e["instance_path"]).read_text())
                key = json.dumps(d["agents"], sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                insts.append(d)
                origin.append(name)
    tag = args.name.replace("-", "")
    cands = {f"{tag}|{lab}": M.candidate("pibt", {"pibt.generator": source(src)}, {}, setting=tag, role="portfolio")
             for lab, src in (p.split("=", 1) for p in args.program)}
    for ref in filter(None, args.refs.split(",")):
        cands[f"{tag}|{ref}"] = M.candidate(M.REFS[ref][0], {}, M.REFS[ref][1], setting=tag, role="ref")
    spec = {"name": args.name, "code_hash": M.CODE_HASH, "kind": "bank",
            "sets": {tag: {"instances": insts, "n": len(insts), "tag": tag, "origin": origin}}, "candidates": cands,
            "groups": [{"sets": [tag], "candidates": list(cands), "time_limit": args.time_limit, "metric": "success", "setting": tag}]}
    path = FW / "experiments" / f"{args.name}.json"
    path.write_text(json.dumps(spec))
    counts = {n: origin.count(n) for n in args.searches}
    print(f"{path}: {len(insts)} candidate task sets {counts}, {len(cands)} planners, {len(insts) * len(cands)} runs")


def cmd_build(args) -> None:
    res = json.loads(Path(args.results).read_text())
    spec = json.loads((FW / "experiments" / f"{res['spec']}.json").read_text())
    tag = next(iter(spec["sets"]))
    insts, origin = spec["sets"][tag]["instances"], spec["sets"][tag]["origin"]
    ids = res["sets"][tag]
    R = {lab.split("|")[1]: res["records"][lab][tag] for lab in res["candidates"]}
    train_from = set(args.train.split(","))
    out = {"train": [], "test": []}
    stats = {"candidates": len(ids), "certified": 0, "hard": 0}
    for iid, d, o in zip(ids, insts, origin):
        others = [lab for lab in R if lab != args.start]
        if not any(solved(R[lab].get(iid)) for lab in others):
            continue
        stats["certified"] += 1
        if solved(R[args.start].get(iid)):
            continue
        stats["hard"] += 1
        out["train" if o in train_from else "test"].append(d)
    for part, lst in out.items():
        Path(f"{args.out}-{part}.json").write_text(json.dumps(lst))
    solvers = {lab: sum(solved(R[lab].get(i)) for i in ids) for lab in R}
    print(json.dumps({**stats, "train": len(out["train"]), "test": len(out["test"]), "solved_by": solvers}))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--name", required=True)
    c.add_argument("--searches", nargs="+", required=True)
    c.add_argument("--program", action="append", required=True, help="LABEL=SOURCE (file or RUN:KEY); the start first")
    c.add_argument("--refs", default="pp_pibt")
    c.add_argument("--time-limit", type=float, default=240.0)
    b = sub.add_parser("build")
    b.add_argument("results")
    b.add_argument("--start", required=True, help="label of the start program (hard = it fails)")
    b.add_argument("--train", required=True, help="searches whose sets go to the training bank")
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    {"candidates": cmd_candidates, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
