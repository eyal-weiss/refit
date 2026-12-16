#!/usr/bin/env python
"""Fresh adversarial test sets against each final program, and a cross-test spec (docs/plan_next_experiments.md, E0.3).

    python scripts/fresh_adversary.py --name fresh-e1 --qdmapper-config config/tasks/advevolve_pibt_tasks_squares.gin \\
        --program random:1:claude-e1random-sq-r12-1:@sel --program early:1:claude-e1early-sq-r12-1:@sel ... \\
        --remote host_a:8 --parallel 4 --refs pp,mdpibt

For each program (ARM:NAME:RUN:KEY, as in make_arm_eval.py), one new QD-MAPPER search against it (the same seed for every
program, one no co-evolution round used), with PP as the reference. It keeps up to --n "certified hard" task sets: the
program fails them and PP solves them. The cross-test spec (experiments/<name>.json) runs every program, the references
and the built-in step on the union of all programs' sets; `sources` in the set records which program's search found each
one, so a program can be scored on the sets found against the others only (scripts/adversary_report.py --fresh).
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402
from advevolve.adversary.qdmapper import QDMapperTaskAdversary  # noqa: E402
from advevolve.eval.candidate import Candidate  # noqa: E402
from advevolve.eval.evaluator import Evaluator  # noqa: E402
from make_arm_eval import resolve  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--program", action="append", required=True)
    ap.add_argument("--qdmapper-dir", default=str(FW.parent / "qd-mapper"))
    ap.add_argument("--qdmapper-config", required=True)
    ap.add_argument("--evals", type=int, default=200)
    ap.add_argument("--seed", type=int, default=77_000)
    ap.add_argument("--n", type=int, default=40, help="certified hard task sets kept per program")
    ap.add_argument("--time-limit", type=float, default=30.0, help="the programs' limit in the search (as in training)")
    ap.add_argument("--metric", default="soc")
    ap.add_argument("--remote", required=True, help="host:workers for each search")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--refs", default="pp")
    ap.add_argument("--family", default="pibt")
    ap.add_argument("--slot", default="pibt.generator")
    ap.add_argument("--keep", default="certified", choices=["certified", "regret"],
                    help="certified: the program fails and PP solves; regret: the n highest-regret sets (the program's "
                         "solution scores below PP's, solved or not), for settings where programs fail almost nothing")
    ap.add_argument("--from-searches", action="store_true", help="reuse the saved searches (no new QD-MAPPER runs)")
    args = ap.parse_args()
    out = FW / "runs" / "exp" / args.name
    out.mkdir(parents=True, exist_ok=True)
    ev = Evaluator(out / "store", n_workers=1, time_limit=args.time_limit, metric=args.metric)
    progs = []
    for spec in args.program:
        arm, name, run, key = spec.split(":")
        p = resolve(run, key)
        progs.append((f"{name}:{arm}:{p['key'][:8]}", p["source"], run))

    def search(item):
        label, src, _ = item
        cand = Candidate.make(args.family, {args.slot: src}, {}, label=label)
        adv = QDMapperTaskAdversary(ev, args.qdmapper_dir, args.qdmapper_config, out / label.replace(":", "_"),
                                    evals_per_round=args.evals, remote=args.remote)
        sdir = out / label.replace(":", "_") / "search"
        if args.from_searches:
            from advevolve.core.instance import Instance
            found = [types.SimpleNamespace(iid=ev.add_instance(Instance.load(el["instance_path"])), objective=el["objective"],
                                           detail={"target_quality": el["target_quality"],
                                                   "reference_quality": el["reference_quality"]})
                     for el in json.loads((sdir / "elites.json").read_text())["elites"]]
        else:
            found = adv._search(cand, sdir, args.seed, args.evals)
        if args.keep == "certified":
            keep = [e for e in found if e.detail["target_quality"] == 0 and max(e.detail["reference_quality"]) > 0]
        else:
            keep = [e for e in found if e.objective > 0]
        hard = sorted(keep, key=lambda e: -e.objective)[: args.n]
        print(f"{label}: {len(found)} elites, {len(hard)} kept ({args.keep})", flush=True)
        return label, [e.iid for e in hard]

    with ThreadPoolExecutor(args.parallel) as pool:
        found = dict(pool.map(search, progs))
    insts, sources, seen = [], [], {}
    for label, iids in found.items():
        for iid in iids:
            if iid in seen:
                sources[seen[iid]].append(label)
                continue
            seen[iid] = len(insts)
            insts.append(ev.instances.get(iid).to_dict())
            sources.append([label])
    if not insts:
        print(f"no task sets kept ({args.keep}); no cross-test spec written")
        ev.close()
        return
    motion = insts[0]["agents"][0]["motion"]
    tag = args.name.replace("-", "")
    sets = {"fresh": {"instances": insts, "n": len(insts), "tag": args.name, "sources": sources}}
    cands = {f"{tag}|pibt|built-in": M.candidate(args.family, {}, {}, setting=tag, host="pibt", role="built-in")}
    for label, src, run in progs:
        name, arm, key8 = label.split(":")
        cands[f"{tag}|pibt|{label}"] = M.candidate(args.family, {args.slot: src}, {}, setting=tag, host="pibt", role=arm,
                                                   origin=run, program=key8)
    for ref in filter(None, args.refs.split(",")):
        cands[f"{tag}|ref|{ref}"] = M.candidate(M.REFS[ref][0], {}, M.REFS[ref][1], setting=tag, host="ref", role="ref")
    spec = {"name": args.name, "code_hash": M.CODE_HASH, "kind": "arm-eval", "sets": sets, "candidates": cands,
            "groups": [{"sets": ["fresh"], "candidates": list(cands), "time_limit": 240.0, "metric": "success", "setting": tag}],
            "settings": {tag: {"stage": 1, "label": motion, "sets": ["fresh"]}}, "curricula": []}
    path = FW / "experiments" / f"{args.name}.json"
    path.write_text(json.dumps(spec))
    print(f"{path}: {len(insts)} task sets from {len(found)} programs, {len(cands)} candidates; code {M.CODE_HASH}")
    ev.close()


if __name__ == "__main__":
    main()
