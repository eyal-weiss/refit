#!/usr/bin/env python
"""Evaluation spec for arm comparisons: given programs, each run's final choice tagged with its arm, on one setting's
test sets (seed 10000 at 14 agents, 10001 at 20, as in the selection specs). No LLM calls.

    python scripts/make_arm_eval.py --motion forward_backward_rotate --name arms-m2b --out experiments/arms-m2b.json \\
        --program seeded:A:claude-seeded-model2b-r15-A:@sel --program fixed:FA:claude-curriculum-FA-s1-model2b:@sel ...

--program ARM:NAME:RUN:KEY, where KEY is a program-key prefix, @sel (the run's validation choice, from runs/exp/sel-RUN) or
@seed (the run's starting program, i.e. transfer without adaptation). Each program runs standalone (pibt) and as LaCAM's
generator (15k calls). Labels: <setting>|<host>|<NAME>:<ARM>:<key8>; report with scripts/arm_compare.py.

--test-sets adv-own|adv-other replaces the random test sets by adversarial ones from earlier runs' archives (model 2 +
backward, 14 agents; scripts/make_ablation.py: curriculum A's own stage-3 elites, or 300 elites of 23 other runs on
which that run's program failed and PP succeeded). None of them was in the pool of a run evaluated here.
--test-sets adv-squares: up to 300 elites of the seven earlier squares runs (model 1) on which the run's program failed
and PP succeeded. --test-sets scale: 100 task sets at 26 and 100 at 40 agents (the fleet scaled in its 4:2:8 ratio).
--test-n sets the random test sizes (default 200,100 at 14 and 20 agents; the first 200 of 400 are the same sets).
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402

RUNS = FW / "runs"


def resolve(run: str, key: str) -> dict:
    progs = json.loads((RUNS / run / "designer" / "designer.json").read_text())["programs"]
    if key == "@seed":
        return next(p for p in progs if p["operator"] == "seed")
    if key == "@sel":
        if not (RUNS / "exp" / f"sel-{run}" / "results.json").exists():
            raise SystemExit(f"no selection results for {run} (runs/exp/sel-{run})")
        from run_curriculum import select
        key = select(types.SimpleNamespace(remote="none:0"), run)["chosen"]
    return next(p for p in progs if p["key"].startswith(key))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", required=True)
    ap.add_argument("--fleet", default="4x2x2,2x3x2,8x1x1")
    ap.add_argument("--program", action="append", required=True)
    ap.add_argument("--refs", default="pp,lacam-time")
    ap.add_argument("--lacam-calls", type=int, default=15000)
    ap.add_argument("--hosts", default="pibt,lacam")
    ap.add_argument("--test-sets", default="random", choices=["random", "adv-own", "adv-other", "adv-squares", "scale"])
    ap.add_argument("--test-n", default="200,100", help="random test sets at the fleet and at the larger fleet")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tag = M.MOTION[args.motion] + ("sq" if M.is_square(args.fleet) else "mix")
    sets, names = {}, []
    if args.test_sets == "random":
        sizes = [int(x) for x in args.test_n.split(",")]
        for j, (f, n) in enumerate([(args.fleet, sizes[0]), (M.LARGER[args.fleet], sizes[1])]):
            nm = M.set_name("test", args.motion, f)
            sets[nm] = M.task_set(args.motion, f, n, 10000 + j, nm)
            names.append(nm)
    elif args.test_sets == "scale":
        big = args.fleet.split(",")[1].split("x")[1:]                   # the second kind's shape (3x2 or 3x3)
        for j, n in enumerate((26, 40)):
            a, b = round(4 * n / 14), round(2 * n / 14)
            f = f"{a}x2x2,{b}x{big[0]}x{big[1]},{n - a - b}x1x1"
            nm = M.set_name("test", args.motion, f)
            sets[nm] = M.task_set(args.motion, f, 100, 10002 + j, nm)
            names.append(nm)
        tag += "-scale"
    elif args.test_sets == "adv-squares":
        assert args.motion == "translate4" and args.fleet == "4x2x2,2x3x3,8x1x1", "adversarial squares sets: model 1 squares"
        import random as _random
        from make_ablation import elites
        found = {}
        for run in ("claude-pibt-generator-squares", "claude-pibt-generator-squares-r2", "claude-pibt-generator-squares-r3",
                    "claude-pibt-generator-squares-long", "claude-pibt-generator-squares-long-r2",
                    "claude-curriculum-C-s0-squares", "claude-curriculum-D-s0-squares"):
            for k, e in elites(run).items():
                if e["target_quality"] == 0 and max(e["reference_quality"]) > 0:
                    found.setdefault(k, e)
        pick = sorted(found)
        _random.Random(0).shuffle(pick)
        insts = [json.loads(Path(found[k]["instance_path"]).read_text()) for k in sorted(pick[:300])]
        tag = "advsquares"
        sets["adv-squares"] = {"instances": insts, "n": len(insts), "tag": "adv-squares"}
        names.append("adv-squares")
    else:
        assert args.motion == "forward_backward_rotate" and args.fleet == "4x2x2,2x3x2,8x1x1", "adversarial sets: m2b mix"
        from make_ablation import adversarial_sets
        insts = adversarial_sets()[args.test_sets]
        tag = args.test_sets.replace("-", "")
        sets[args.test_sets] = {"instances": insts, "n": len(insts), "tag": args.test_sets}
        names.append(args.test_sets)
    lp = {"max_generator_calls": args.lacam_calls}
    hosts = args.hosts.split(",")
    cands = {}
    if "pibt" in hosts:
        cands[f"{tag}|pibt|built-in"] = M.candidate("pibt", {}, {}, setting=tag, host="pibt", role="built-in")
    if "lacam" in hosts:
        cands[f"{tag}|lacam|built-in"] = M.candidate("lacam", {}, lp, setting=tag, host="lacam", role="built-in")
    for spec in args.program:
        arm, name, run, key = spec.split(":")
        p = resolve(run, key)
        prog = f"{name}:{arm}:{p['key'][:8]}"
        for host, slot, params in (("pibt", "pibt.generator", {}), ("lacam", "lacam.generator", lp)):
            if host in hosts:
                cands[f"{tag}|{host}|{prog}"] = M.candidate(host, {slot: p["source"]}, params, setting=tag, host=host,
                                                            role=arm, origin=run, program=p["key"][:8])
    for ref in filter(None, args.refs.split(",")):
        cands[f"{tag}|ref|{ref}"] = M.candidate(M.REFS[ref][0], {}, M.REFS[ref][1], setting=tag, host="ref", role="ref")
    spec = {"name": args.name, "code_hash": M.CODE_HASH, "kind": "arm-eval", "sets": sets, "candidates": cands,
            "groups": [{"sets": names, "candidates": list(cands), "time_limit": 240.0, "metric": "success", "setting": tag}],
            "settings": {tag: {"stage": 1, "label": args.motion, "sets": names}}, "curricula": []}
    Path(args.out).write_text(json.dumps(spec, indent=1))
    print(f"{args.out}: {len(cands)} candidates, about {len(cands) * sum(s['n'] for s in sets.values())} planner runs; code {M.CODE_HASH}")


if __name__ == "__main__":
    main()
