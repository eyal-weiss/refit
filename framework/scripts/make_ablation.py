#!/usr/bin/env python
"""Ablation of curriculum A's PIBT step (`41f59c62`, docs/analysis_currA_step.md): one part switched off per variant.
No LLM calls. Writes the variants to docs/programs/ablation/ and two evaluation specs (same test sets as the arm
evaluations: seed 10000 at 14 agents, 10001 at 20):

    python scripts/make_ablation.py --out-dir experiments
    -> experiments/ablation-pibt.json   model 2 + backward and forward-only, PIBT alone
       experiments/ablation-lacam.json  model 2 + backward, as LaCAM's generator (15k calls)

Variants (each edit must apply exactly once):
  full             the program unchanged
  no-corridor      the endgame corridor never switches on
  no-displacement  an agent with no complete path keeps its partial path; parked agents are never moved out of its way
  no-restarts      a full replan tries one priority order instead of 4-5
  no-escalation    no growth of search caps and budget once stalled; no faster or randomized full replans in long stalls
  no-sweep-model   the planner models a turn's sweep by the bounding box of start and end footprints
  no-planner       no reservation planner at all: PIBT pushing with visit penalties and the corridor
plus the program's stage-2 ancestor `463816e2` (forward-only stage, before parked-agent handling and the corridor).
With --extra it also writes, under the current code:
    experiments/baseline-random.json  the hand-written baseline `pp_pibt` (planners/pp_pibt.py: the ablation's core
                                      written by hand) with the full program and PP, on the same test sets
    experiments/ablation-adv.json     every variant, the baseline and PP on adversarial task sets from earlier runs'
                                      archives (model 2 + backward, 14 agents): "advown" = all elites of curriculum A's
                                      own stage-3 adversary (what its lineage was trained against); "advother" = 300
                                      elites of the 23 other model 2 + backward PIBT runs on which that run's program
                                      failed and PP succeeded
Report: scripts/ablation_report.py.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402

PROGS = FW.parent / "docs" / "programs"

EDITS = {
    "no-corridor": [("    cmode = stall > 20 and 0 < len(nongoal) <= max(2, n // 4)\n", "    cmode = False\n")],
    "no-displacement": [("        path, comp, _ = astar(i, poses[i], cap, unocc, budget, None)\n        if comp or budget[0] <= 0:\n",
                         "        path, comp, _ = astar(i, poses[i], cap, unocc, budget, None)\n        if True:\n")],
    "no-restarts": [("            attempts = 5 if stall > 40 else 4\n", "            attempts = 1\n")],
    "no-escalation": [("    stalled = stall > 30\n", "    stalled = False\n"),
                      ("        if stall > 60:\n            cool = 12\n", "        if False:\n            cool = 12\n"),
                      ("        if stall > 80 and t - lastfull[0] >= 40:\n", "        if False:\n")],
    "no-sweep-model": [("        if dh in (1, 3):\n", "        if False:\n")],
    "no-planner": [("    if MEM[\"ukey\"][0] != ukey:\n", "    if False:\n")],
}


def source(path: Path) -> str:
    """The program as evolved: the file minus its two-line provenance header."""
    lines = path.read_text().splitlines(keepends=True)
    assert lines[0].startswith("# Evolved") and lines[1].startswith("# Written by")
    return "".join(lines[2:])


def variants() -> dict:
    full = source(PROGS / "currA_model2b_41f59c62.py")
    out = {"full": full}
    for name, edits in EDITS.items():
        s = full
        for old, new in edits:
            assert s.count(old) == 1, f"{name}: edit does not apply exactly once: {old!r}"
            s = s.replace(old, new)
        out[name] = s
    out["ancestor-463816e2"] = source(PROGS / "currA_model2fwd_463816e2.py")
    return out


OTHER_RUNS = (["claude-curriculum-B-s3-model2b", "claude-curriculum-C-s3-model2b", "claude-curriculum-D-s3-model2b"]
              + [f"claude-curriculum-F{x}-s1-model2b" for x in "ABCD"] + [f"claude-direct-model2b-r25-{x}" for x in "ABCD"]
              + [f"claude-seeded-model2b-r15-{x}" for x in "ABCD"] + [f"claude-seeded-model2b-r15-{x}-cont" for x in "ABCD"]
              + ["claude-pibt-generator-model2b", "claude-pibt-generator-model2b-from-squares",
                 "claude-pibt-generator-model2b-long", "claude-pibt-generator-model2b-long-r2"])


def elites(run: str) -> dict:
    out = {}
    for f in sorted(glob.glob(str(FW / "runs" / run / "qdmapper" / "round_*" / "elites.json"))):
        for e in json.loads(Path(f).read_text())["elites"]:
            out.setdefault(e["instance"], e)
    return out


def adversarial_sets(n_other: int = 300, seed: int = 0) -> dict:
    own = elites("claude-curriculum-A-s3-model2b")
    other = {}
    for run in OTHER_RUNS:
        for k, e in elites(run).items():
            if k not in own and e["target_quality"] == 0 and max(e["reference_quality"]) > 0:
                other.setdefault(k, e)
    pick = sorted(other)
    random.Random(seed).shuffle(pick)
    load = lambda e: json.loads(Path(e["instance_path"]).read_text())
    return {"adv-own": [load(own[k]) for k in sorted(own)], "adv-other": [load(other[k]) for k in sorted(pick[:n_other])]}


def extra_specs(vs: dict, out_dir: Path) -> None:
    pp_pibt = M.candidate("pp_pibt", {}, {}, host="pibt", role="hand-written")
    pp = M.candidate("pp", {}, {}, host="ref", role="ref")
    fleets = ["4x2x2,2x3x2,8x1x1", M.LARGER["4x2x2,2x3x2,8x1x1"]]
    sets, groups, cands = {}, [], {}
    for motion in ("forward_backward_rotate", "forward_rotate"):
        tag = M.MOTION[motion] + "mix"
        names = []
        for j, f in enumerate(fleets):
            nm = M.set_name("test", motion, f)
            sets[nm] = M.task_set(motion, f, (200, 100)[j], 10000 + j, nm)
            names.append(nm)
        full = M.candidate("pibt", {"pibt.generator": vs["full"]}, {}, setting=tag, host="pibt", role="ablation", variant="full")
        labs = {f"{tag}|pibt|full": full, f"{tag}|pibt|hand-written": dict(pp_pibt, meta={**pp_pibt["meta"], "setting": tag}),
                f"{tag}|ref|pp": dict(pp, meta={**pp["meta"], "setting": tag})}
        cands.update(labs)
        groups.append({"sets": names, "candidates": list(labs), "time_limit": 240.0, "metric": "success", "setting": tag})
    write(out_dir / "baseline-random.json", {"name": "baseline-random", "code_hash": M.CODE_HASH, "kind": "ablation",
                                             "sets": sets, "candidates": cands, "groups": groups})
    adv = adversarial_sets()
    sets, groups, cands = {}, [], {}
    for name, insts in adv.items():
        tag = name.replace("-", "")
        sets[name] = {"instances": insts, "n": len(insts), "tag": name}
        labs = {f"{tag}|pibt|built-in": M.candidate("pibt", {}, {}, setting=tag, host="pibt", role="built-in")}
        for v, src in vs.items():
            labs[f"{tag}|pibt|{v}"] = M.candidate("pibt", {"pibt.generator": src}, {}, setting=tag, host="pibt",
                                                  role="ablation", variant=v)
        labs[f"{tag}|pibt|hand-written"] = dict(pp_pibt, meta={**pp_pibt["meta"], "setting": tag})
        labs[f"{tag}|ref|pp"] = dict(pp, meta={**pp["meta"], "setting": tag})
        cands.update(labs)
        groups.append({"sets": [name], "candidates": list(labs), "time_limit": 240.0, "metric": "success", "setting": tag})
    write(out_dir / "ablation-adv.json", {"name": "ablation-adv", "code_hash": M.CODE_HASH, "kind": "ablation",
                                          "sets": sets, "candidates": cands, "groups": groups})


def write(path: Path, spec: dict) -> None:
    path.write_text(json.dumps(spec, indent=1))
    n = sum(len(g["candidates"]) * sum(spec["sets"][s]["n"] for s in g["sets"]) for g in spec["groups"])
    print(f"{path}: {len(spec['candidates'])} candidates, {n} planner runs; code {M.CODE_HASH}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="experiments")
    ap.add_argument("--lacam-calls", type=int, default=15000)
    ap.add_argument("--extra", action="store_true", help="only the baseline and adversarial specs")
    args = ap.parse_args()
    vs = variants()
    if args.extra:
        extra_specs(vs, Path(args.out_dir))
        return
    vdir = PROGS / "ablation"
    vdir.mkdir(exist_ok=True)
    for name, src in vs.items():
        (vdir / f"{name}.py").write_text(f"# Ablation variant '{name}' of 41f59c62 (scripts/make_ablation.py).\n" + src)
    fleets = ["4x2x2,2x3x2,8x1x1", M.LARGER["4x2x2,2x3x2,8x1x1"]]
    lp = {"max_generator_calls": args.lacam_calls}
    specs = {}
    for host, motions in (("pibt", ["forward_backward_rotate", "forward_rotate"]), ("lacam", ["forward_backward_rotate"])):
        sets, groups, cands = {}, [], {}
        for motion in motions:
            tag = M.MOTION[motion] + "mix"
            names = []
            for j, f in enumerate(fleets):
                nm = M.set_name("test", motion, f)
                sets[nm] = M.task_set(motion, f, (200, 100)[j], 10000 + j, nm)
                names.append(nm)
            slot, params = ("pibt.generator", {}) if host == "pibt" else ("lacam.generator", lp)
            labs = [f"{tag}|{host}|built-in"]
            cands[labs[0]] = M.candidate(host, {}, params, setting=tag, host=host, role="built-in")
            for name, src in vs.items():
                lab = f"{tag}|{host}|{name}"
                cands[lab] = M.candidate(host, {slot: src}, params, setting=tag, host=host, role="ablation", variant=name)
                labs.append(lab)
            groups.append({"sets": names, "candidates": labs, "time_limit": 240.0, "metric": "success", "setting": tag})
        spec = {"name": f"ablation-{host}", "code_hash": M.CODE_HASH, "kind": "ablation", "sets": sets,
                "candidates": cands, "groups": groups}
        path = Path(args.out_dir) / f"ablation-{host}.json"
        path.write_text(json.dumps(spec, indent=1))
        specs[host] = path
        n = sum(len(g["candidates"]) * sum(sets[s]["n"] for s in g["sets"]) for g in groups)
        print(f"{path}: {len(cands)} candidates, {n} planner runs; code {M.CODE_HASH}")


if __name__ == "__main__":
    main()
