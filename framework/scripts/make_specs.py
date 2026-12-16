#!/usr/bin/env python
"""Write experiment specs for scripts/run_spec.py: evaluations only, no LLM calls, run on a server.

    python scripts/make_specs.py selection --out experiments/selection-night4.json
    python scripts/make_specs.py headroom --blocks pp,lns --out experiments/headroom-pp-lns.json
    python scripts/make_specs.py headroom --blocks lacam,pibt --out experiments/headroom-lacam-pibt.json

selection  Final-program selection on a validation split (protocol §5). For each run: its baseline, every
           round champion and the top programs by final pool fitness, on validation task sets (RNG seeds
           30000+) at the training fleet and one larger fleet, and on test task sets (seed 10000 at the
           training size, as in the test reports; 10001 at the larger) for reporting only. References
           (PP, MD-PIBT or time-only LaCAM) certify solvability. Report: scripts/select_final.py.
transfer   Programs evolved for one slot, run in another host's slot (same signature, e.g. pibt.generator ->
           lacam.generator): the host's default, every round champion of the given runs, and references, on
           fresh task sets (seed 50000+). Report: scripts/transfer_report.py.
headroom   How much a slot can matter at each level of the host's correction budget (protocol §7,
           "headroom"): per block, the host's default program, existing evolved programs (no new LLM
           calls) and an upper bound, at three budget levels, on fresh task sets (seeds 40000+).
           Report: scripts/headroom_report.py.

Programs come from the run directories (designer.json, coevo.json); the spec embeds their sources, so
the server needs nothing else. The spec records CODE_HASH: deploy this commit before launching.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zlib
from pathlib import Path

FRAMEWORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FRAMEWORK))

from advevolve.eval.candidate import CODE_HASH  # noqa: E402

RUNS = FRAMEWORK / "runs"
LAYOUT = "data/layouts/warehouse_32x32.json"      # the fixed warehouse of every task-mode run so far
MOTION = {"translate4": "m1", "forward_rotate": "m2", "forward_backward_rotate": "m2b"}
LARGER = {"4x2x2,2x3x3,8x1x1": "6x2x2,3x3x3,11x1x1",     # squares 14 -> 20 agents
          "4x2x2,2x3x2,8x1x1": "6x2x2,3x3x2,11x1x1",     # mixed 14 -> 20
          "6x2x2,3x3x2,11x1x1": "8x2x2,4x3x2,14x1x1"}    # mixed 20 -> 26
NIGHT4 = ["claude-pibt-generator-squares", "claude-pibt-generator-squares-r2", "claude-pibt-generator-squares-r3",
          "claude-pibt-generator-squares-long", "claude-pibt-generator-squares-long-r2",
          "claude-pibt-generator-model2b", "claude-pibt-generator-model2b-from-squares",
          "claude-pp-order-model2", "claude-pp-order-norestart-model2", "claude-lns-nbhd-model1",
          "claude-lacam-generator-model2b"]
REFS = {"pp": ("pp", {}), "mdpibt": ("mdpibt", {}), "lacam-time": ("lacam", {}), "pp_pibt": ("pp_pibt", {}),
        "pp_pibt-tuned": ("pp_pibt", {"attempts": 5, "first_share": 0.2, "max_expansions": 20000, "retry": 5})}   # tuned at mixed 120


def n_agents(fleet: str) -> int:
    return sum(int(part.split("x")[0]) for part in fleet.split(","))


def is_square(fleet: str) -> bool:
    return all(part.split("x")[1] == part.split("x")[2] for part in fleet.split(","))   # count x length x width


def set_name(prefix: str, motion: str, fleet: str) -> str:
    shape = "sq" if is_square(fleet) else "mix"
    return f"{prefix}-{MOTION[motion]}{shape}-{n_agents(fleet)}"


def task_set(motion: str, fleet: str, n: int, rng_seed: int, tag: str) -> dict:
    return {"layout": LAYOUT, "motion": motion, "fleet": fleet, "following": True, "n": n,
            "rng_seed": rng_seed, "tag": tag}


def load_run(name: str) -> dict:
    run = RUNS / name
    args = json.loads((run / "args.json").read_text())
    cfg = (Path(args["qdmapper_dir"]) / args["qdmapper_config"]).read_text()
    get = lambda key: re.search(rf"^WarehouseManager\.{key} = '?([\w./,-]+)", cfg, re.M).group(1)
    des = json.loads((run / "designer" / "designer.json").read_text())
    co = json.loads((run / "coevo.json").read_text())
    progs = {p["key"]: p for p in des["programs"]}
    seed = next(p["key"] for p in des["programs"] if p["operator"] == "seed")
    champs = []
    for h in co["history"]:
        if h["champion"] != seed and h["champion"] not in champs:
            champs.append(h["champion"])
    assert get("task_map_path").endswith("warehouse_32x32.json") and get("task_following") == "True"
    return {"name": name, "family": des["family"], "slot": des["slot"], "params": json.loads(args["params"]),
            "maps": [m for m in args.get("maps", "").split(",") if m],
            "time_limit": args["time_limit"], "motion": get("task_motion"), "fleet": get("task_fleet"),
            "progs": progs, "seed": seed, "champions": champs, "final": co["history"][-1]["champion"]}


def candidate(family: str, sources: dict, params: dict, **meta) -> dict:
    return {"family": family, "sources": sources, "params": params, "meta": meta}


def selection(args) -> dict:
    sets, cands, groups, runs = {}, {}, [], {}
    for name in args.runs.split(",") if args.runs else NIGHT4:
        r = load_run(name)
        fl = [r["fleet"]] + ([LARGER[r["fleet"]]] if r["fleet"] in LARGER else [])   # dense fleets: their own size only
        if r["maps"]:      # a multi-map run: validation and test sets spread over its own training maps, at its fleet
            val, test = [], []
            for m in r["maps"]:
                stem = Path(m).stem
                v, t = f"{set_name('val', r['motion'], r['fleet'])}-{stem}", f"{set_name('test', r['motion'], r['fleet'])}-{stem}"
                sets[v] = dict(task_set(r["motion"], r["fleet"], max(1, args.val_n // len(r["maps"])),
                                        30000 + zlib.crc32(v.encode()) % 10000, v), layout=m)
                sets[t] = dict(task_set(r["motion"], r["fleet"], max(1, args.test_n // len(r["maps"])),
                                        10000 + zlib.crc32(t.encode()) % 10000, t), layout=m)
                val.append(v)
                test.append(t)
            fl = []
        else:
            val = [set_name("val", r["motion"], f) for f in fl]
            test = [set_name("test", r["motion"], f) for f in fl]
        for k, f in enumerate(fl):
            sets[val[k]] = task_set(r["motion"], f, args.val_n, 30000 + zlib.crc32(val[k].encode()) % 10000, val[k])
            sets[test[k]] = task_set(r["motion"], f, args.test_n if k == 0 else args.test_n // 2,
                                     10000 + k, test[k])
        ok = [p for p in r["progs"].values() if p.get("status") == "ok" and p["key"] != r["seed"]]
        top = [p["key"] for p in sorted(ok, key=lambda p: -p.get("fitness", 0))[: args.top]]
        keys = [r["seed"]] + r["champions"] + [k for k in top if k not in r["champions"]]
        labels = []
        for k in keys:
            lab = f"{name}:{k[:8]}"
            role = "seed" if k == r["seed"] else "champion" if k in r["champions"] else "top"
            cands[lab] = candidate(r["family"], {r["slot"]: r["progs"][k]["source"]}, r["params"],
                                   run=name, key=k, role=role, final=(k == r["final"]))
            labels.append(lab)
        refs = ["pp"] + (["mdpibt"] if r["motion"] == "translate4" and is_square(r["fleet"]) else ["lacam-time"])
        if args.sel_refs:
            refs = args.sel_refs.split(",")
        for ref in refs:
            cands.setdefault(f"ref-{ref}", candidate(REFS[ref][0], {}, REFS[ref][1], role="ref"))
        groups.append({"sets": val + test, "candidates": labels + [f"ref-{x}" for x in refs],
                       "time_limit": r["time_limit"], "metric": "success", "run": name})
        runs[name] = {"family": r["family"], "slot": r["slot"], "params": r["params"], "val_sets": val,
                      "test_sets": test, "seed": r["seed"], "final": r["final"], "refs": [f"ref-{x}" for x in refs]}
    return {"name": args.name or "selection-night4", "code_hash": CODE_HASH, "kind": "selection",
            "sets": sets, "candidates": cands, "groups": groups, "runs": runs}


def _programs(run: str, which: str = "champions") -> list:
    r = load_run(run)
    keys = r["champions"] if which == "champions" else [r["final"]]
    return [(f"{run}:{k[:8]}", r["progs"][k]["source"]) for k in keys]


def headroom(args) -> dict:
    sets, cands, groups, blocks = {}, {}, [], {}

    def add(label, fam, sources, params, **meta):
        cands[label] = candidate(fam, sources, params, **meta)
        return label

    for block in args.blocks.split(","):
        if block == "pp":
            # Wall-clock limits are safety caps: the effort budget must bind first (protocol, "Budgets").
            motion, fleet, seed, tl = "forward_rotate", "4x2x2,2x3x2,8x1x1", 40000, 120.0
            knob, levels, slot = "max_attempts", [1, 10, 100], "pp.priority_order"
            progs = _programs("claude-pp-order-norestart-model2") + _programs("claude-pp-order-model2")
            labs = []
            for lv in levels:
                labs.append(add(f"pp:default@{lv}", "pp", {}, {knob: lv}, block=block, level=lv, role="default"))
                labs += [add(f"pp:{pl}@{lv}", "pp", {slot: src}, {knob: lv}, block=block, level=lv, role="evolved",
                             program=pl) for pl, src in progs]
            labs.append(add("pp:default@unlimited", "pp", {}, {knob: 0}, block=block, role="upper",
                            note="some order works: PP restarts until the time limit"))
            labs.append(add("ref-lacam-time", "lacam", {}, {}, role="ref"))
        elif block == "lns":
            motion, fleet, seed, tl = "translate4", "6x2x2,3x3x2,11x1x1", 41000, 300.0
            knob, levels, slot = "max_iterations", [10, 100, 1000], "lns.select_neighborhood"
            progs = _programs("claude-lns-nbhd-model1")
            labs = []
            for lv in levels:
                labs.append(add(f"lns:default@{lv}", "lns", {}, {knob: lv}, block=block, level=lv, role="default"))
                labs += [add(f"lns:{pl}@{lv}", "lns", {slot: src}, {knob: lv}, block=block, level=lv, role="evolved",
                             program=pl) for pl, src in progs]
                labs.append(add(f"lns:oracle4@{lv}", "lns", {}, {knob: lv, "oracle_k": 4}, block=block, level=lv,
                                role="upper", note="best of 4 neighbourhoods per iteration"))
        elif block in ("lacam", "pibt"):
            if block == "lacam":       # model 2 + backward: LaCAM's own champions and PIBT steps evolved there
                motion, fleet, seed, tl = "forward_backward_rotate", "4x2x2,2x3x2,8x1x1", 42000, 240.0
                lacam_progs = _programs("claude-lacam-generator-model2b")
                steps = (_programs("claude-pibt-generator-model2b-from-squares")
                         + _programs("claude-pibt-generator-model2b")
                         + _programs("claude-pibt-generator-squares-long", "final"))
                refs = ["pp", "lacam-time"]
            else:                      # squares, model 1: PIBT standalone vs inside LaCAM
                motion, fleet, seed, tl = "translate4", "4x2x2,2x3x3,8x1x1", 43000, 240.0
                lacam_progs = []
                steps = (_programs("claude-pibt-generator-squares-long", "final")
                         + _programs("claude-pibt-generator-squares-long-r2", "final")
                         + _programs("claude-pibt-generator-squares", "final")
                         + _programs("claude-pibt-generator-squares-r3", "final"))
                refs = ["pp", "mdpibt"]
            knob, levels = "max_generator_calls", [3000, 15000, 60000]
            labs = [add(f"{block}:pibt-default", "pibt", {}, {}, block=block, level="standalone", role="default",
                        host="pibt")]
            labs += [add(f"{block}:pibt+{pl}", "pibt", {"pibt.generator": src}, {}, block=block, level="standalone",
                         role="evolved", program=pl, host="pibt") for pl, src in steps]
            for lv in levels:
                labs.append(add(f"{block}:lacam-default@{lv}", "lacam", {}, {knob: lv}, block=block, level=lv,
                                role="default", host="lacam"))
                labs += [add(f"{block}:lacam+{pl}@{lv}", "lacam", {"lacam.generator": src}, {knob: lv}, block=block,
                             level=lv, role="evolved", program=pl, host="lacam")
                         for pl, src in lacam_progs + steps]
            for ref in refs:
                labs.append(add(f"ref-{ref}", REFS[ref][0], {}, REFS[ref][1], role="ref"))
        else:
            raise SystemExit(f"unknown block {block!r}")
        sname = set_name(f"headroom-{block}", motion, fleet)
        sets[sname] = task_set(motion, fleet, args.n, seed, sname)
        groups.append({"sets": [sname], "candidates": labs, "time_limit": tl, "metric": "success", "block": block})
        blocks[block] = {"set": sname, "knob": knob, "levels": levels}
    return {"name": args.name or f"headroom-{args.blocks.replace(',', '-')}", "code_hash": CODE_HASH,
            "kind": "headroom", "sets": sets, "candidates": cands, "groups": groups, "blocks": blocks}


def transfer(args) -> dict:
    motion, fleet = args.motion, args.fleet
    sname = set_name("transfer", motion, fleet)
    params = json.loads(args.params)
    family = args.into.split(".")[0]
    cands = {f"{family}:default": candidate(family, {}, params, role="default")}
    for run in args.runs.split(","):
        for pl, src in _programs(run):
            cands[f"{family}+{pl}"] = candidate(family, {args.into: src}, params, role="evolved", program=pl, run=run)
    for ref in args.refs.split(","):
        cands[f"ref-{ref}"] = candidate(REFS[ref][0], {}, REFS[ref][1], role="ref")
    return {"name": args.name or f"transfer-{family}", "code_hash": CODE_HASH, "kind": "transfer",
            "sets": {sname: task_set(motion, fleet, args.n, args.rng_seed, sname)}, "candidates": cands,
            "groups": [{"sets": [sname], "candidates": list(cands), "time_limit": args.time_limit, "metric": "success"}],
            "into": args.into, "params": params}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["selection", "headroom", "transfer"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--runs", default="", help="selection: comma-separated run names (default: night 4)")
    ap.add_argument("--top", type=int, default=5, help="selection: also the top programs by final pool fitness")
    ap.add_argument("--sel-refs", default="", help="selection: references instead of the defaults, e.g. pp")
    ap.add_argument("--val-n", type=int, default=100)
    ap.add_argument("--test-n", type=int, default=200)
    ap.add_argument("--blocks", default="pp,lns,lacam,pibt")
    ap.add_argument("--n", type=int, default=200, help="headroom, transfer: task sets per block")
    ap.add_argument("--into", default="lacam.generator", help="transfer: target slot")
    ap.add_argument("--params", default='{"max_generator_calls": 15000}', help="transfer: host params (JSON)")
    ap.add_argument("--motion", default="forward_backward_rotate", help="transfer")
    ap.add_argument("--fleet", default="4x2x2,2x3x2,8x1x1", help="transfer")
    ap.add_argument("--rng-seed", type=int, default=50000, help="transfer")
    ap.add_argument("--refs", default="pp,lacam-time", help="transfer")
    ap.add_argument("--time-limit", type=float, default=240.0, help="transfer: wall-clock cap (the budget must bind)")
    args = ap.parse_args()
    spec = {"selection": selection, "headroom": headroom, "transfer": transfer}[args.kind](args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=1))
    n_jobs = sum(len(g["candidates"]) * sum(spec["sets"][s]["n"] for s in g["sets"]) for g in spec["groups"])
    print(f"{out}: {len(spec['candidates'])} candidates, {len(spec['sets'])} task-set collections, "
          f"{len(spec['groups'])} groups, about {n_jobs} planner runs; code {CODE_HASH}")


if __name__ == "__main__":
    main()
