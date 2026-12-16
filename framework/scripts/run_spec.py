#!/usr/bin/env python
"""Run an experiment spec with local workers: no LLM, no laptop. Meant to run on a lab server.

    python scripts/run_spec.py experiments/headroom.json --out <dir> --workers 32

A spec (JSON) names task sets, candidates and groups:

  "sets":       {name: {"layout": "data/layouts/warehouse_32x32.json", "motion": "forward_rotate",
                        "fleet": "4x2x2,2x3x2,8x1x1", "following": true, "n": 200, "rng_seed": 40000}}
  "candidates": {label: {"family": "pp", "sources": {slot: code}, "params": {...}}}
  "groups":     [{"sets": [...], "candidates": [...], "time_limit": 30, "metric": "success"}]
  "code_hash":  CODE_HASH the spec was made for (checked unless --any-code)

Task sets are decoded from the task space with their own RNG stream (rng_seed), as in
scripts/test_task_champions.py, or given explicitly: {"instances": [<instance JSON>, ...]}.
Groups are evaluated in chunks of about 20 jobs per worker; each chunk's
results go to <out>/store (SQLite), so a rerun resumes from the last finished chunk. After every group,
<out>/results.json holds per candidate, set and task set a compact record (status, valid, soc, lb,
makespan, runtime, effort). <out>/progress.json says how far it got.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

FRAMEWORK = Path(__file__).resolve().parents[1]
# LA-MAPF runs through the resident-memory cap wrapper; set ADVEVOLVE_LAMAPF to override.
os.environ.setdefault("ADVEVOLVE_LAMAPF", str(FRAMEWORK / "scripts" / "lamapf_rss_cap.py"))
sys.path.insert(0, str(FRAMEWORK))

from advevolve.adversary.placement import Fleet  # noqa: E402
from advevolve.adversary.tasks import LargeAgentTaskSpace  # noqa: E402
from advevolve.core.instance import Instance, Semantics  # noqa: E402
from advevolve.eval.candidate import CODE_HASH, Candidate  # noqa: E402
from advevolve.eval.evaluator import Evaluator  # noqa: E402

STAT_KEYS = ("generator_calls", "attempts", "iterations", "final_soc", "initial_soc", "steps", "at_goal",
             "levels", "largest_level", "reason")


def compact(rec: dict) -> dict:
    st = rec.get("stats") or {}
    out = {k: rec.get(k) for k in ("status", "valid", "soc", "lb", "makespan", "runtime", "cpu_time", "n_agents")}
    out.update({k: st[k] for k in STAT_KEYS if k in st})
    return out


def build_sets(ev: Evaluator, sets: dict) -> dict:
    ids = {}
    for name, s in sets.items():
        if "instances" in s:     # explicit task sets (e.g. adversarial ones from earlier runs), as instance JSON
            ids[name] = list(dict.fromkeys(ev.add_instance(Instance.from_dict(d)) for d in s["instances"]))
            continue
        layout = json.loads((FRAMEWORK / s["layout"]).read_text())["layout"]
        # well_formed / rotation_sweep come from the setting registry (advevolve/settings.py) in recipe-v1 specs;
        # older specs lack them and decode exactly as before.
        space = LargeAgentTaskSpace(np.array([[c == "@" for c in row] for row in layout]),
                                    Fleet.parse(s["fleet"], s["motion"]),
                                    Semantics(bool(s.get("following", True)), bool(s.get("rotation_sweep", True))),
                                    well_formed=bool(s.get("well_formed", False)))
        if s.get("structure"):            # structured task distributions (adversary/tasks.py StructuredTaskSpace)
            from advevolve.adversary.tasks import StructuredTaskSpace
            space = StructuredTaskSpace(space, s["structure"])
        rng = np.random.default_rng(int(s["rng_seed"]))
        out = []
        fails = 0
        while len(out) < int(s["n"]):
            inst = space.decode(rng.uniform(0, 1, space.genotype_size), name=f"{s.get('tag', name)}-{len(out)}")
            if inst is None:
                fails += 1
                if fails >= 500:      # the fleet cannot be placed here (e.g. a dense, structured cell): stop, say so
                    print(f"WARNING {name}: placed {len(out)} of {s['n']} task sets; 500 placements failed in a row",
                          flush=True)
                    break
                continue
            fails = 0
            iid = ev.add_instance(inst)
            if iid not in out:
                out.append(iid)
        if s.get("only") is not None:       # a re-run of some of the set's task sets (e.g. the long-budget solvability check)
            keep = set(s["only"])
            out = [i for i in out if i in keep]
        ids[name] = out
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--any-code", action="store_true", help="run even if CODE_HASH differs from the spec's")
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if spec.get("code_hash") and spec["code_hash"] != CODE_HASH and not args.any_code:
        sys.exit(f"code hash {CODE_HASH} differs from the spec's {spec['code_hash']}: deploy that commit, or --any-code")
    cands = {lab: Candidate.make(c["family"], c.get("sources") or None, c.get("params") or None, label=lab)
             for lab, c in spec["candidates"].items()}
    groups = spec["groups"]
    extra = {k: v for k, v in spec.items() if k not in ("sets", "candidates", "groups")}
    t0 = time.time()
    ev0 = Evaluator(out / "store", n_workers=1)
    ids = build_sets(ev0, spec["sets"])
    ev0.close()
    results = {"spec": spec.get("name", Path(args.spec).stem), "code_hash": CODE_HASH, "sets": ids,
               "candidates": {lab: {"key": c.key, "family": c.family, "params": c.params_dict(),
                                    "meta": spec["candidates"][lab].get("meta", {})} for lab, c in cands.items()},
               "groups": groups, "spec_meta": extra, "records": {}}
    total = sum(len(g["candidates"]) * len({i for s in g["sets"] for i in ids[s]}) for g in groups)
    done = 0
    for g, grp in enumerate(groups):
        ev = Evaluator(out / "store", n_workers=args.workers, time_limit=float(grp.get("time_limit", 30)),
                       metric=grp.get("metric", "success"))
        gids = sorted({i for s in grp["sets"] for i in ids[s]})
        gc = [cands[lab] for lab in grp["candidates"]]
        step = max(1, (20 * args.workers) // max(1, len(gids)))       # candidates per chunk
        recs = {}
        for k in range(0, len(gc), step):
            (out / "progress.json").write_text(json.dumps({"groups_done": g, "groups": len(groups),
                                                           "jobs_done": done, "jobs": total,
                                                           "elapsed_s": round(time.time() - t0)}))
            recs.update(ev.evaluate(gc[k:k + step], gids))
            done += len(gc[k:k + step]) * len(gids)
        ev.close()
        for lab in grp["candidates"]:
            per = results["records"].setdefault(lab, {})
            for s in grp["sets"]:
                per[s] = {i: compact(recs[(cands[lab].key, i)][0]) for i in ids[s]}
        (out / "results.json").write_text(json.dumps(results))
        print(f"[{time.strftime('%H:%M:%S')}] group {g + 1}/{len(groups)} done: {len(gc)} candidates x "
              f"{len(gids)} task sets", flush=True)
    (out / "progress.json").write_text(json.dumps({"groups_done": len(groups), "groups": len(groups),
                                                   "jobs_done": done, "jobs": total,
                                                   "elapsed_s": round(time.time() - t0), "finished": True}))


if __name__ == "__main__":
    main()
