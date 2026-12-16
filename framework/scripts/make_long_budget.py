#!/usr/bin/env python
"""Re-run a candidate's timeouts with a longer time limit, on task sets known to be solvable. No LLM calls.

    python scripts/make_long_budget.py --from test-v1-S1-lns2b,test-v1-R-lns2b --level target --time-limit 600 \\
        --sample 80 --name lns2-600-v1

Added <date> (ICAPS plan, stage 4): does LNS2 fail for lack of time? Its single-agent search almost never hit
the expansion cap (only S2's tuned 0.3M cap did), and many 120 s failures ended a few colliding pairs short, so a faster
search (SIPPS) would mainly buy time. For each source result: the timeouts of its `--level` group on task sets that some
run solved (any result named test-v1-<setting>-* or cert-test-v1-<setting>*, any planner; a validated plan), a seeded
random sample of at most `--sample` of them, re-run with `--time-limit`. Same set definitions (`only`), candidates and
parameters as the source.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))

from advevolve.eval.candidate import CODE_HASH  # noqa: E402


def solvable_ids(setting: str) -> set:
    ids = set()
    for d in sorted((FW / "runs" / "exp").glob(f"test-v1-{setting}-*")) + sorted((FW / "runs" / "exp").glob(f"cert-test-v1-{setting}*")):
        p = d / "results.json"
        if not p.exists():
            continue
        for sets in json.loads(p.read_text())["records"].values():
            for recs in sets.values():
                ids.update(i for i, r in recs.items() if r.get("status") == "solved" and r.get("valid"))
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", required=True, help="result name(s), comma-separated, one setting each")
    ap.add_argument("--name", required=True)
    ap.add_argument("--level", default="target")
    ap.add_argument("--time-limit", type=float, default=600.0)
    ap.add_argument("--sample", type=int, default=80, help="at most this many task sets per source")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sets, cands, groups, summary = {}, {}, [], []
    for src in a.src.split(","):
        res = json.loads((FW / "runs" / "exp" / src / "results.json").read_text())
        spec = json.loads((FW / "experiments" / f"{src}.json").read_text())
        for g in spec["groups"]:
            labs = [lab for lab in g["candidates"] if lab.split("|", 1)[0].endswith("-" + a.level)]
            if not labs:
                continue
            setting = labs[0].split("-", 1)[0]
            solv = solvable_ids(setting)
            pool = sorted((s, i) for lab in labs for s in g["sets"]
                          for i, r in res["records"].get(lab, {}).get(s, {}).items()
                          if r.get("status") == "timeout" and i in solv)
            pick = sorted(random.Random(f"{a.seed}-{src}").sample(pool, min(a.sample, len(pool))))
            names = []
            for s, i in pick:
                if s not in sets:
                    sets[s] = dict(spec["sets"][s], only=[])
                    names.append(s)
                sets[s]["only"].append(i)
            for lab in labs:
                cands[lab] = spec["candidates"][lab]
            groups.append(dict(g, sets=names, candidates=labs, time_limit=a.time_limit))
            summary.append(f"{src}: {len(pick)} of {len(pool)} timeouts on solvable sets")
    out = {"name": a.name, "code_hash": CODE_HASH, "kind": "long-budget", "source": a.src, "level": a.level,
           "time_limit": a.time_limit, "sample": a.sample, "seed": a.seed, "sets": sets, "candidates": cands,
           "groups": groups}
    path = FW / "experiments" / f"{a.name}.json"
    path.write_text(json.dumps(out, indent=1))
    jobs = sum(len(g["candidates"]) * sum(len(sets[s]["only"]) for s in g["sets"]) for g in groups)
    print("\n".join(summary))
    print(f"{path}: {jobs} jobs at {a.time_limit:.0f} s; code {CODE_HASH}")


if __name__ == "__main__":
    main()
