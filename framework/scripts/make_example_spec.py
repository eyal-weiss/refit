#!/usr/bin/env python3
"""A small spec cut from a full one, and a comparison of its results with published records. No LLM calls.

    python scripts/make_example_spec.py experiments/test-v1-S2-pibt.json --sets 8 --out runs/example-S2-pibt.json
    python scripts/run_spec.py runs/example-S2-pibt.json --out runs/exp/example-S2-pibt --workers 4
    python scripts/make_example_spec.py --compare runs/exp/example-S2-pibt/results.json \\
        ../data/v1/results/test-v1-S2-pibt.json.gz

The cut keeps one group of the spec (--group, default the first), that group's candidates, and --sets of its task
sets, spread evenly over the group's list and so over its map types. It drops the spec's code hash, so run_spec.py
runs it on any version of the code. The comparison counts, per candidate, the instances solved in the new results and
in the published ones, and the instances with the same outcome in both.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def cut(spec: dict, group: int = 0, n_sets: int = 8) -> dict:
    """One group of `spec` with `n_sets` of its task sets, evenly spread, and only what that group needs."""
    g = spec["groups"][group]
    names = g["sets"]
    if n_sets < 1:
        raise ValueError("--sets must be at least 1")
    k = min(n_sets, len(names))
    keep = [names[(i * len(names)) // k] for i in range(k)]
    out = {key: val for key, val in spec.items() if key not in ("sets", "candidates", "groups", "code_hash", "skipped")}
    out["name"] = f"example-{spec.get('name', 'spec')}"
    out["sets"] = {s: spec["sets"][s] for s in keep}
    out["candidates"] = {c: spec["candidates"][c] for c in g["candidates"]}
    out["groups"] = [dict(g, sets=keep)]
    return out


def load(path: str) -> dict:
    p = Path(path)
    return json.load(gzip.open(p, "rt") if p.suffix == ".gz" else open(p))


def compare(new: dict, ref: dict) -> list:
    """Rows (candidate, instances, solved in new, solved in ref, same outcome, not in ref)."""
    rows = []
    for cand, sets in new["records"].items():
        n = here = there = same = missing = 0
        for set_name, recs in sets.items():
            ref_recs = ref.get("records", {}).get(cand, {}).get(set_name, {})
            for iid, rec in recs.items():
                if iid not in ref_recs:
                    missing += 1
                    continue
                a, b = rec.get("status") == "solved", ref_recs[iid].get("status") == "solved"
                n += 1
                here += a
                there += b
                same += a == b
        rows.append((cand, n, here, there, same, missing))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("spec", nargs="?", help="the full spec to cut")
    ap.add_argument("--group", type=int, default=0, help="index of the group to keep (default 0)")
    ap.add_argument("--sets", type=int, default=8, help="number of task sets to keep (default 8)")
    ap.add_argument("--out", help="where to write the small spec")
    ap.add_argument("--compare", nargs=2, metavar=("NEW", "PUBLISHED"), help="two result files to compare")
    a = ap.parse_args()
    if a.compare:
        rows = compare(load(a.compare[0]), load(a.compare[1]))
        print(f"{'candidate':40s} {'instances':>9s} {'solved here':>11s} {'published':>9s} {'same outcome':>12s}")
        for cand, n, here, there, same, missing in rows:
            note = f"   ({missing} instances are not in the published file)" if missing else ""
            print(f"{cand:40s} {n:9d} {here:11d} {there:9d} {same:12d}{note}")
        return
    if not a.spec or not a.out:
        ap.error("give a spec and --out, or --compare NEW PUBLISHED")
    small = cut(load(a.spec), a.group, a.sets)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(small, indent=1))
    n = sum(s.get("n", len(s.get("instances", []))) for s in small["sets"].values())
    print(f"wrote {a.out}: {len(small['sets'])} task sets ({n} instances), {len(small['candidates'])} candidates, "
          f"time limit {small['groups'][0].get('time_limit')} s")


if __name__ == "__main__":
    main()
