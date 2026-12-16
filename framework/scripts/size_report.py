#!/usr/bin/env python
"""Success per density factor and candidate for the 64x64 checks (scripts/make_size_eval.py). No LLM calls.

    python scripts/size_report.py runs/exp/size64-pilot-S1/results.json [...]

For test results (candidates out-<family>), it also compares the best output (most instances solved) with each
reference planner by an exact two-sided McNemar test on the paired outcomes (solved or not, same instances).
"""
import json
import math
import statistics
import sys
from collections import defaultdict

REFERENCES = ("pp", "pp_pibt-tuned", "lns2-tuned")


def mcnemar(a: set, b: set) -> float:
    """Exact two-sided McNemar p-value: a binomial test with p = 1/2 on the instances only one of the two solved."""
    n01, n10 = len(a - b), len(b - a)
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def solved(r):
    return r is not None and r.get("status") == "solved" and bool(r.get("valid"))


def main(paths):
    for path in paths:
        res = json.load(open(path))
        for g in res["groups"]:
            ids = [i for s in g["sets"] for i in res["sets"][s]]
            row = {}
            union = set()
            for lab in g["candidates"]:
                rec = {}
                for s in g["sets"]:
                    rec.update(res["records"].get(lab, {}).get(s, {}))
                ok = {i for i in ids if solved(rec.get(i))}
                union |= ok
                st = defaultdict(int)
                for i in ids:
                    st[(rec.get(i) or {}).get("status", "missing")] += 1
                rt = [rec[i]["runtime"] for i in ok if rec[i].get("runtime") is not None]
                row[lab.split("|", 1)[1]] = (len(ok), dict(st), statistics.median(rt) if rt else None, ok)
            ag = sorted({res["records"][g["candidates"][0]][s][i].get("n_agents") for s in g["sets"]
                         for i in res["sets"][s] if i in res["records"][g["candidates"][0]].get(s, {})} - {None})
            print(f"{g['setting']}: {len(ids)} instances, agents {ag[0] if ag else '?'}-{ag[-1] if ag else '?'}, "
                  f"solved by some candidate {len(union)}")
            for k, (n, st, med, _) in row.items():
                print(f"   {k:16s} {n:3d} ({100 * n / len(ids):3.0f}%)  {st}  median runtime when solved "
                      f"{med if med is None else round(med, 1)} s")
            outs = [k for k in row if k.startswith("out-")]
            if outs:
                best = max(outs, key=lambda k: row[k][0])
                cmp = ", ".join(f"{r} {row[r][0] - row[best][0]:+d} (p={mcnemar(row[best][3], row[r][3]):.2f})"
                                for r in REFERENCES if r in row)
                print(f"   best output {best}: {row[best][0]} solved; reference minus best output (instances), McNemar p: {cmp}")


if __name__ == "__main__":
    main(sys.argv[1:])
