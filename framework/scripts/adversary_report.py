#!/usr/bin/env python
"""Does the adversary help? Task adversary vs random pool.

    python scripts/adversary_report.py runs/exp/p4arms-random/results.json runs/exp/p4arms-adv-other/results.json \\
        runs/exp/p4arms-adv-own/results.json --out docs/metrics_reports/adversary.md

Inputs: scripts/make_arm_eval.py results (PIBT host); several files on the same test family are merged. Programs are labelled
<setting>|pibt|<replicate>:<arm>:<key8> with arms "adv", "random" and "start" (the replicate's starting program).
Per test family:
  - per run: task sets solved; SoC/LB on the sets it and PP both solve (PP's value in brackets); PAR runtime (CPU s,
    unsolved counted at the time limit) over the certified sets (solved by any listed program or reference);
  - per arm: the mean over its runs; adv − random as the difference of means, the per-replicate differences (both arms
    start from the same program in each replicate) and the exact two-sided permutation p (3 vs 3 runs: the smallest
    attainable p is 0.1).
In-run: rounds, Claude calls and the champion's quality on the run's 50 held-out random sets (runs/<run>/coevo.json).
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))

from advevolve.eval.compare import paired_suboptimality, penalized_runtime, solved  # noqa: E402

ARMS = ["adv", "random"]                 # --arms overrides; the first is compared with each of the others
CONTROL = "random"
FAMILY = {"m2bmix": "300 random test sets", "advother": "300 adversarial sets from 23 earlier runs (solved by PP)",
          "advown": "344 adversarial sets of curriculum A's stage-3 adversary", "m1sq": "random squares test sets",
          "advsquares": "adversarial squares sets from earlier runs (solved by PP)", "m1sq-scale": "26 and 40 squares agents"}
FRESH = {}                               # tag -> per-set list of the programs whose search found it (fresh_adversary.py)


def perm_p(a, b):
    pool, k = a + b, len(a)
    obs = abs(statistics.fmean(a) - statistics.fmean(b))
    hits = total = 0
    for idx in itertools.combinations(range(len(pool)), k):
        x = [pool[i] for i in idx]
        y = [pool[i] for i in range(len(pool)) if i not in idx]
        hits += abs(statistics.fmean(x) - statistics.fmean(y)) >= obs - 1e-12
        total += 1
    return hits / total


def family(path):
    res = json.loads(Path(path).read_text())
    tag = next(iter(res["spec_meta"]["settings"]))
    sets = res["spec_meta"]["settings"][tag]["sets"]
    ids = [i for s in sets for i in res["sets"][s]]
    R = {lab: {k: v for s in sets for k, v in res["records"].get(lab, {}).get(s, {}).items()} for lab in res["candidates"]}
    limit = float(res["groups"][0].get("time_limit", 240))
    spec_path = FW / "experiments" / f"{res.get('spec', '')}.json"
    if spec_path.exists():                           # fresh adversarial sets: which programs' searches found each
        src = json.loads(spec_path.read_text())["sets"][sets[0]].get("sources")
        if src:
            assert len(src) == len(ids), "fresh sets: sources and task sets differ"
            FRESH[tag] = dict(zip(ids, src))
    return tag, ids, R, limit


def table(tag, ids, R, limit):
    pp = R[f"{tag}|ref|pp"]
    cert = [i for i in ids if any(solved(r.get(i)) for r in R.values())]
    fresh = FRESH.get(tag)
    field = "cpu_time" if all(r.get(i, {}).get("cpu_time") is not None for r in R.values() for i in cert) else "runtime"
    rows = {}
    for lab, r in R.items():
        host, prog = lab.split("|")[1:3]
        if host == "ref":
            name, arm, key = prog, "ref", ""
        elif prog.count(":") == 2:
            name, arm, key = prog.split(":")
        else:
            name, arm, key = prog, "built-in", ""
        own = [i for i in ids if fresh and any(src.endswith(key) for src in fresh[i])] if key else []
        mine = [i for i in ids if i not in own]       # fresh sets: only those found against other programs
        sub = paired_suboptimality(r, pp, mine)
        rows[(arm, name)] = {"key": key, "solved": sum(solved(r.get(i)) for i in mine), "of": len(mine), "sub": sub["a"],
                             "sub_pp": sub["ref"], "par": penalized_runtime(r, [i for i in cert if i in mine], limit, field)
                             if cert else float("nan")}
    L = [f"## {FAMILY.get(tag, tag)} ({len(ids)} task sets, {len(cert)} certified; time limit {limit:g} s)", ""]
    if fresh:
        L += ["Fresh adversarial sets: each program is scored only on the sets found against the other programs "
              "(\"of\" = how many).", ""]
    L += ["| arm | run | program | solved | of | SoC/LB (PP) on sets both solve | PAR runtime, CPU s |",
          "|---|---|---|---|---|---|---|"]
    order = {a: k for k, a in enumerate(ARMS + ["start", "ref", "built-in"])}
    for (arm, name), v in sorted(rows.items(), key=lambda kv: (order.get(kv[0][0], 9), kv[0][1])):
        L.append(f"| {arm} | {name} | `{v['key']}` | {v['solved']} | {v['of']} | {v['sub']:.2f} ({v['sub_pp']:.2f}) | "
                 f"{v['par']:.1f} |")
    reps = sorted({n for (a, n) in rows if a in ARMS})
    L += ["", f"Each arm vs {CONTROL}: mean over runs (runs in replicate order {', '.join(reps)}), difference of means, "
          "per-replicate differences, exact two-sided permutation p.", "",
          "| measure | arm | mean (runs) | − " + CONTROL + " | per replicate | p |", "|---|---|---|---|---|---|"]
    out = {}
    for key, label, fmt in (("solved", "solved", "{:g}"), ("sub", "SoC/LB", "{:.2f}"), ("par", "PAR runtime (s)", "{:.1f}")):
        f = lambda v: fmt.format(v)
        y = [rows[(CONTROL, n)][key] for n in reps if (CONTROL, n) in rows]
        out[key] = {CONTROL: y}
        for arm in ARMS:
            x = [rows[(arm, n)][key] for n in reps if (arm, n) in rows]
            if not x:
                continue
            out[key][arm] = x
            if arm == CONTROL or not y:
                L.append(f"| {label} | {arm} | {f(statistics.fmean(x))} ({', '.join(map(f, x))}) | | | |")
                continue
            paired = [rows[(arm, n)][key] - rows[(CONTROL, n)][key] for n in reps if (arm, n) in rows and (CONTROL, n) in rows]
            L.append(f"| {label} | {arm} | {f(statistics.fmean(x))} ({', '.join(map(f, x))}) | "
                     f"{statistics.fmean(x) - statistics.fmean(y):+.3g} | {', '.join(f'{d:+.3g}' for d in paired)} | {perm_p(x, y):.2g} |")
    return L + [""], out


def inrun(pattern, reps):
    L = ["## In-run (each run's own 50 held-out random sets; success-and-cost score, higher is better)", "",
         "| run | rounds | Claude calls | start program | final champion | best round champion |", "|---|---|---|---|---|---|"]
    for arm in ARMS:
        for r in reps:
            run = pattern.format(arm=arm, rep=r)
            try:
                h = json.loads((FW / "runs" / run / "coevo.json").read_text())["history"]
            except (OSError, KeyError, ValueError):
                continue
            L.append(f"| {arm}-{r} | {len(h)} | {h[-1]['llm_calls']} | {h[-1]['baseline_heldout']:.3f} | {h[-1]['champion_heldout']:.3f} | "
                     f"{max(e['champion_heldout'] for e in h):.3f} |")
    return L + [""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--arms", default="adv,random", help="arms to report, in order")
    ap.add_argument("--control", default="random")
    ap.add_argument("--runs", default="claude-p4{arm}-model2b-r12-{rep}", help="run-name pattern for the in-run table")
    ap.add_argument("--reps", default="A,B,C")
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    global ARMS, CONTROL
    ARMS, CONTROL = args.arms.split(","), args.control
    L = [args.title or "# Does the adversary help? Task adversary vs random pool (`scripts/adversary_report.py`)", "",
         "Model 2 + backward, 12 rounds, memory allowed; in each replicate (A, B, C) both arms start from the same squares "
         "program. Each run's program chosen on validation; PIBT alone. 3 runs per arm: the smallest attainable "
         "permutation p is 0.1." if not args.title else "Each run's program chosen on validation; PIBT alone.", ""]
    fams = {}                               # one test family may come in several results files (evaluation parts)
    for p in args.results:
        tag, ids, R, limit = family(p)
        if tag in fams:
            assert fams[tag][0] == ids, f"{p}: different task sets for {tag}"
            fams[tag][1].update(R)
        else:
            fams[tag] = [ids, R, limit]
    summary = {}
    for tag, (ids, R, limit) in fams.items():
        lines, out = table(tag, ids, R, limit)
        L += lines
        summary[tag] = out
    L += inrun(args.runs, args.reps.split(","))
    text = "\n".join(L) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=1))
    print(text)


if __name__ == "__main__":
    main()
