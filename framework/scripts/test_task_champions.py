#!/usr/bin/env python
"""Test a task-mode co-evolution run (fixed layout, QD-MAPPER task adversary): baseline program vs
each round's champion, plus reference planners, on the run's held-out sets and on fresh task sets.

    python scripts/test_task_champions.py runs/<run> --fresh 200 --refs mdpibt,pp --remote host_b:32

Per set it reports, for every program and reference:
  solved                 validated solutions
  three groups           solved by anyone tested (certified solvable) / by no one (unknown),
                         with success over all and over the certified task sets (protocol §3)
  score                  mean per-instance score under the run's metric
  cost                   SoC / lower bound on the task sets every program solves; median runtime
and, champion vs baseline: McNemar on success, Wilcoxon on the per-instance score, the paired sum of
costs on the task sets both solve (median ratio, cheaper / costlier counts, Wilcoxon), and the
median effort ratio on task sets both solve (generator calls, PP attempts, or LNS sum of costs).
Fresh task sets are decoded from the run's task space with their own RNG stream (seed 10000 +
offset), so they are disjoint from the run's pools (checked).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scipy.stats import binomtest, wilcoxon  # noqa: E402

from advevolve.adversary.placement import Fleet  # noqa: E402
from advevolve.adversary.tasks import LargeAgentTaskSpace  # noqa: E402
from advevolve.core.instance import Semantics  # noqa: E402
from advevolve.eval.candidate import Candidate  # noqa: E402
from advevolve.eval.compare import cost_cell, median_runtime, paired_cost, soc_over_lb  # noqa: E402
from advevolve.eval.evaluator import Evaluator, quality  # noqa: E402
from advevolve.eval.remote import RemoteHost, RemotePool  # noqa: E402

REFS = {"pp": ("pp", None), "lns": ("lns", None), "mdpibt": ("mdpibt", None),
        "lacam": ("lacam", {"max_generator_calls": 15000}), "lacam-time": ("lacam", None),
        "la-cbsh2rtc": ("lamapf", {"solver": "cbsh2rtc"}),
        "mdpibt-tuned": ("mdpibt", {"window_size": 3, "max_replans": 1000, "max_steps_mult": 20}),
        "pibt": ("pibt", None)}   # the built-in PIBT step (for runs seeded with another program)


def effort(rec: dict):
    st = rec.get("stats") or {}
    for k in ("generator_calls", "effort"):
        if st.get(k):
            return st[k]
    return rec.get("soc")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--fresh", type=int, default=0, help="fresh random task sets")
    ap.add_argument("--fresh-offset", type=int, default=0)
    ap.add_argument("--refs", default="", help="reference planners, e.g. mdpibt,pp (keys of REFS)")
    ap.add_argument("--champions", default="all", help="all | final")
    ap.add_argument("--programs", default="", help="test these program keys (prefixes) instead of the champions")
    ap.add_argument("--remote", default="")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="test_report.md")
    ap.add_argument("--fleet", default="", help="fleet for the fresh sets (default: the run's), e.g. 6x2x2,3x3x3,11x1x1")
    ap.add_argument("--versus", default="", help="also compare every champion with this reference (paired)")
    args = ap.parse_args()
    run = Path(args.run_dir).resolve()
    co = json.loads((run / "coevo.json").read_text())
    des = json.loads((run / "designer" / "designer.json").read_text())
    rargs = json.loads((run / "args.json").read_text())
    params = json.loads(rargs.get("params", "{}"))
    metric, tl = rargs["metric"], rargs["time_limit"]
    pool = RemotePool(RemoteHost.parse(args.remote), log_dir=run / "remote-test") if args.remote else None
    if pool is not None:
        pool.start()
    ev = Evaluator(run / "store", n_workers=args.workers, time_limit=tl, metric=metric, pool=pool)

    progs = {p["key"]: p for p in des["programs"]}
    base = next(p for p in des["programs"] if p["operator"] == "seed")
    keys = []
    for h in co["history"]:
        if h["champion"] != base["key"] and h["champion"] not in keys:
            keys.append(h["champion"])
    if args.champions == "final" and keys:
        keys = keys[-1:]
    if args.programs:
        keys = [next(k for k in progs if k.startswith(pre)) for pre in args.programs.split(",")]
    champs = [progs[k] for k in keys]
    cands = {p["key"]: Candidate.make(des["family"], {des["slot"]: p["source"]}, params or None,
                                      label=p["key"][:8]) for p in [base] + champs}
    refs = {}
    for r in filter(None, args.refs.split(",")):
        fam, rp = REFS[r]
        refs[r] = Candidate.make(fam, params=rp, label=r)

    sets = [("run held-out (random)", co["heldout"])]
    sets += [(f"run held-out ({k})", v) for k, v in co.get("heldout_sets", {}).items()]
    if args.fresh:
        cfg_path = Path(rargs["qdmapper_dir"]) / rargs["qdmapper_config"]
        cfg = cfg_path.read_text()
        get = lambda key: re.search(rf"^WarehouseManager\.{key} = '([^']*)'", cfg, re.M).group(1)
        layout = json.loads((Path(rargs["qdmapper_dir"]) / get("task_map_path")).read_text())["layout"]
        follow = re.search(r"^WarehouseManager\.task_following = (\w+)", cfg, re.M)
        sem = Semantics(following=(follow is None or follow.group(1) == "True"))
        space = LargeAgentTaskSpace(np.array([[ch == "@" for ch in row] for row in layout]),
                                    Fleet.parse(args.fleet or get("task_fleet"), get("task_motion")), sem)
        rng = np.random.default_rng(10000 + args.fresh_offset)
        used = set(co["heldout"]) | set(des["pool"]) | {i for v in co.get("heldout_sets", {}).values() for i in v}
        fresh = []
        while len(fresh) < args.fresh:
            inst = space.decode(rng.uniform(0, 1, space.genotype_size), name=f"fresh-{args.fresh_offset}-{len(fresh)}")
            if inst is not None:
                iid = ev.add_instance(inst)
                if iid not in used and iid not in fresh:
                    fresh.append(iid)
        sets.append((f"fresh random task sets (seed {10000 + args.fresh_offset}, {space.n_agents} agents)", fresh))

    allc = list(cands.values()) + list(refs.values())
    recs = ev.evaluate(allc, sorted({i for _, ids in sets for i in ids}))
    ev.close()          # also closes the remote pool

    def rec(c, iid):
        return recs[(c.key, iid)][0]

    def solved(c, iid):
        r = rec(c, iid)
        return r["status"] == "solved" and bool(r.get("valid"))

    lines = [f"# Test report: `{run.name}`", "",
             f"Family `{des['family']}`, slot `{des['slot']}`; params {params or 'defaults'}; metric `{metric}`; "
             f"wall-clock limit {tl:g} s. References: {', '.join(refs) or 'none'}.", ""]
    for title, ids in sets:
        cert = [i for i in ids if any(solved(c, i) for c in allc)]
        common = [i for i in ids if all(solved(c, i) for c in allc)]
        lines += [f"## {title}: {len(ids)} task sets", "",
                  f"Solved by at least one program or reference (certified solvable): {len(cert)}; "
                  f"by none (unknown): {len(ids) - len(cert)}.", "",
                  f"Cost: SoC / lower bound on the {len(common)} task sets every program solves; SoC vs baseline "
                  "is the median ratio on the sets both solve (cheaper/costlier of n; Wilcoxon p).", "",
                  "| program | solved | solved / certified | mean score | only it solves (vs baseline) | "
                  "only baseline solves | McNemar p | Wilcoxon p (score) | median effort ratio (both solved) | "
                  "SoC / LB (all solve) | SoC vs baseline | median runtime solved (s) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        b = cands[base["key"]]
        bq = {i: quality(rec(b, i), metric) for i in ids}
        brecs = {i: rec(b, i) for i in ids}
        for name, c in [("baseline `" + base["key"][:8] + "`", b)] + \
                [(f"champion `{p['key'][:8]}` ({p['operator']})", cands[p["key"]]) for p in champs] + \
                [(f"reference {r}", c) for r, c in refs.items()]:
            ns = sum(solved(c, i) for i in ids)
            nc = sum(solved(c, i) for i in cert)
            q = {i: quality(rec(c, i), metric) for i in ids}
            row = [name, f"{ns}/{len(ids)}", f"{nc}/{len(cert)}" if cert else "–", f"{statistics.fmean(q.values()):.3f}"]
            crecs = {i: rec(c, i) for i in ids}
            tail = [f"{soc_over_lb(crecs, common):.3f}" if common else "–",
                    "" if c is b else cost_cell(paired_cost(crecs, brecs, ids)), f"{median_runtime(crecs, ids):.2f}"]
            if c is b:
                row += ["", "", "", "", ""]
            else:
                oc = sum(solved(c, i) and not solved(b, i) for i in ids)
                ob = sum(solved(b, i) and not solved(c, i) for i in ids)
                p_mc = binomtest(oc, oc + ob, 0.5).pvalue if oc + ob else 1.0
                diffs = [q[i] - bq[i] for i in ids if q[i] != bq[i]]
                try:
                    p_w = wilcoxon(diffs).pvalue if len(diffs) >= 6 else float("nan")
                except ValueError:
                    p_w = float("nan")
                ratios = [effort(rec(c, i)) / effort(rec(b, i)) for i in ids
                          if solved(c, i) and solved(b, i) and effort(rec(c, i)) and effort(rec(b, i))]
                med = statistics.median(ratios) if ratios else float("nan")
                row += [str(oc), str(ob), f"{p_mc:.3g}", f"{p_w:.3g}", f"{med:.2f}"]
            lines.append("| " + " | ".join(row + tail) + " |")
        if args.versus and args.versus in refs:
            v = refs[args.versus]
            vq = {i: quality(rec(v, i), metric) for i in ids}
            lines += ["", f"Champions vs reference {args.versus} (paired):", "",
                      "| champion | only champion solves | only reference solves | McNemar p | "
                      "score difference (mean) | Wilcoxon p (score) | SoC vs reference |", "|---|---|---|---|---|---|---|"]
            for pr in champs:
                c = cands[pr["key"]]
                oc = sum(solved(c, i) and not solved(v, i) for i in ids)
                ov = sum(solved(v, i) and not solved(c, i) for i in ids)
                p_mc = binomtest(oc, oc + ov, 0.5).pvalue if oc + ov else 1.0
                q = {i: quality(rec(c, i), metric) for i in ids}
                diffs = [q[i] - vq[i] for i in ids if q[i] != vq[i]]
                try:
                    p_w = wilcoxon(diffs).pvalue if len(diffs) >= 6 else float("nan")
                except ValueError:
                    p_w = float("nan")
                cc = paired_cost({i: rec(c, i) for i in ids}, {i: rec(v, i) for i in ids}, ids)
                lines.append(f"| `{pr['key'][:8]}` | {oc} | {ov} | {p_mc:.3g} | "
                             f"{statistics.fmean(q[i] - vq[i] for i in ids):+.3f} | {p_w:.3g} | {cost_cell(cc)} |")
        lines.append("")
    for p in champs:
        lines += [f"### Champion `{p['key'][:8]}`", "", p["idea"], ""]
    text = "\n".join(lines) + "\n"
    (run / args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
