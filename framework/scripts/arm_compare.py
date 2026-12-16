#!/usr/bin/env python
"""Compare the curriculum and direct arms in the target setting, one number per run (protocol: compare the distribution
of final held-out results across independent runs, not single runs).

    python scripts/arm_compare.py runs/exp/curriculum-eval-m2b/results.json runs/exp/curriculum-eval-m2b-CD/results.json \\
        --out report.md

Inputs: evaluation results (make_curriculum_eval.py or make_arm_eval.py) on the same test sets. Per run: task sets
solved by its final program standalone and as LaCAM's generator, and its median sum of costs vs PP on the sets both
solve. Arms come from the program labels "<name>:<arm>:<key>" ("adapted" = curriculum); --arms limits and orders them.
Test: exact two-sided permutation test on the difference of arm means, for every pair of arms.
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advevolve.eval.compare import paired_cost, paired_suboptimality, solved  # noqa: E402


def perm_p(a: list, b: list) -> float:
    pool, k = a + b, len(a)
    obs = abs(statistics.fmean(a) - statistics.fmean(b))
    hits = total = 0
    for idx in itertools.combinations(range(len(pool)), k):
        x = [pool[i] for i in idx]
        y = [pool[i] for i in range(len(pool)) if i not in idx]
        total += 1
        hits += abs(statistics.fmean(x) - statistics.fmean(y)) >= obs - 1e-12
    return hits / total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--arms", default="", help="comma-separated arms to report, in order (default: all)")
    args = ap.parse_args()
    R, C, ids, tag = {}, {}, None, None
    for path in args.results:
        res = json.loads(Path(path).read_text())
        t = next(iter(res["spec_meta"]["settings"])) if len(res["spec_meta"]["settings"]) == 1 else \
            max(res["spec_meta"]["settings"], key=lambda k: res["spec_meta"]["settings"][k]["stage"])
        sets = res["spec_meta"]["settings"][t]["sets"]
        these = [i for s in sets for i in res["sets"][s]]
        assert ids is None or these == ids, "results must use the same test sets"
        ids, tag = these, t
        for lab, c in res["candidates"].items():
            if c["meta"].get("setting") != t or lab not in res["records"]:
                continue
            C[lab] = c
            R[lab] = {}
            for s in sets:
                R[lab].update(res["records"][lab][s])
    pp = f"{tag}|ref|pp"
    rows = {}
    for lab in C:
        host, prog = lab.split("|")[1], lab.split("|")[2]
        if host != "pibt" or prog.count(":") != 2:
            continue
        name, arm, _ = prog.split(":")
        arm = {"adapted": "curriculum"}.get(arm, arm)
        if arm.startswith("early-") or arm in ("transfer", "shortcut") or f"{tag}|lacam|{prog}" not in R:
            continue
        rows.setdefault(arm, [])
        alone = sum(solved(R[lab].get(i)) for i in ids)
        lac = sum(solved(R[f"{tag}|lacam|{prog}"].get(i)) for i in ids)
        cost = paired_cost(R[lab], R[pp], ids)["median_ratio"]
        sub = paired_suboptimality(R[lab], R[pp], ids)
        rows[arm].append({"run": name, "program": prog.split(":")[-1], "alone": alone, "lacam": lac, "cost": cost,
                          "sub": sub["a"], "sub_pp": sub["ref"]})
    n_pp = sum(solved(R[pp].get(i)) for i in ids)
    lines = [f"# Curriculum vs direct, {tag} ({len(ids)} test task sets; PP solves {n_pp})", "",
             "| arm | run | program | solved alone | solved in LaCAM | SoC vs PP (median) | SoC/LB, it (PP) on the sets both solve |",
             "|---|---|---|---|---|---|---|"]
    arms = [a for a in (args.arms.split(",") if args.arms else sorted(rows)) if a in rows]
    for arm in arms:
        for r in sorted(rows[arm], key=lambda r: r["run"]):
            lines.append(f"| {arm} | {r['run']} | `{r['program']}` | {r['alone']} | {r['lacam']} | {r['cost']:.2f} | "
                         f"{r['sub']:.2f} ({r['sub_pp']:.2f}) |")
    lines += ["", "| measure | " + " | ".join(f"{a} mean (runs)" for a in arms) + " |", "|---|" + "---|" * len(arms)]
    for key, label in (("alone", "solved alone"), ("lacam", "solved in LaCAM"), ("cost", "SoC vs PP"), ("sub", "SoC/LB")):
        cells = []
        for a in arms:
            v = [r[key] for r in sorted(rows[a], key=lambda r: r["run"])]
            cells.append(f"{statistics.fmean(v):.3g} ({', '.join(f'{x:.3g}' for x in v)})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "Pairwise exact permutation tests (difference of means, first − second):", "",
              "| pair | solved alone | solved in LaCAM | SoC vs PP | SoC/LB |", "|---|---|---|---|---|"]
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            cells = []
            for key in ("alone", "lacam", "cost", "sub"):
                x, y = [r[key] for r in rows[a]], [r[key] for r in rows[b]]
                cells.append(f"{statistics.fmean(x) - statistics.fmean(y):+.3g} (p = {perm_p(x, y):.2g})")
            lines.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
