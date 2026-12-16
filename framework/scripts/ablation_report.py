#!/usr/bin/env python
"""Report the ablation of curriculum A's step (scripts/make_ablation.py).

    python scripts/ablation_report.py runs/exp/ablation-pibt/results.json runs/exp/ablation-lacam/results.json \\
        --pp runs/exp/arms-m2b-fixed-seeded80-merged.json --pp runs/exp/arms-m2fwd-n1-pibt/results.json --out report.md

Per setting and host: task sets solved by each variant; against the full program, the discordant task sets (only the
variant – only the full program, exact McNemar) and the median sum-of-costs ratio on the sets both solve (Wilcoxon);
median runtime when solved. --pp adds PP's records on the same test sets from earlier evaluations (same seeds, same
240 s cap) as a reference row.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))

from advevolve.eval.compare import mcnemar, median_runtime, paired_cost, paired_suboptimality, solved, sub_cell  # noqa: E402

ORDER = ["full", "no-corridor", "no-displacement", "no-restarts", "no-escalation", "no-sweep-model", "no-planner",
         "ancestor-463816e2", "hand-written", "built-in"]
SETTING = {"m2bmix": "model 2 + backward", "m2mix": "model 2 forward-only",
           "advown": "adversarial task sets of curriculum A's own stage-3 adversary (model 2 + backward)",
           "advother": "adversarial task sets from 23 other runs' archives (model 2 + backward)"}


def fmt_p(p):
    return "–" if p is None or p != p else ("< 0.001" if p < 0.001 else f"{p:.2g}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--pp", action="append", default=[], help="results.json with a '<setting>|ref|pp' row on the same sets")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    R, ids = {}, {}
    for path in args.results:
        res = json.loads(Path(path).read_text())
        for g in res["groups"]:
            tag = g["setting"]
            ids[tag] = [i for s in g["sets"] for i in res["sets"][s]]
            for lab in g["candidates"]:
                R[lab] = {k: v for s in g["sets"] for k, v in res["records"].get(lab, {}).get(s, {}).items()}
    for path in args.pp:
        res = json.loads(Path(path).read_text())
        for lab, per in res["records"].items():
            if lab.endswith("|ref|pp") and lab.split("|")[0] in ids:
                recs = {k: v for s in per.values() for k, v in s.items()}
                if all(i in recs for i in ids[lab.split("|")[0]]):
                    R[lab] = recs
    lines = ["# Ablation of curriculum A's step (`41f59c62`)", "",
             "One part switched off per variant (`scripts/make_ablation.py`); the task sets named in each section (random test sets: "
             "seeds 10000/10001; adversarial ones: from earlier runs' archives), "
             "240 s cap, LaCAM at 15k generator calls. vs full: task sets only the variant solves – only the full program solves "
             "(exact McNemar p). Cost: median sum-of-costs ratio to the full program on the sets both solve (Wilcoxon p).", ""]
    for tag in ids:
        for host in ("pibt", "lacam"):
            labs = [f"{tag}|{host}|{v}" for v in ORDER if f"{tag}|{host}|{v}" in R]
            if not labs:
                continue
            I = ids[tag]
            full = R[f"{tag}|{host}|full"]
            rows = labs + ([f"{tag}|ref|pp"] if f"{tag}|ref|pp" in R else [])
            cert = sum(any(solved(R[l].get(i)) for l in rows) for i in I)
            title = f"## {SETTING.get(tag, tag)}, {'PIBT alone' if host == 'pibt' else 'as LaCAM generator'} ({len(I)} task sets)"
            lines += [title, "", "| variant | solved | vs full (only it – only full) | p | SoC vs full (median) | p | median runtime when solved (s) | SoC/LB, it (full) on the sets both solve |",
                      "|---|---|---|---|---|---|---|---|"]
            for lab in rows:
                name = lab.split("|")[-1]
                n = sum(solved(R[lab].get(i)) for i in I)
                if name == "full":
                    rt = median_runtime(R[lab], I)
                    own = [R[lab][i]["soc"] / R[lab][i]["lb"] for i in I if solved(R[lab].get(i)) and R[lab][i].get("lb")]
                    lines.append(f"| **full** | **{n}** | | | 1 | | {rt:.2f} | {sum(own) / len(own):.2f} (own sets) |")
                    continue
                m = mcnemar(R[lab], full, I)
                c = paired_cost(R[lab], full, I)
                rt = median_runtime(R[lab], I)
                cost = "–" if not c.get("n") else f"{c['median_ratio']:.2f}"
                label = {"pp": "PP (reference)", "hand-written": "hand-written baseline (`pp_pibt`)"}.get(name, name)
                lines.append(f"| {label} | {n} | {m['only_a']}–{m['only_b']} | {fmt_p(m['p'])} | "
                             f"{cost} | {fmt_p(c.get('p')) if c.get('n') else '–'} | {'–' if rt is None or rt != rt else f'{rt:.2f}'} | "
                             f"{sub_cell(paired_suboptimality(R[lab], full, I))} |")
            lines += ["", f"Solved by at least one row above: {cert}.", ""]
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
