#!/usr/bin/env python
"""Headroom of each slot at each level of the host's correction budget, and how much of it the
evolved programs capture.

    python scripts/headroom_report.py runs/exp/headroom-pp-lns/results.json --out docs/result_headroom.md

Input: results.json from scripts/run_spec.py on a spec from `scripts/make_specs.py headroom`.

  headroom = upper bound - default; gain = evolved - default; captured = gain / headroom.
Upper bounds (solved task sets): "certified" = solved by any program in the block, references included
(no slot program can solve more); for PP also "some order" = PP restarting until the time limit, a
practical estimate of what a perfect initial order could reach. For LNS (every task set solved) the
measure is SoC / lower bound on the sets all programs solve, and the upper bound is the oracle that
repairs the best of 4 neighbourhoods per iteration (an optimistic estimate, not a proof).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advevolve.eval.compare import cost_cell, mcnemar, paired_cost, soc_over_lb, solved  # noqa: E402


def pct(gain: float, room: float) -> str:
    return f"{100 * gain / room:.0f}%" if room > 0 else "–"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    res = json.loads(Path(args.results).read_text())
    C = res["candidates"]
    lines = [f"# Headroom by correction budget (`{res['spec']}`, code `{res['code_hash']}`)", "",
             "headroom = upper bound − default; gain = evolved − default; captured = gain / headroom. "
             "Counts are task sets solved.", ""]
    for block, bm in res["spec_meta"]["blocks"].items():
        ids = res["sets"][bm["set"]]
        labs = [lab for g in res["groups"] if g.get("block") == block for lab in g["candidates"]]
        R = {lab: res["records"][lab][bm["set"]] for lab in labs}
        ns = {lab: sum(solved(R[lab].get(i)) for i in ids) for lab in labs}
        cert = [i for i in ids if any(solved(R[lab].get(i)) for lab in labs)]
        lines += [f"## Block `{block}`: {bm['set']}, {len(ids)} task sets, {len(cert)} certified solvable", "",
                  f"Budget knob `{bm['knob']}`, levels {bm['levels']}.", ""]
        budgeted = [lab for lab in labs if C[lab]["meta"].get("role") != "ref" and C[lab]["meta"].get("level") != "standalone"
                    and C[lab]["params"].get(bm["knob"])]
        # Stopped by the clock, not the budget: runtime near the group's wall-clock cap. (Status alone does not
        # tell: LaCAM reports an exhausted call budget as "timeout", LNS returns its current solution as "solved".)
        cap = next(g["time_limit"] for g in res["groups"] if g.get("block") == block)
        n_wall = sum((R[lab][i].get("runtime") or 0) >= 0.9 * cap for lab in budgeted for i in ids)
        lines += [f"Wall-clock timeouts among budgeted runs: {n_wall} of {len(budgeted) * len(ids)} "
                  "(should be near 0: the effort budget, not the clock, must bind).", ""]
        refs = [lab for lab in labs if C[lab]["meta"].get("role") == "ref"]
        if refs:
            lines += ["References: " + ", ".join(f"{lab} {ns[lab]}" for lab in refs) + ".", ""]
        if block == "lns":
            common = [i for i in ids if all(solved(R[lab].get(i)) for lab in labs)]
            lines += [f"SoC / lower bound on the {len(common)} task sets all programs solve (lower is better). "
                      "The oracle is an optimistic estimate, not a bound: an evolved rule can exceed it.", "",
                      "| level | program | SoC / LB | gain vs default | oracle headroom | captured | SoC vs default |",
                      "|---|---|---|---|---|---|---|"]
            for lv in bm["levels"]:
                at = [lab for lab in labs if C[lab]["meta"].get("level") == lv]
                d = next(lab for lab in at if C[lab]["meta"]["role"] == "default")
                up = next(lab for lab in at if C[lab]["meta"]["role"] == "upper")
                dv, uv = soc_over_lb(R[d], common), soc_over_lb(R[up], common)
                for lab in [d, up] + [x for x in at if C[x]["meta"]["role"] == "evolved"]:
                    v = soc_over_lb(R[lab], common)
                    role = C[lab]["meta"]["role"]
                    lines.append(f"| {lv} | {role} `{C[lab]['meta'].get('program', lab).split(':')[-1]}` | {v:.4f} | "
                                 f"{dv - v:+.4f} | {dv - uv:+.4f} | {pct(dv - v, dv - uv) if role == 'evolved' else ''} | "
                                 f"{'' if lab == d else cost_cell(paired_cost(R[lab], R[d], ids))} |")
            lines.append("")
            continue
        some_order = next((lab for lab in labs if C[lab]["meta"].get("role") == "upper"), None)
        ub_txt = f"certified {len(cert)}" + (f"; some order (PP until the time limit) {ns[some_order]}" if some_order else "")
        lines += [f"Upper bounds: {ub_txt}.", "",
                  "| level | host | program | solved | gain | headroom (certified) | captured | "
                  + ("headroom (some order) | captured | " if some_order else "") + "McNemar vs default | SoC vs default |",
                  "|---|---|---|---|---|---|---|" + ("---|---|" if some_order else "") + "---|---|"]
        levels = (["standalone"] if any(C[lab]["meta"].get("level") == "standalone" for lab in labs) else []) + bm["levels"]
        for lv in levels:
            at = [lab for lab in labs if C[lab]["meta"].get("level") == lv]
            d = next(lab for lab in at if C[lab]["meta"]["role"] == "default")
            room = len(cert) - ns[d]
            room2 = ns[some_order] - ns[d] if some_order else None
            for lab in [d] + [x for x in at if C[x]["meta"]["role"] == "evolved"]:
                gain = ns[lab] - ns[d]
                ev = C[lab]["meta"]["role"] == "evolved"
                m = mcnemar(R[lab], R[d], ids)
                row = [str(lv), C[lab]["meta"].get("host", C[lab]["family"]),
                       f"`{C[lab]['meta'].get('program', 'default').split(':')[-1]}`" + ("" if ev else " (default)"),
                       str(ns[lab]), f"{gain:+d}" if ev else "", str(room), pct(gain, room) if ev else ""]
                if some_order:
                    row += [str(room2), pct(gain, room2) if ev else ""]
                row += [f"{m['only_a']}–{m['only_b']} (p = {m['p']:.2g})" if ev else "",
                        cost_cell(paired_cost(R[lab], R[d], ids)) if ev else ""]
                lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
