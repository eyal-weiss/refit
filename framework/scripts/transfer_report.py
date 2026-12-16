#!/usr/bin/env python
"""Report a transfer spec (scripts/make_specs.py transfer): solved, gain over the host's default, McNemar,
and SoC vs the default, per transplanted program.

    python scripts/transfer_report.py runs/exp/<name>/results.json [--out report.md]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advevolve.eval.compare import cost_cell, mcnemar, paired_cost, solved  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    res = json.loads(Path(args.results).read_text())
    (sname, ids), = res["sets"].items()
    C = res["candidates"]
    R = {lab: res["records"][lab][sname] for lab in C}
    ns = {lab: sum(solved(R[lab].get(i)) for i in ids) for lab in C}
    cert = sum(any(solved(R[lab].get(i)) for lab in C) for i in ids)
    d = next(lab for lab in C if C[lab]["meta"]["role"] == "default")
    lines = [f"# Transfer: `{res['spec']}` (code `{res['code_hash']}`)", "",
             f"{sname}: {len(ids)} task sets, {cert} certified solvable. Host default solves {ns[d]}.", "",
             "| program | run | solved | gain | McNemar vs default | SoC vs default |", "|---|---|---|---|---|---|"]
    for lab in C:
        m = C[lab]["meta"]
        if m["role"] == "default":
            continue
        mc = mcnemar(R[lab], R[d], ids)
        lines.append(f"| `{lab.split(':')[-1] if m['role'] == 'evolved' else lab}` | {m.get('run', m['role'])} | {ns[lab]} | "
                     f"{ns[lab] - ns[d]:+d} | {mc['only_a']}–{mc['only_b']} (p = {mc['p']:.2g}) | "
                     f"{cost_cell(paired_cost(R[lab], R[d], ids))} |")
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
