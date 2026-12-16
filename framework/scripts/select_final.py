#!/usr/bin/env python
"""Choose each run's final program on the validation split, and report it on the test sets.

    python scripts/select_final.py runs/exp/selection-night4/results.json --out docs/result_selection.md

Input: results.json from scripts/run_spec.py on a spec from `scripts/make_specs.py selection`.

The rule (protocol §5, fixed before seeing results):
  1. coverage: the most validation task sets solved, over all validation fleet sizes;
  2. among the programs not significantly below that (paired McNemar vs the most-covering program,
     p >= 0.05), the lowest sum of costs: geometric mean SoC ratio vs that program on the sets both solve;
  3. a tie in cost (within 0.1%) goes to the lower median runtime.
Test sets are reported only; they play no part in the choice.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advevolve.eval.compare import cost_cell, mcnemar, median_runtime, paired_cost, solved  # noqa: E402


def choose(progs: list, recs: dict, ids: list) -> tuple:
    """(chosen label, best-coverage label, per-label stats) under the rule above."""
    cov = {p: sum(solved(recs[p].get(i)) for i in ids) for p in progs}
    best = max(progs, key=lambda p: cov[p])                      # first in order wins a tie (seed, then rounds)
    stats = {}
    for p in progs:
        m = mcnemar(recs[best], recs[p], ids)
        c = paired_cost(recs[p], recs[best], ids)
        stats[p] = {"solved": cov[p], "p_vs_best": m["p"] if p != best else 1.0, "cost": c,
                    "runtime": median_runtime(recs[p], ids)}
    group = [p for p in progs if stats[p]["solved"] == cov[best] or stats[p]["p_vs_best"] >= 0.05]
    key = lambda p: (round(stats[p]["cost"]["geomean_ratio"], 3) if stats[p]["cost"]["n"] else 9.0,
                     stats[p]["runtime"])
    return min(group, key=key), best, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    res = json.loads(Path(args.results).read_text())
    runs = res["spec_meta"]["runs"]
    lines = [f"# Final-program selection on a validation split (`{res['spec']}`, code `{res['code_hash']}`)", "",
             "Rule (protocol §5): most validation task sets solved; among programs not significantly below "
             "that (McNemar p ≥ 0.05), the lowest SoC (geometric mean ratio on sets both solve); then runtime. "
             "Test sets are reported only.", ""]
    summary = ["| run | pool's final champion | chosen on validation | test solved: pool final → chosen | "
               "test McNemar (chosen vs pool final) | test SoC, chosen vs pool final |", "|---|---|---|---|---|---|"]
    for run, meta in runs.items():
        progs = [lab for lab, c in res["candidates"].items() if c["meta"].get("run") == run]
        recs = {}
        for lab in progs + meta["refs"]:
            recs[lab] = {}
            for s in meta["val_sets"] + meta["test_sets"]:
                recs[lab].update(res["records"].get(lab, {}).get(s, {}))
        val = [i for s in meta["val_sets"] for i in res["sets"][s]]
        chosen, best, st = choose(progs, recs, val)
        final = next(p for p in progs if res["candidates"][p]["meta"].get("final"))
        seed = next(p for p in progs if res["candidates"][p]["meta"]["role"] == "seed")
        tests = {s: res["sets"][s] for s in meta["test_sets"]}
        cert = {s: [i for i in ids if any(solved(recs[p].get(i)) for p in progs + meta["refs"])] for s, ids in tests.items()}
        lines += [f"## `{run}`", "",
                  f"{meta['family']} / `{meta['slot']}`, params {meta['params'] or 'defaults'}. Validation: "
                  + ", ".join(f"{s} ({len(res['sets'][s])})" for s in meta["val_sets"]) + ". Test: "
                  + ", ".join(f"{s} ({len(ids)}, {len(cert[s])} certified)" for s, ids in tests.items()) + ".", "",
                  "| program | role | validation solved | McNemar p vs most-covering | SoC vs most-covering (validation) | "
                  "median runtime (s) | " + " | ".join(f"{s} solved" for s in tests) + " | test SoC vs baseline |",
                  "|---|---|---|---|---|---|" + "---|" * len(tests) + "---|"]
        test_ids = [i for ids in tests.values() for i in ids]
        for p in progs + meta["refs"]:
            role = res["candidates"][p]["meta"].get("role", "")
            mark = " **(chosen)**" if p == chosen else ""
            mark += " (pool final)" if p == final else ""
            if p in st:
                s = st[p]
                vcells = [f"{s['solved']}/{len(val)}", f"{s['p_vs_best']:.2g}", cost_cell(s["cost"]) if p != best else "1 (itself)",
                          f"{s['runtime']:.2f}"]
            else:
                vcells = ["", "", "", ""]
            tcells = [f"{sum(solved(recs[p].get(i)) for i in ids)}/{len(ids)}" for ids in tests.values()]
            tc = "" if p == seed else cost_cell(paired_cost(recs[p], recs[seed], test_ids))
            lines.append(f"| `{p.split(':')[-1]}`{mark} | {role} | " + " | ".join(vcells + tcells) + f" | {tc} |")
        m = mcnemar(recs[chosen], recs[final], test_ids)
        before = sum(solved(recs[final].get(i)) for i in test_ids)
        after = sum(solved(recs[chosen].get(i)) for i in test_ids)
        summary.append(f"| `{run}` | `{final.split(':')[-1]}` | `{chosen.split(':')[-1]}` | {before} → {after} of "
                       f"{len(test_ids)} | {m['only_a']}–{m['only_b']} (p = {m['p']:.2g}) | "
                       f"{cost_cell(paired_cost(recs[chosen], recs[final], test_ids)) if chosen != final else 'same'} |")
        lines.append("")
    text = "\n".join(lines[:4] + ["## Summary", ""] + summary + [""] + lines[4:]) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
