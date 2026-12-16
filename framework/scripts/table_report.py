#!/usr/bin/env python
"""The results table (docs/plan_table_v1.md §2) from recipe-v1 test results. No planner runs.

    python scripts/table_report.py --setting S1 --tests test-v1-S1-baselines,test-v1-S1-pibt,test-v1-S1-lacam \\
        --out docs/metrics_reports/table_v1_S1.md

Per density (target and one grid step either side): the certified share (no proven-unsolvable share: the well-formed
generator removes the rail-bound case). Without --cert a set is certified if some row solves it within the limit; with
--cert (the 600 s check of these sets, scripts/make_certification.py) it is certified if it is solvable by the recipe's
rule, and the header gives the three groups: solved within the limit, only with the long budget, never. Then for every
row (the port, each family's tool runs as mean and range, the baselines): share of certified sets solved; SoC/LB on the
sets that row and tuned `pp_pibt` both solve, as a ratio to `pp_pibt`'s; PAR runtime (CPU s, unsolved at 120 s, over
certified sets). The tool's cost per run: Claude calls, tokens (fresh, cached and cache-write input; output), API-
equivalent dollars, LLM hours, wall hours, evaluation CPU core-hours. A breakdown by map type and task structure follows.
"""
from __future__ import annotations

import argparse
import collections
import json
import sqlite3
import statistics
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

from advevolve.eval.compare import penalized_runtime, solved  # noqa: E402
from make_certification import long_solved  # noqa: E402

REF = "pp_pibt-tuned"


def load(names):
    """{(setting-density): {"sets": {set: spec set}, "ids": {set: [ids]}, "rec": {label: {id: record}}, "meta": {label: meta}}}"""
    cells = collections.defaultdict(lambda: {"sets": {}, "ids": {}, "rec": collections.defaultdict(dict), "meta": {}})
    for name in names:
        res = json.loads((FW / "runs" / "exp" / name / "results.json").read_text())
        spec = json.loads((FW / "experiments" / f"{name}.json").read_text())
        for g in res["groups"]:
            c = cells[g["setting"]]
            for s in g["sets"]:
                c["sets"][s] = spec["sets"][s]
                c["ids"][s] = res["sets"][s]
            for lab in g["candidates"]:
                short = lab.split("|", 1)[1]
                meta = spec["candidates"][lab]["meta"]
                # Check rows of variant cells (v1+transfer-.., v1+notoolbox-..) were labelled like the main rows by the
                # make_cov_row.py..10; give them their own label so they never merge
                if spec.get("kind") == "recipe-test-cov" and "+cov" not in short and short.startswith("v1"):
                    short = "v1+cov" + short[2:]
                    meta = dict(meta, run=short)
                c["meta"][short] = meta
                for s in g["sets"]:
                    c["rec"][short].update(res["records"].get(lab, {}).get(s, {}))
    return cells


def row_stats(c, lab, ids, cert):
    r, ref = c["rec"][lab], c["rec"].get(REF, {})
    both = [i for i in cert if solved(r.get(i)) and solved(ref.get(i)) and r[i].get("lb") and ref[i].get("lb")]
    ratio = (statistics.fmean(r[i]["soc"] / r[i]["lb"] for i in both) /
             statistics.fmean(ref[i]["soc"] / ref[i]["lb"] for i in both)) if both else float("nan")
    return {"solved": sum(solved(r.get(i)) for i in cert) / len(cert) if cert else float("nan"), "cost": ratio,
            "par": penalized_runtime(r, cert, 120.0, "cpu_time") if cert else float("nan")}


def run_cost(run: str) -> dict:
    rd = FW / "runs" / run
    out = collections.Counter()
    log = rd / "designer" / "llm_log.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            d = json.loads(line)
            out["calls"] += 1
            out["llm_s"] += d.get("seconds") or 0.0
            for k in ("input", "cache_read", "cache_write", "output"):
                out[k] += (d.get("usage") or {}).get(k, 0) or 0
            out["usd"] += (d.get("usage") or {}).get("cost_usd") or 0.0
    co = rd / "coevo.json"
    if co.exists():
        out["wall_s"] = sum(h["seconds"] for h in json.loads(co.read_text())["history"])
        out["rounds"] = len(json.loads(co.read_text())["history"])
    db = rd / "store" / "results.sqlite"
    if db.exists():
        con = sqlite3.connect(db)
        out["cpu_s"] = sum((json.loads(r).get("cpu_time") or 0.0) for (r,) in con.execute("select record from runs"))
    return out


def fmt(v, f="{:.0%}"):
    return "–" if v != v else f.format(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True)
    ap.add_argument("--tests", required=True, help="comma-separated test spec names (programs and baselines)")
    ap.add_argument("--cert", default="", help="600 s check run(s) of these test sets, comma-separated")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    cells = load(a.tests.split(","))
    long_ = long_solved(a.cert.split(",")) if a.cert else {}
    L = [f"# Results table, setting {a.setting} (recipe v1; `scripts/table_report.py`)", "",
         f"Solved: share of certified test sets ("
         + ("solvable: solved within the limit by some row, or by the strongest planners at 600 s" if a.cert else
            "solved within the limit by some row; no long-budget check given") +
         "). Cost: SoC/LB divided by tuned `pp_pibt`'s on the sets both solve. "
         f"PAR: CPU s, unsolved counted at 120 s, over certified sets. Tool rows: mean over runs [range].", ""]
    runs_seen = []
    order = {"low": 0, "target": 1, "high": 2}
    for key in sorted(cells, key=lambda k: order.get(k.split("-")[-1], 3 + float(k.split("-")[-1]) if k.split("-")[-1].replace(".", "").isdigit() else 9)):
        c = cells[key]
        ids = [i for s in c["ids"] for i in c["ids"][s]]
        short = [i for i in ids if any(solved(c["rec"][lab].get(i)) for lab in c["rec"])]
        cert = short + [i for i in ids if i in long_ and i not in set(short)]
        head = (f"solvable {len(cert) / len(ids):.0%} (within the limit {len(short) / len(ids):.0%}, only with 600 s "
                f"{(len(cert) - len(short)) / len(ids):.0%}, never {1 - len(cert) / len(ids):.0%})" if a.cert else
                f"certified {len(cert) / len(ids):.0%}")
        L += [f"## {key}: {len(ids)} task sets, {head}", "",
              "| row | solved | cost vs tuned `pp_pibt` | PAR (s) |", "|---|---|---|---|"]
        fams = collections.defaultdict(list)
        for lab, meta in c["meta"].items():
            if meta.get("role") == "program":
                parts = meta.get("run", lab).split("-")       # v1[+variant]-<setting>-<family>-r<k>
                fam = parts[2] + parts[0][2:] if len(parts) >= 4 else lab
                fams[fam].append(lab)
                runs_seen.append(meta.get("run", lab))
            else:
                st = row_stats(c, lab, ids, cert)
                L.append(f"| {lab} | {fmt(st['solved'])} | {fmt(st['cost'], '{:.2f}')} | {fmt(st['par'], '{:.0f}')} |")
        for fam, labs in sorted(fams.items()):
            sts = [row_stats(c, lab, ids, cert) for lab in labs]
            col = lambda k, f: (fmt(statistics.fmean(s[k] for s in sts), f) + " [" +
                                ", ".join(fmt(s[k], f) for s in sts) + "]")
            L.append(f"| tool: {fam} ({len(labs)} runs) | {col('solved', '{:.0%}')} | {col('cost', '{:.2f}')} | "
                     f"{col('par', '{:.0f}')} |")
        by = collections.defaultdict(list)
        for s, spec in c["sets"].items():
            by[spec["map_type"], spec.get("structure", "random")] += c["ids"][s]
        L += ["", "Certified share and best tool run's share by map type and structure:", "",
              "| map type | structure | sets | certified | " + " | ".join(sorted(c["meta"])) + " |",
              "|---|---|---|---|" + "---|" * len(c["meta"])]
        for (mt, st), ii in sorted(by.items()):
            ce = [i for i in ii if i in long_ or any(solved(c["rec"][lab].get(i)) for lab in c["rec"])]
            L.append(f"| {mt} | {st} | {len(ii)} | {len(ce) / len(ii):.0%} | " +
                     " | ".join(fmt(sum(solved(c['rec'][lab].get(i)) for i in ce) / len(ce)) if ce else "–"
                                for lab in sorted(c["meta"])) + " |")
        L.append("")
    L += ["## The tool's cost per run", "", "| run | rounds | Claude calls | input (fresh / cached / cache-write) tokens | "
          "output tokens | API-equivalent $ | LLM h | wall h | evaluation CPU core-h |", "|---|---|---|---|---|---|---|---|---|"]
    for run in sorted(r for r in set(runs_seen) if (FW / "runs" / r).exists()):    # +cov rows reuse their runs
        k = run_cost(run)
        L.append(f"| {run} | {k['rounds']} | {k['calls']} | {k['input']:,} / {k['cache_read']:,} / {k['cache_write']:,} | "
                 f"{k['output']:,} | {k['usd']:.2f} | {k['llm_s'] / 3600:.1f} | {k['wall_s'] / 3600:.1f} | "
                 f"{k['cpu_s'] / 3600:.0f} |")
    text = "\n".join(L)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
