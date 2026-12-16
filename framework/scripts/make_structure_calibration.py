#!/usr/bin/env python
"""Phase 0 item 3 (plan_table_v1.md): calibrate each task structure's strength with baselines only. No Claude calls.

    python scripts/make_structure_calibration.py --name structcal-1 --settings S1,S2,S3,R --n 8

Per setting, at its target density (docs/metrics_reports/headroom_suite.json), on the training maps of the kept map
types: random tasks and each structure at a few strengths (band widths, adversary/tasks.py STRUCTURES_B), `--n` sets
per (map type, structure); the ports, PP, `pp_pibt` and the LaCAM port; 60 s. Rule: for each structure, the strongest
band at which baselines still certify about half the sets or more in every setting (report:
scripts/headroom_map.py-style table via --report).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402
from advevolve.adversary import map_suite  # noqa: E402
from advevolve.eval.compare import solved  # noqa: E402
from advevolve.settings import SETTINGS  # noqa: E402
from make_suite_sweep import PLANNERS  # noqa: E402
from run_recipe import balanced, density_of, headroom  # noqa: E402

STRENGTHS = ["random", "flow", "flow@0.5", "swap", "swap@0.5", "stations", "stations@0.4", "stations@0.6"]


def build(a) -> None:
    sets, cands, groups = {}, {}, []
    for sname in a.settings.split(","):
        st = SETTINGS[sname]
        hr = headroom(sname)
        n = density_of(hr)
        kept = [t for t in (map_suite.types_for("train", st.held_out_maps) if a.all_types else hr["kept"])
                if t not in st.held_out_maps and (not isinstance(n, dict) or t in n)]
        for struct in STRENGTHS:
            tag = f"{sname}-{'target' if isinstance(n, dict) else n}-{struct}"
            cs = balanced(st, n, kept, [struct], "train", a.n * len(kept), f"cal-{tag}")
            for s in cs.values():
                s["rng_seed"] += a.seed0
                s["structure_name"] = struct
            sets.update(cs)
            labs = {f"{tag}|{p}": M.candidate(fam, {}, params, setting=tag, role="baseline")
                    for p, (fam, params) in PLANNERS.items()}
            cands.update(labs)
            groups.append({"sets": list(cs), "candidates": list(labs), "time_limit": a.time_limit, "metric": "success",
                           "setting": tag})
    spec = {"name": a.name, "code_hash": M.CODE_HASH, "kind": "structure-calibration", "sets": sets, "candidates": cands,
            "groups": groups}
    out = FW / "experiments" / f"{a.name}.json"
    out.write_text(json.dumps(spec, indent=1))
    runs = sum(len(g["candidates"]) * sum(sets[s]["n"] for s in g["sets"]) for g in groups)
    print(f"{out}: {len(groups)} (setting, structure) cells, {sum(s['n'] for s in sets.values())} task sets, {runs} runs; "
          f"code {M.CODE_HASH}")


def report(a) -> None:
    rows = collections.OrderedDict()
    for p in a.results:
        res = json.loads(Path(p).read_text())
        for g in res["groups"]:
            ids = [i for s in g["sets"] for i in res["sets"][s]]
            recs = {lab: {k: v for s in g["sets"] for k, v in res["records"].get(lab, {}).get(s, {}).items()}
                    for lab in g["candidates"]}
            cert = sum(any(solved(r.get(i)) for r in recs.values()) for i in ids) / len(ids)
            best = max(sum(solved(r.get(i)) for i in ids) / len(ids) for lab, r in recs.items()
                       if not lab.endswith("pibt-port"))
            rows[g["setting"]] = (len(ids), cert, best)
    L = ["| setting-density-structure | sets | certified | best baseline |", "|---|---|---|---|"]
    L += [f"| {k} | {n} | {c:.0%} | {b:.0%} |" for k, (n, c, b) in rows.items()]
    print("\n".join(L))
    if a.out:
        Path(a.out).write_text("# Structure calibration (`scripts/make_structure_calibration.py`)\n\n" + "\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="")
    ap.add_argument("--settings", default="S1,S2,S3,R")
    ap.add_argument("--n", type=int, default=8, help="sets per (map type, structure)")
    ap.add_argument("--seed0", type=int, default=9_000)
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--all-types", action="store_true", help="every training map type, not only the kept ones")
    ap.add_argument("--report", nargs="*", dest="results", default=None)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    report(a) if a.results is not None else build(a)


if __name__ == "__main__":
    main()
