#!/usr/bin/env python
"""Per-map-type target densities. No Claude calls.

    python scripts/make_pertype_sweep.py --name pertype-sweep-1 --coarse suite-sweep-1a,suite-sweep-1b --n 16
    python scripts/make_pertype_sweep.py --report pertype-sweep-1 --coarse suite-sweep-1a,suite-sweep-1b \\
        --out ../docs/metrics_reports/headroom_per_type_v1.md

Build: from the coarse suite sweep, each (setting, map type)'s curve of the best baseline's share of all sets
(PP, `pp_pibt`, LaCAM port; 60 s) against agents. Where the curve crosses the 30-85% band, five finer levels are
sampled across the bracket (the last coarse level at or above 30% and the next one); if it never falls below 30% on
the grid, levels are added above the grid; if it never reaches 30%, below. `--n` sets per level, on the type's training
maps (held-out types: validation maps). Report: coarse and fine sets pooled per level; target = the largest level whose
share is in the band, below the first level under it (a rebound after a drop is noise); test levels = the target and its sampled neighbours; decisions written as JSON for
scripts/run_recipe.py (`--out` .json next to the .md).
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
from make_suite_sweep import GRID, PLANNERS, placeable  # noqa: E402

BASELINES = ("pp", "pp_pibt", "lacam-port")
BAND = (0.30, 0.85)


def curves(names):
    """{(setting, map type): {agents: [records per set id for each planner]}} pooled over result files."""
    out = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(dict)))
    for name in names:
        res = json.loads((FW / "runs" / "exp" / name / "results.json").read_text())
        spec = json.loads((FW / "experiments" / f"{name}.json").read_text())
        for g in res["groups"]:
            for s in g["sets"]:
                ss = spec["sets"][s]
                cell = out[ss["setting"], ss["map_type"]][int(ss["agents"])]
                for lab in g["candidates"]:
                    p = lab.split("|", 1)[1]
                    for i in res["sets"][s]:
                        cell[p][i] = res["records"].get(lab, {}).get(s, {}).get(i)
    return out


def share(cell) -> tuple:
    ids = set().union(*(set(v) for v in cell.values()))
    best = max((sum(solved(cell[p].get(i)) for i in ids) / len(ids) for p in BASELINES if p in cell), default=0.0)
    return best, len(ids)


def levels_for(curve: dict, grid: list) -> list:
    pts = sorted((n, share(curve[n])[0]) for n in curve)
    above = [n for n, v in pts if v >= BAND[0]]
    if not above:                                   # never reaches 30%: go below the grid
        lo = grid[0]
        return sorted({max(4, round(lo * f)) for f in (0.2, 0.4, 0.6, 0.8)})
    a = max(above)
    nxt = [n for n in grid if n > a]
    if not nxt:                                     # still at or above 30% at the grid's top: go above it
        step = grid[-1] - grid[-2]
        return [a + step * k for k in (1, 2, 3, 4)]
    b = nxt[0]
    return sorted({round(a + (b - a) * k / 4) for k in range(5)} - {a, b}) + [a, b]


def build(a) -> None:
    cs = curves(a.coarse.split(","))
    sets, cands, groups, plan = {}, {}, [], {}
    k = 0
    for sname in a.settings.split(","):
        st = SETTINGS[sname]
        for mt in map_suite.TYPES:
            lv = levels_for(cs[sname, mt], list(GRID[sname]))
            seeds = map_suite.SPLITS["val" if mt in st.held_out_maps else "train"]
            todo = [n for n in lv if n not in cs[sname, mt]]        # coarse levels are reused, not re-run
            kept = []
            for n in todo:
                if placeable(st, mt, seeds[0], n) < 0.5:
                    continue
                kept.append(n)
                tag = f"{sname}-{mt}-{n}"
                names = []
                for j, sd in enumerate(seeds):
                    cnt = a.n // len(seeds) + (1 if j < a.n % len(seeds) else 0)
                    name = f"pt-{tag}-{j}"
                    sets[name] = {"layout": map_suite.layout(mt, sd), "motion": st.motion, "fleet": st.fleet(n),
                                  "following": st.following, "rotation_sweep": st.rotation_sweep,
                                  "well_formed": st.well_formed, "n": cnt, "rng_seed": a.seed0 + k, "tag": name,
                                  "setting": sname, "agents": n, "map_type": mt}
                    names.append(name)
                    k += 1
                labs = {f"{tag}|{p}": M.candidate(fam, {}, params, setting=tag, role="baseline")
                        for p, (fam, params) in PLANNERS.items()}
                cands.update(labs)
                groups.append({"sets": names, "candidates": list(labs), "time_limit": a.time_limit, "metric": "success",
                               "setting": tag})
            plan[f"{sname}-{mt}"] = {"levels": lv, "new": kept}
    spec = {"name": a.name, "code_hash": M.CODE_HASH, "kind": "pertype-sweep", "sets": sets, "candidates": cands,
            "groups": groups, "plan": plan}
    out = FW / "experiments" / f"{a.name}.json"
    out.write_text(json.dumps(spec, indent=1))
    runs = sum(len(g["candidates"]) * sum(sets[s]["n"] for s in g["sets"]) for g in groups)
    print(f"{out}: {len(groups)} (setting, type, level) cells, {sum(s['n'] for s in sets.values())} task sets, {runs} "
          f"runs; code {M.CODE_HASH}")
    for key, v in plan.items():
        print(f"  {key}: levels {v['levels']}, new {v['new']}")


def report(a) -> None:
    cs = curves(a.coarse.split(",") + a.report.split(","))
    L = ["# Per-map-type target densities (`scripts/make_pertype_sweep.py`)", "",
         f"Best baseline's share of all task sets ({', '.join(BASELINES)}; 60 s), coarse and fine sweeps pooled. Target: the "
         f"largest level in {BAND[0]:.0%}-{BAND[1]:.0%} below the first level that falls under {BAND[0]:.0%}. Test levels: the target and the sampled levels just below and above it.", ""]
    decisions = {}
    for sname in sorted({s for s, _ in cs}):
        st = SETTINGS[sname]
        rows, targets, test_levels = [], {}, {}
        for mt in map_suite.TYPES:
            pts = sorted((n, *share(cs[sname, mt][n])) for n in cs[sname, mt])
            # Densities only get harder, so a rebound after a drop is noise: scan upward, stop at the first level below
            # the band, and take the largest in-band level before it.
            below = [n for n, v, _ in pts if v < BAND[0]]
            stop = min(below) if below else float("inf")
            inband = [n for n, v, _ in pts if BAND[0] <= v <= BAND[1] and n < stop]
            t = max(inband) if inband else None
            ns = [n for n, _, _ in pts]
            if t is not None:
                j = ns.index(t)
                targets[mt] = t
                test_levels[mt] = [ns[max(0, j - 1)], t, ns[min(len(ns) - 1, j + 1)]]
            rows.append(f"| {mt}{' (held out)' if mt in st.held_out_maps else ''} | {t if t else '–'} | " +
                        ", ".join(f"{n}: {v:.0%} ({m})" for n, v, m in pts) + " |")
        L += [f"## {sname}", "", "| map type | target (agents) | best baseline's share at each level (sets) |", "|---|---|---|"] + rows + [""]
        decisions[sname] = {"targets": targets, "test_levels": test_levels, "kept": sorted(targets),
                            "dropped": sorted(t for t in map_suite.TYPES if t not in targets)}
    text = "\n".join(L)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(decisions, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="")
    ap.add_argument("--coarse", default="suite-sweep-1a,suite-sweep-1b")
    ap.add_argument("--settings", default="S1,S2,S3,R")
    ap.add_argument("--n", type=int, default=16, help="sets per new (setting, type, level)")
    ap.add_argument("--seed0", type=int, default=150_000)
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--report", default="", help="fine sweep name(s) to report with the coarse ones")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    report(a) if a.report else build(a)


if __name__ == "__main__":
    main()
