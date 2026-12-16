#!/usr/bin/env python
"""Phase 0 item 6 (plan_table_v1.md): the baseline sweep that gives the headroom map, on the well-formed generator and
the map suite. No Claude calls.

    python scripts/make_suite_sweep.py --name suite-sweep-1 --settings S1,S2,S3,R --n 8

For each setting (held-out settings refused before the freeze), each density on its grid, and each map type:
`--n` random task sets spread over the type's training map seeds (held-out map types use their validation seeds, so
their test seeds stay unseen). Planners: the PIBT port (built-in step), the LaCAM port (built-in generator, time limit
only), PP and the default `pp_pibt`; 60 s, the training time limit. One group per (setting, density); labels
`<setting>-<n>|<planner>`; sets `<setting>-<n>-<map type>-<k>`. Report: scripts/headroom_map.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402
from advevolve.adversary import map_suite  # noqa: E402
from advevolve.settings import SETTINGS  # noqa: E402

GRID = {"S1": (60, 80, 100, 120, 140, 160), "S2": (14, 26, 40, 60, 80, 100, 120), "S3": (14, 26, 40, 60, 80, 100),
        "R": (40, 60, 80, 100, 120, 140), "H": (14, 26, 40, 60, 80, 100, 120)}
# Density as coverage (share of a map's free cells covered by bodies; --coverage): the agent count then varies per map
# instance, so every map type is compared at the same density.
GRID_COV = {"S1": (0.20, 0.25, 0.30, 0.35, 0.40, 0.45), "R": (0.20, 0.25, 0.30, 0.35, 0.40, 0.45),
            "S2": (0.04, 0.08, 0.12, 0.16, 0.20, 0.25), "S3": (0.04, 0.08, 0.12, 0.16, 0.20),
            "H": (0.04, 0.08, 0.12, 0.16, 0.20, 0.25)}
PLANNERS = {"pibt-port": ("pibt", {}), "lacam-port": M.REFS["lacam-time"], "pp": M.REFS["pp"], "pp_pibt": M.REFS["pp_pibt"]}


def placeable(setting, map_type: str, seed: int, n: int, tries: int = 10) -> float:
    sp = setting.task_space(map_suite.grid(map_type, seed), n)
    rng = np.random.default_rng(0)
    return sum(sp.decode(rng.uniform(0, 1, sp.genotype_size)) is not None for _ in range(tries)) / tries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--settings", default="S1,S2,S3,R")
    ap.add_argument("--n", type=int, default=8, help="task sets per (setting, density, map type)")
    ap.add_argument("--seed0", type=int, default=120_000)
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--allow-held-out", action="store_true", help="only after recipe v1 is frozen (plan §6)")
    ap.add_argument("--coverage", action="store_true", help="density grid as coverage of free cells (GRID_COV)")
    args = ap.parse_args()
    sets, cands, groups, skipped = {}, {}, [], []
    k = 0
    for sname in args.settings.split(","):
        st = SETTINGS[sname]
        if st.held_out and not args.allow_held_out:
            raise SystemExit(f"{sname} is held out: no planner runs before recipe v1 is frozen (plan §6)")
        for level in (GRID_COV if args.coverage else GRID)[sname]:
            tag = f"{sname}-{level}"
            names = []
            for mt in map_suite.TYPES:
                seeds = map_suite.SPLITS["val" if mt in st.held_out_maps else "train"]
                free = lambda sd: int((~map_suite.grid(mt, sd)).sum())
                n_of = (lambda sd: st.agents_for(level, free(sd))) if args.coverage else (lambda sd: level)
                if placeable(st, mt, seeds[0], n_of(seeds[0])) < 0.5:
                    skipped.append(f"{tag}-{mt}")
                    continue
                for j, seed in enumerate(seeds):
                    cnt = args.n // len(seeds) + (1 if j < args.n % len(seeds) else 0)
                    if not cnt:
                        continue
                    n = n_of(seed)
                    name = f"{tag}-{mt}-{j}"
                    sets[name] = {"layout": map_suite.layout(mt, seed), "motion": st.motion, "fleet": st.fleet(n),
                                  "following": st.following, "rotation_sweep": st.rotation_sweep,
                                  "well_formed": st.well_formed, "n": cnt, "rng_seed": args.seed0 + k,
                                  "tag": f"{args.name}-{name}", "setting": sname, "agents": n, "map_type": mt}
                    if args.coverage:
                        sets[name]["coverage"] = level
                    names.append(name)
                    k += 1
            if not names:
                skipped.append(tag)
                continue
            labs = {f"{tag}|{p}": M.candidate(fam, {}, params, setting=tag, role="baseline") for p, (fam, params) in PLANNERS.items()}
            cands.update(labs)
            groups.append({"sets": names, "candidates": list(labs), "time_limit": args.time_limit, "metric": "success",
                           "setting": tag})
    spec = {"name": args.name, "code_hash": M.CODE_HASH, "kind": "suite-sweep", "sets": sets, "candidates": cands,
            "groups": groups, "skipped": skipped}
    out = FW / "experiments" / f"{args.name}.json"
    out.write_text(json.dumps(spec, indent=1))
    runs = sum(len(g["candidates"]) * sum(sets[s]["n"] for s in g["sets"]) for g in groups)
    print(f"{out}: {len(groups)} (setting, density) cells, {sum(s['n'] for s in sets.values())} task sets, {runs} planner "
          f"runs; skipped (fleet does not fit): {skipped}; code {M.CODE_HASH}")


if __name__ == "__main__":
    main()
