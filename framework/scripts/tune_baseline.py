#!/usr/bin/env python
"""Tune a baseline's parameters once per setting, outside evolution. No LLM calls.

    # stage 1: a grid on tuning task sets (split across hosts with --part K/N)
    python scripts/tune_baseline.py spec --name tune-pppibt-120 --family pp_pibt --cell translate4:mixed:120 \\
        --grid '{"first_share": [0.05, 0.2, 0.5], "attempts": [2, 5, 10]}' --n 30 --seed0 88000 --part 1/2
    # rank (several result files merge)
    python scripts/tune_baseline.py report runs/exp/tune-pppibt-120-p1/results.json runs/exp/tune-pppibt-120-p2/results.json
    # stage 2: chosen configurations (JSON list) on fresh validation sets
    python scripts/tune_baseline.py spec --name tune-pppibt-120-val --family pp_pibt --cell ... --configs top.json --n 60 --seed0 88100
    # recipe v1: a SETTING:N cell (task sets on the map suite, balanced over kept types x structures; --val for stage 2)
    python scripts/tune_baseline.py spec --name tune-v1-S2 --family pp_pibt --cell S2:40 --time-limit 60 --grid ... --n 30

Candidates are labelled by their parameters (k=v;k=v) and always include the family's defaults. Ranking: task sets
solved, then the PAR runtime (CPU s, unsolved at the limit), then SoC/LB on the sets every ranked configuration solves.
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402
from advevolve.eval.compare import penalized_runtime, solved  # noqa: E402
from make_task_config import fleet  # noqa: E402

MOTION = {"translate4": "m1", "forward_rotate": "m2", "forward_backward_rotate": "m2b"}


def label(params: dict) -> str:
    return ";".join(f"{k}={params[k]}" for k in sorted(params)) or "default"


def cmd_spec(args) -> None:
    per_setting = None
    if args.configs:
        configs = json.loads(Path(args.configs).read_text())
        if isinstance(configs, dict):            # {setting: [configs]} from --top-by-setting (recipe v1 stage 2)
            per_setting, configs = configs, []
    else:
        grid = json.loads(args.grid)
        keys = sorted(grid)
        configs = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
    configs = [{}] + [c for c in configs if c]                    # the defaults always run
    k, n_parts = (int(x) for x in args.part.split("/"))
    configs = [c for j, c in enumerate(configs) if j % n_parts == k - 1 or not c]
    sets, groups, cands = {}, [], {}
    for j, cell in enumerate(args.cell):
        if cell.count(":") == 1:
            # recipe v1: SETTING:N, task sets balanced over the setting's kept map types x the pool's
            # structures on the map suite's training maps (scripts/run_recipe.py); --val uses the validation maps
            from advevolve.settings import SETTINGS
            from run_recipe import RECIPE, balanced, density_of, headroom
            from advevolve.adversary import map_suite
            sname, n = cell.split(":")
            st = SETTINGS[sname]
            kept = [t for t in (map_suite.types_for("train", st.held_out_maps) if args.all_types else headroom(sname)["kept"])
                    if t not in st.held_out_maps]
            tag = f"tune{'-val' if args.val else ''}-{sname}-{n}"
            density = density_of(headroom(sname)) if n == "target" else int(n)       # SETTING:target = per-type targets
            if isinstance(density, dict):
                kept = [t for t in kept if t in density]
            cell_sets = balanced(st, density, kept, RECIPE["pool"]["structures"], "val" if args.val else "train",
                                 args.n, tag)
            for s in cell_sets.values():
                s["rng_seed"] += args.seed0
            sets.update(cell_sets)
            names = list(cell_sets)
        else:
            motion, shape, n = cell.split(":")
            tag = f"tune-{MOTION[motion]}-{shape}-{n}"
            sets[tag] = M.task_set(motion, fleet(shape, int(n)), args.n, args.seed0 + j, tag)
            names = [tag]
        cell_configs = configs
        if per_setting is not None:
            cell_configs = [{}] + [c for c in per_setting[cell.split(":")[0]] if c]
        labs = {f"{tag}|{label(c)}": M.candidate(args.family, {}, c, setting=tag, role="config") for c in cell_configs}
        cands.update(labs)
        groups.append({"sets": names, "candidates": list(labs), "time_limit": args.time_limit, "metric": "success",
                       "setting": tag})
    name = args.name + (f"-p{k}" if n_parts > 1 else "")
    spec = {"name": name, "code_hash": M.CODE_HASH, "kind": "tune", "family": args.family, "sets": sets,
            "candidates": cands, "groups": groups}
    path = FW / "experiments" / f"{name}.json"
    path.write_text(json.dumps(spec, indent=1))
    runs = sum(len(g["candidates"]) * sum(sets[x]["n"] for x in g["sets"]) for g in groups)
    print(f"{path}: {len(groups)} cells, {len(cands)} candidates, {runs} runs; "
          f"code {M.CODE_HASH}")


def cmd_report(args) -> None:
    cells = {}
    for p in args.results:
        res = json.loads(Path(p).read_text())
        for g in res["groups"]:
            ids = [i for s in g["sets"] for i in res["sets"][s]]
            C = cells.setdefault(g["setting"], [ids, {}, float(g.get("time_limit", 120))])
            C[1].update({lab.split("|")[1]: {k: v for s in g["sets"] for k, v in res["records"].get(lab, {}).get(s, {}).items()}
                         for lab in g["candidates"]})
    L = [f"# Baseline tuning (`scripts/tune_baseline.py`)", ""]
    best = {}
    for tag, (ids, R, limit) in cells.items():
        cert = [i for i in ids if any(solved(r.get(i)) for r in R.values())]
        rows = []
        for lab, r in R.items():
            rows.append((lab, sum(solved(r.get(i)) for i in ids), penalized_runtime(r, cert, limit, "cpu_time") if cert else 0.0))
        rows.sort(key=lambda x: (-x[1], x[2]))
        top = [lab for lab, _, _ in rows[: args.top]]
        common = [i for i in ids if all(solved(R[lab].get(i)) and R[lab][i].get("lb") for lab in top)]
        L += [f"## {tag} ({len(ids)} task sets, {len(cert)} certified; {limit:g} s)", "",
              f"SoC/LB on the {len(common)} sets the top {len(top)} all solve.", "",
              "| rank | configuration | solved | PAR runtime (CPU s) | SoC/LB |", "|---|---|---|---|---|"]
        for k, (lab, n, par) in enumerate(rows, 1):
            sub = statistics.fmean(R[lab][i]["soc"] / R[lab][i]["lb"] for i in common) if lab in top and common else None
            L.append(f"| {k} | {lab} | {n} | {par:.1f} | {sub:.2f} |" if sub else f"| {k} | {lab} | {n} | {par:.1f} | – |")
        L.append("")
        best[tag] = [dict(kv.split("=") for kv in lab.split(";")) if lab != "default" else {} for lab in top]
    text = "\n".join(L) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    def value(v: str):              # numbers back to numbers; text parameters (e.g. lns2's destroy) stay text
        for cast in (int, float):
            try:
                return cast(v)
            except ValueError:
                pass
        return v
    typed = lambda cs: [{k: value(v) for k, v in c.items()} for c in cs]
    if args.top_json:
        Path(args.top_json).write_text(json.dumps(typed(next(iter(best.values()))), indent=1))
    # recipe v1 cells are tagged tune[-val]-<SETTING>-<N>: per-setting top lists (stage 2 input) and winners (stage 2 output)
    setting_of = lambda tag: tag.split("-")[-2]
    if args.top_by_setting:
        Path(args.top_by_setting).write_text(json.dumps({setting_of(t): typed(cs) for t, cs in best.items()}, indent=1))
    if args.pick:
        Path(args.pick).write_text(json.dumps({setting_of(t): typed(cs[:1])[0] for t, cs in best.items()}, indent=1))
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spec")
    s.add_argument("--name", required=True)
    s.add_argument("--family", required=True)
    s.add_argument("--cell", action="append", required=True)
    s.add_argument("--grid", default="{}")
    s.add_argument("--configs", default="", help="JSON list of parameter dicts (stage 2)")
    s.add_argument("--n", type=int, default=30)
    s.add_argument("--seed0", type=int, default=88_000)
    s.add_argument("--time-limit", type=float, default=120.0)
    s.add_argument("--part", default="1/1")
    s.add_argument("--val", action="store_true", help="SETTING:N cells: the suite's validation maps (stage 2)")
    s.add_argument("--all-types", action="store_true", help="SETTING:N cells: every training map type, not only the kept")
    r = sub.add_parser("report")
    r.add_argument("results", nargs="+")
    r.add_argument("--top", type=int, default=5)
    r.add_argument("--out", default="")
    r.add_argument("--top-json", default="")
    r.add_argument("--top-by-setting", default="", help="recipe v1: write {setting: top configurations}")
    r.add_argument("--pick", default="", help="recipe v1 stage 2: write {setting: best configuration}")
    args = ap.parse_args()
    {"spec": cmd_spec, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
