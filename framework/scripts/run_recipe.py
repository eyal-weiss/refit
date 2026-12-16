#!/usr/bin/env python
"""Recipe v1 runner (docs/plan_table_v1.md §3; the recipe file: recipes/v1.json). One cell = (setting, family), 3 runs.

    python scripts/run_recipe.py train --setting S1 --family pibt --run 1 --host host_a:16 --frozen /path/to/frozen
    python scripts/run_recipe.py select --run v1-S1-pibt-r1                 # -> experiments/sel-<run>.json
    python scripts/run_recipe.py test --runs v1-S1-pibt-r1,v1-S1-pibt-r2 --name test-v1-S1-pibt
    python scripts/run_recipe.py baselines --setting S1 --name test-v1-S1-baselines

- train: launches scripts/run_coevo.py (detached, from a frozen copy of the code) with every value from the recipe; the
  fleet size is the setting's target density from the headroom map (docs/metrics_reports/headroom_suite.json) unless
  --agents is given, and the pool's map types are the ones the inclusion rule kept.
- select: a selection spec in the format scripts/select_final.py and make_arm_eval.resolve(run, "@sel") already read:
  50 validation sets on the suite's validation maps (balanced over kept types x pool structures), 10 more as a
  sanity check, the run's seed, round champions and top programs, and `pp_pibt` as reference; 60 s.
- test / baselines: the test suite (target density and one grid step either side; all kept map types including the
  held-out ones, on test map seeds; four structures; 15 sets per combination; 120 s). Set names and seeds are
  derived from (setting, density, type, structure, map seed), so program and baseline specs score the same sets and
  their results merge.
Held-out settings are refused unless --allow-held-out (only after the freeze, plan §6).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zlib
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402
from advevolve.adversary import map_suite  # noqa: E402
from advevolve.settings import SETTINGS  # noqa: E402
from make_suite_sweep import GRID, GRID_COV  # noqa: E402

RECIPE = json.loads((FW / "recipes" / "v1.json").read_text())
HEADROOM = FW.parent / "docs" / "metrics_reports" / "headroom_suite.json"
TUNED = FW.parent / "docs" / "metrics_reports" / "pppibt_tuned_v1.json"   # per-setting tuned pp_pibt params (Phase 0)
ABLATIONS = {"toolbox": "+notoolbox", "pool": "+whrandom", "feedback": "+sampling"}                # --ablate value -> run-name variant


def headroom(setting: str) -> dict:
    """The setting's headroom decisions: per map type ({"targets": {type: agents}, "test_levels": {type: [low, target,
    high]}, "kept": [...]}, the gate decision) or one density for the setting ({"target": n, "kept": [...]})."""
    if not HEADROOM.exists():
        raise SystemExit(f"no headroom map yet ({HEADROOM}): run the suite sweep and scripts/headroom_map.py first")
    d = json.loads(HEADROOM.read_text()).get(setting)
    if not d or not (d.get("target") or d.get("targets")):
        raise SystemExit(f"{setting}: no target density in the headroom map")
    return d


def density_of(hr: dict):
    """The training density: {map type: agents} per type, or one agent count / coverage for every type."""
    return dict(hr["targets"]) if hr.get("targets") else hr["target"]


def run_name(setting: str, family: str, run: int, variant: str = "") -> str:
    return f"v1{variant}-{setting}-{family}-r{run}"


def agents_on(st, density, mt: str, seed: int) -> int:
    """Fleet size on one map instance: an agent count, a coverage of its free cells (a float below 1), or a
    {map type: either} map (per-type targets)."""
    if isinstance(density, dict):
        density = density[mt]
    if isinstance(density, float) and density < 1:
        return st.agents_for(density, int((~map_suite.grid(mt, seed)).sum()))
    return int(density)


def _set(st, density, mt: str, structure: str, seed: int, count: int, name: str, time_split: str, level: str = "") -> dict:
    base = 30_000 if time_split == "val" else 50_000
    n = agents_on(st, density, mt, seed)
    density = density[mt] if isinstance(density, dict) else density
    s = {"layout": map_suite.layout(mt, seed), "motion": st.motion, "fleet": st.fleet(n), "following": st.following,
         "rotation_sweep": st.rotation_sweep, "well_formed": st.well_formed, "n": count,
         "rng_seed": base + zlib.crc32(name.encode()) % 20_000, "tag": name, "setting": st.name, "agents": n,
         "map_type": mt, "map_seed": seed}
    if isinstance(density, float) and density < 1:
        s["coverage"] = density
    if level:
        s["level"] = level
    if structure != "random":
        s["structure"] = structure
    return s


def balanced(st, n: int, types, structures, split: str, total: int, prefix: str) -> dict:
    """`total` task sets spread over types x structures x the split's map seeds, as evenly as possible."""
    combos = [(t, s, sd) for sd in map_suite.SPLITS[split] for s in structures for t in types]
    out = {}
    for k, (t, s, sd) in enumerate(combos):
        cnt = total // len(combos) + (1 if k < total % len(combos) else 0)
        if cnt:
            name = f"{prefix}-{t}-{s}-{sd}"
            out[name] = _set(st, n, t, s, sd, cnt, name, "val")
    return out


def placeable(st, density, mt: str, structure: str, seed: int, tries: int = 10) -> float:
    """Share of random genotypes that place the fleet (same check as the suite sweep)."""
    import numpy as np
    from advevolve.adversary.tasks import StructuredTaskSpace
    sp = st.task_space(map_suite.grid(mt, seed), agents_on(st, density, mt, seed))
    if structure != "random":
        sp = StructuredTaskSpace(sp, structure)
    rng = np.random.default_rng(0)
    return sum(sp.decode(rng.uniform(0, 1, sp.genotype_size)) is not None for _ in range(tries)) / tries


SKIPPED: list = []          # (density, map type, structure) combinations the fleet cannot be placed in


def test_sets(st, densities, types, structures, per: int) -> dict:
    """densities: (label, density) pairs, e.g. ("target", {type: agents}). Types without a density there are skipped."""
    out = {}
    seeds = map_suite.SPLITS["test"]
    for label, n in densities:
        for t in types:
            if isinstance(n, dict) and t not in n:
                continue
            for s in structures:
                if placeable(st, n, t, s, seeds[0]) < 0.5:
                    SKIPPED.append(f"{label}-{t}-{s}")
                    continue
                for j, sd in enumerate(seeds):
                    cnt = per // len(seeds) + (1 if j < per % len(seeds) else 0)
                    name = f"test-v1-{st.name}-{label}-{t}-{s}-{sd}"
                    out[name] = _set(st, n, t, s, sd, cnt, name, "test", level=label)
    return out


def test_densities(setting: str) -> list:
    """(label, density) pairs: per type, the target and the sampled levels just below and above it; or, with one density
    per setting, the target and one grid step either side."""
    hr = headroom(setting)
    if hr.get("targets"):
        lv = hr["test_levels"]
        return [(lab, {t: lv[t][k] for t in hr["targets"]}) for k, lab in enumerate(("low", "target", "high"))]
    target = hr["target"]
    grid = list((GRID_COV if isinstance(target, float) and target < 1 else GRID)[setting])
    k = grid.index(target)
    return [(str(n), n) for n in grid[max(0, k - 1): k + 2]]


def cmd_train(a) -> None:
    st = SETTINGS[a.setting]
    if st.held_out and not a.allow_held_out:
        raise SystemExit(f"{a.setting} is held out: no runs before recipe v1 is frozen (plan §6)")
    hr = headroom(a.setting) if not (a.agents and a.types) else {}
    n = a.agents or density_of(hr)
    types = a.types or ",".join(t for t in hr["kept"] if t not in st.held_out_maps)
    R = RECIPE
    params, structures = dict(R["params"]), list(R["pool"]["structures"])
    if a.family == "pp_pibt":          # the 3c row evolves the tuned host of its setting (plan_v1_completion.md)
        tuned = json.loads(TUNED.read_text()).get(a.setting) if TUNED.exists() else None
        if tuned is None:
            raise SystemExit(f"{a.setting}: no tuned pp_pibt params yet ({TUNED})")
        params.update(tuned)
    if a.ablate == "toolbox":          # ablations (plan §8): the same recipe with one element removed
        params["toolbox"] = False
    elif a.ablate == "pool":
        types, structures = "warehouse", ["random"]
    if isinstance(n, dict):
        density_args = ["--agents-by-type", json.dumps({t: n[t] for t in types.split(",")})]
    elif isinstance(n, float) and n < 1:
        density_args = ["--coverage", str(n)]
    else:
        density_args = ["--agents", str(n)]
    if a.llm and not a.variant:        # another designer model is a variant of v1 (ICAPS stage 1): it must be named
        raise SystemExit("--llm needs --variant (e.g. '+gemini'), so the run is not taken for a v1 run")
    name = run_name(a.setting, a.family, a.run, a.variant or ABLATIONS.get(a.ablate, ""))
    main = FW.parent
    run_dir = main / "framework" / "runs" / name
    if run_dir.exists():
        raise SystemExit(f"exists: {run_dir}")
    argv = [str(main / "framework" / ".venv" / "bin" / "python"), "scripts/run_coevo.py",
            "--family", a.family, "--slot", R["families"][a.family], "--llm", a.llm or R["designer"]["llm"],
            "--rounds", str(a.rounds or R["rounds"]["max"]), "--min-rounds", str(0 if a.rounds else R["rounds"]["min"]),
            "--patience", str(R["rounds"]["patience"]), "--children", str(R["designer"]["children"]),
            "--parallel-llm", str(R["designer"]["parallel_llm"]), "--time-limit", str(R["time_limit"]["train"]),
            "--remote", a.host, "--metric", R["metric"], "--pool-cap", str(R["pool"]["size"]),
            "--pool-schedule", "random", "--task-seeds", str(R["pool"]["size"]),
            "--task-heldout", str(R["pool"]["heldout"]), "--probe-sets", str(R["pool"]["probe"]),
            "--random-pool-seed", str(R["pool"]["random_pool_seed_base"] + a.run),
            "--setting", a.setting, *density_args, "--suite-types", types,
            "--structures", ",".join(structures), "--params", json.dumps(params),
            "--run-dir", str(run_dir)]
    if a.seed_program:
        argv += ["--seed-program", a.seed_program]
    if a.ablate == "feedback":         # same-budget independent sampling
        argv += ["--no-feedback"]
    if a.allow_held_out:
        argv += ["--allow-held-out"]
    if a.dry:
        print(" ".join(argv))
        return
    if not a.frozen:
        raise SystemExit("--frozen: runs start from a frozen copy of the code (feedback-frozen-code-for-runs)")
    (main / "framework" / "runs").mkdir(parents=True, exist_ok=True)
    log = open(main / "framework" / "runs" / f"{name}.log", "w")
    p = subprocess.Popen(argv, cwd=Path(a.frozen) / "framework", stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"launched {name} (pid {p.pid}): {a.setting}, {n} agents, types {types}")


def cmd_select(a) -> None:
    run = a.run
    rd = FW / "runs" / run
    args = json.loads((rd / "args.json").read_text())
    des = json.loads((rd / "designer" / "designer.json").read_text())
    co = json.loads((rd / "coevo.json").read_text())
    st = SETTINGS[args["setting"]]
    if args.get("agents_by_type"):
        n = json.loads(args["agents_by_type"])
    else:
        n = float(args["coverage"]) if args.get("coverage") else int(args["agents"])
    types = [t for t in args["suite_types"].split(",") if t] or map_suite.types_for("train", st.held_out_maps)
    structures = args["structures"].split(",")
    R = RECIPE["selection"]
    val = balanced(st, n, types, structures, "val", R["val_sets"], f"val-{run}")
    sanity = balanced(st, n, types, structures, "val", R["sanity_sets"], f"sanity-{run}")
    for name, s in sanity.items():            # same maps, different task sets
        s["rng_seed"] += 7_000
    progs = {p["key"]: p for p in des["programs"]}
    seed = next(p["key"] for p in des["programs"] if p["operator"] == "seed")
    champs = []
    for h in co["history"]:
        if h["champion"] != seed and h["champion"] not in champs:
            champs.append(h["champion"])
    ok = [p for p in progs.values() if p.get("status") == "ok" and p["key"] != seed]
    top = [p["key"] for p in sorted(ok, key=lambda p: -p.get("fitness", 0))[: R["top"]]]
    params = json.loads(args["params"])
    cands, labels = {}, []
    for k in [seed] + champs + [k for k in top if k not in champs]:
        lab = f"{run}:{k[:8]}"
        role = "seed" if k == seed else "champion" if k in champs else "top"
        cands[lab] = M.candidate(des["family"], {des["slot"]: progs[k]["source"]}, params, run=run, key=k, role=role,
                                 final=(k == co["history"][-1]["champion"]))
        labels.append(lab)
    refs = [f"ref-{r}" for r in R["refs"]]
    for r in R["refs"]:
        cands[f"ref-{r}"] = M.candidate(M.REFS[r][0], {}, M.REFS[r][1], role="ref")
    sets = {**val, **sanity}
    spec = {"name": f"sel-{run}", "code_hash": M.CODE_HASH, "kind": "selection", "recipe": RECIPE["version"],
            "sets": sets, "candidates": cands,
            "groups": [{"sets": list(sets), "candidates": labels + refs, "time_limit": float(RECIPE["time_limit"]["select"]),
                        "metric": "success", "run": run}],
            "runs": {run: {"family": des["family"], "slot": des["slot"], "params": params, "val_sets": list(val),
                           "test_sets": list(sanity), "seed": seed, "final": co["history"][-1]["champion"], "refs": refs}}}
    out = FW / "experiments" / f"sel-{run}.json"
    out.write_text(json.dumps(spec, indent=1))
    print(f"{out}: {len(labels)} programs, {sum(s['n'] for s in sets.values())} task sets; code {M.CODE_HASH}")


def _test_spec(name: str, setting: str, cands: dict, per: int = 0) -> dict:
    st = SETTINGS[setting]
    T = RECIPE["test"]
    hr = headroom(setting)
    dens = test_densities(setting)
    sets = test_sets(st, dens, hr["kept"], T["structures"], per or T["per_combination"])
    groups = []
    for label, _ in dens:
        names = [k for k, s in sets.items() if s["level"] == label]
        labs = {f"{setting}-{label}|{lab}": dict(c, meta=dict(c["meta"], setting=f"{setting}-{label}")) for lab, c in cands.items()}
        groups.append({"sets": names, "candidates": list(labs), "time_limit": float(RECIPE["time_limit"]["test"]),
                       "metric": "success", "setting": f"{setting}-{label}", "_labs": labs})
    allc = {}
    for g in groups:
        allc.update(g.pop("_labs"))
    return {"name": name, "code_hash": M.CODE_HASH, "kind": "recipe-test", "recipe": RECIPE["version"],
            "sets": sets, "candidates": allc, "groups": groups, "skipped": list(SKIPPED)}


def cmd_test(a) -> None:
    from make_arm_eval import resolve
    cands, setting = {}, None
    for run in a.runs.split(","):
        args = json.loads((FW / "runs" / run / "args.json").read_text())
        setting = setting or args["setting"]
        if args["setting"] != setting:
            raise SystemExit("one setting per test spec")
        des = json.loads((FW / "runs" / run / "designer" / "designer.json").read_text())
        p = resolve(run, "@sel")
        cands[run] = M.candidate(des["family"], {des["slot"]: p["source"]}, json.loads(args["params"]), run=run,
                                 key=p["key"], role="program")
    spec = _test_spec(a.name, setting, cands, a.per)
    _write(spec)


def cmd_baselines(a) -> None:
    tuned = json.loads(TUNED.read_text()).get(a.setting) if TUNED.exists() else None
    if tuned is None:
        raise SystemExit(f"{a.setting}: no tuned pp_pibt params yet ({TUNED})")
    cands = {"port-pibt": M.candidate("pibt", {}, {}, role="port"),
             "port-lacam": M.candidate(M.REFS["lacam-time"][0], {}, M.REFS["lacam-time"][1], role="port"),
             "pp": M.candidate(M.REFS["pp"][0], {}, M.REFS["pp"][1], role="baseline"),
             "pp_pibt-tuned": M.candidate("pp_pibt", {}, tuned, role="baseline")}
    _write(_test_spec(a.name, a.setting, cands, a.per))


def _write(spec: dict) -> None:
    out = FW / "experiments" / f"{spec['name']}.json"
    out.write_text(json.dumps(spec, indent=1))
    runs = sum(len(g["candidates"]) * sum(spec["sets"][s]["n"] for s in g["sets"]) for g in spec["groups"])
    print(f"{out}: {len(spec['groups'])} densities, {sum(s['n'] for s in spec['sets'].values())} task sets, {runs} "
          f"planner runs; skipped (fleet cannot be placed): {spec.get('skipped', [])}; code {M.CODE_HASH}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--setting", required=True)
    t.add_argument("--family", required=True, choices=list(RECIPE["families"]))
    t.add_argument("--run", type=int, required=True)
    t.add_argument("--host", default="host_a:16")
    t.add_argument("--frozen", default="")
    t.add_argument("--agents", type=int, default=0, help="override the target density (rehearsal only)")
    t.add_argument("--types", default="", help="override the kept map types (rehearsal only)")
    t.add_argument("--seed-program", default="", help="v1 + transfer: another setting's chosen program")
    t.add_argument("--variant", default="", help="name suffix, e.g. '+transfer'")
    t.add_argument("--llm", default="", help="another designer model, e.g. 'agy:gemini-4-neon-high' (needs --variant)")
    t.add_argument("--ablate", default="", choices=["", *ABLATIONS],
                   help="plan §8: 'toolbox' (toolbox off), 'pool' (warehouse maps, random tasks only) or 'feedback' (independent "
                        "sampling, no feedback); names the run")
    t.add_argument("--allow-held-out", action="store_true")
    t.add_argument("--dry", action="store_true")
    t.add_argument("--rounds", type=int, default=0, help="rehearsal only: a fixed number of rounds (no extension rule)")
    s = sub.add_parser("select")
    s.add_argument("--run", required=True)
    e = sub.add_parser("test")
    e.add_argument("--runs", required=True)
    e.add_argument("--name", required=True)
    e.add_argument("--per", type=int, default=0, help="rehearsal only: sets per combination")
    b = sub.add_parser("baselines")
    b.add_argument("--setting", required=True)
    b.add_argument("--name", required=True)
    b.add_argument("--per", type=int, default=0, help="rehearsal only: sets per combination")
    a = ap.parse_args()
    {"train": cmd_train, "select": cmd_select, "test": cmd_test, "baselines": cmd_baselines}[a.cmd](a)


if __name__ == "__main__":
    main()
