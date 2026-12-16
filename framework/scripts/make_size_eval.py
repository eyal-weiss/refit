#!/usr/bin/env python
"""Larger maps: the final programs and the reference planners on 64x64 maps (a check of the results on larger maps). No LLM calls.

    # 1. pilot: tuned pp_pibt and PP at fractions of each type's 32x32 target density
    python scripts/make_size_eval.py pilot --name size64-pilot --factors 0.25,0.5,0.75,1.0
    # 2. test: the 13 outputs (the runs picked on common validation), tuned pp_pibt, PP and the tuned LNS2 port at the
    #    factor the pilot chose for each setting
    python scripts/make_size_eval.py test --name size64-test-S1 --setting S1 --factor 0.5

Maps: the suite's nine types regenerated at 64x64 (map_suite size option; data/layouts/suite64/), test seeds only.
Density: each type's 32x32 target fleet (docs/metrics_reports/headroom_suite.json) as the share of free cells the
bodies cover, times the factor, on the 64x64 map. At factor 1 a map holds about four times the agents. The pilot
applies the recipe's density rule (the best reference planner solves 30-85%) per setting rather than per type, since it
is a quick check. Candidates are copied unchanged from the v1 test specs (same programs, same tuned parameters).
"""
from __future__ import annotations

import argparse
import functools
import json
import statistics
import sys
import zlib
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402
from run_recipe import RECIPE, _write, headroom  # noqa: E402
from advevolve.adversary import map_suite  # noqa: E402
from advevolve.settings import SETTINGS  # noqa: E402

SIZE = 64
EXP = FW / "experiments"
NUMBERS = FW.parent / "docs" / "analysis_v1" / "numbers.json"
SETTINGS_ALL = ("S1", "S2", "S3", "R", "H")
FAMILIES = {"R": ("pibt",)}                     # R has PIBT only; the other settings all three hosts
PILOT_STRUCTURES = ("random", "swap@0.5")


@functools.lru_cache(maxsize=None)
def coverage32(st, setting: str, mt: str) -> float:
    """The type's 32x32 target fleet as the share of free cells its bodies cover (mean over the test maps)."""
    n = headroom(setting)["targets"][mt]
    free = statistics.fmean(int((~map_suite.grid(mt, s)).sum()) for s in map_suite.SPLITS["test"])
    return n * st.mean_area() / free


def agents64(st, setting: str, mt: str, seed: int, factor: float) -> int:
    return st.agents_for(coverage32(st, setting, mt) * factor, int((~map_suite.grid(mt, seed, SIZE)).sum()))


def placeable(st, n: int, mt: str, structure: str, seed: int, tries: int = 4) -> float:
    import numpy as np
    from advevolve.adversary.tasks import StructuredTaskSpace
    sp = st.task_space(map_suite.grid(mt, seed, SIZE), n)
    if structure != "random":
        sp = StructuredTaskSpace(sp, structure)
    rng = np.random.default_rng(0)
    return sum(sp.decode(rng.uniform(0, 1, sp.genotype_size)) is not None for _ in range(tries)) / tries


def task_sets(st, setting: str, factor: float, structures, seeds, prefix: str, skipped: list) -> dict:
    out = {}
    for mt in headroom(setting)["kept"]:
        for structure in structures:
            n = agents64(st, setting, mt, seeds[0], factor)
            if placeable(st, n, mt, structure, seeds[0]) < 0.5:
                skipped.append(f"{prefix}-{mt}-{structure}")
                continue
            for sd in seeds:
                name = f"{prefix}-{mt}-{structure}-{sd}"
                n = agents64(st, setting, mt, sd, factor)
                s = {"layout": map_suite.layout(mt, sd, SIZE), "motion": st.motion, "fleet": st.fleet(n),
                     "following": st.following, "rotation_sweep": st.rotation_sweep, "well_formed": st.well_formed,
                     "n": 1, "rng_seed": 70_000 + zlib.crc32(name.encode()) % 20_000, "tag": name, "setting": setting,
                     "agents": n, "map_type": mt, "map_seed": sd, "map_size": SIZE, "factor": factor}
                if structure != "random":
                    s["structure"] = structure
                out[name] = s
    return out


def _cand(spec: str, label: str) -> dict:
    s = json.loads((EXP / f"{spec}.json").read_text())
    if label not in s["candidates"]:
        raise SystemExit(f"{label} not in {spec}")
    return s["candidates"][label]


def references(setting: str, lns2: bool = True) -> dict:
    out = {"pp": _cand(f"test-v1-{setting}-baselines", f"{setting}-target|pp"),
           "pp_pibt-tuned": _cand(f"test-v1-{setting}-baselines", f"{setting}-target|pp_pibt-tuned")}
    if lns2:
        out["lns2-tuned"] = _cand(f"test-v1-{setting}-lns2b", f"{setting}-target|lns2-tuned")
    return out


def outputs(setting: str) -> dict:
    """The tool's outputs: per family, the run picked on common validation (as in the paper's main table)."""
    cv = json.loads(NUMBERS.read_text())["common_validation"]
    out = {}
    for fam in FAMILIES.get(setting, ("pibt", "lacam", "pp_pibt")):
        run = cv[f"v1-{setting}-{fam}"]["rule"]
        c = _cand(f"test-v1-{setting}-{fam}", f"{setting}-target|{run}")
        assert c["meta"]["key"] == cv[f"v1-{setting}-{fam}"]["rule_key"], (setting, fam)
        out[f"out-{fam}"] = c
    return out


def group(setting: str, label: str, names: list, cands: dict) -> tuple:
    labs = {f"{label}|{k}": dict(c, meta=dict(c["meta"], setting=label)) for k, c in cands.items()}
    g = {"sets": names, "candidates": list(labs), "time_limit": float(RECIPE["time_limit"]["test"]),
         "metric": "success", "setting": label}
    return g, labs


def spec(name: str, parts: list) -> dict:
    sets, cands, groups, skipped = {}, {}, [], []
    for setting, factor, structures, seeds, cand in parts:
        st = SETTINGS[setting]
        label = f"{setting}-x{factor:g}"
        ss = task_sets(st, setting, factor, structures, seeds, f"{name}-{label}", skipped)
        print(f"{label}: {len(ss)} task sets", flush=True)
        g, labs = group(setting, label, list(ss), cand)
        sets.update(ss)
        cands.update(labs)
        groups.append(g)
    return {"name": name, "code_hash": M.CODE_HASH, "kind": "size-eval", "recipe": RECIPE["version"],
            "map_size": SIZE, "sets": sets, "candidates": cands, "groups": groups, "skipped": skipped}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--name", required=True)
    p.add_argument("--factors", default="0.25,0.5,0.75,1.0")
    p.add_argument("--settings", default=",".join(SETTINGS_ALL))
    t = sub.add_parser("test")
    t.add_argument("--name", required=True)
    t.add_argument("--setting", required=True, choices=SETTINGS_ALL)
    t.add_argument("--factor", type=float, required=True)
    t.add_argument("--seeds", default="201,202")
    a = ap.parse_args()
    if a.cmd == "pilot":
        parts = [(s, float(f), PILOT_STRUCTURES, (201,), references(s, lns2=False))
                 for s in a.settings.split(",") for f in a.factors.split(",")]
    else:
        seeds = tuple(int(x) for x in a.seeds.split(","))
        parts = [(a.setting, a.factor, RECIPE["test"]["structures"], seeds, {**outputs(a.setting), **references(a.setting)})]
    _write(spec(a.name, parts))


if __name__ == "__main__":
    main()
