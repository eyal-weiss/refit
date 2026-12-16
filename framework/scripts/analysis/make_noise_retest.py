#!/usr/bin/env python
"""Noise retest: a few programs and one baseline tested a second time on the same
target-density test sets as the table (same set names and seeds, 120 s), to measure how much an identical program's
result moves between test runs (time limits under shared-server load). Compare per task set with the original test.
No Claude calls.

    python scripts/analysis/make_noise_retest.py --name noise-retest-v1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402
from advevolve.settings import SETTINGS  # noqa: E402
from run_recipe import RECIPE, headroom, test_densities, test_sets  # noqa: E402

# (original test spec, candidate label in it): programs across families and settings, plus tuned pp_pibt
PICKS = [("test-v1-S2-pibt", "v1-S2-pibt-r2"), ("test-v1-S3-pibt", "v1-S3-pibt-r2"),
         ("test-v1-H-lacam", "v1-H-lacam-r2"), ("test-v1-S3-lacam", "v1-S3-lacam-r3"),
         ("test-v1-S2-pp_pibt", "v1-S2-pp_pibt-r1"), ("test-v1-H-pibt", "v1-H-pibt-r1"),
         ("test-v1-S2-baselines", "pp_pibt-tuned")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    sets, cands, groups = {}, {}, []
    by_setting = {}
    for spec_name, lab in PICKS:
        spec = json.loads((FW / "experiments" / f"{spec_name}.json").read_text())
        setting = next(v["setting"] for v in spec["sets"].values())
        src = next(c for k, c in spec["candidates"].items() if k.endswith("-target|" + lab))
        by_setting.setdefault(setting, {})[f"{setting}-target|{lab}"] = dict(src, meta=dict(src["meta"], original=spec_name))
    for setting, labs in by_setting.items():
        st = SETTINGS[setting]
        dens = [d for d in test_densities(setting) if d[0] == "target"]
        T = RECIPE["test"]
        ss = test_sets(st, dens, headroom(setting)["kept"], T["structures"], T["per_combination"])
        sets.update(ss)
        cands.update(labs)
        groups.append({"sets": list(ss), "candidates": list(labs), "time_limit": float(RECIPE["time_limit"]["test"]),
                       "metric": "success", "setting": f"{setting}-target"})
    spec = {"name": a.name, "code_hash": M.CODE_HASH, "kind": "noise-retest", "recipe": RECIPE["version"],
            "sets": sets, "candidates": cands, "groups": groups}
    out = FW / "experiments" / f"{a.name}.json"
    out.write_text(json.dumps(spec, indent=1))
    jobs = sum(len(g["candidates"]) * sum(sets[s]["n"] for s in g["sets"]) for g in groups)
    print(f"{out}: {len(cands)} candidates in {len(groups)} settings, {jobs} runs at 120 s; code {M.CODE_HASH}")


if __name__ == "__main__":
    main()
