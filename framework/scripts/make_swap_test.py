#!/usr/bin/env python3
"""Swap test (the question: "LaCAM should perform identically with PIBT if PIBT can solve that
instance"; why does the adapted LaCAM do worse?). The PIBT step slot and the LaCAM generator slot have the same
function, generate(order, step, view), so each run's chosen program (the frozen rule's pick, as in the test rows) can
run in the other algorithm's host. One spec per setting and direction, on the setting's test instances (as the test
specs, same seeds), with the recipe's test time limit. LLM-free.

Usage: .venv/bin/python scripts/make_swap_test.py [--settings S1,S2,S3,H] [--density target]
       (writes experiments/swap-v1-<S>-<from>-in-<to>.json)
"""
import argparse
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW / "scripts"))
sys.path.insert(0, str(FW))
import run_recipe as R  # noqa: E402
from make_arm_eval import resolve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default="S1,S2,S3,H")
    ap.add_argument("--density", default="target", help="one test density (low, target, high) or 'all'")
    a = ap.parse_args()
    for setting in a.settings.split(","):
        for src, dst in (("pibt", "lacam"), ("lacam", "pibt")):
            cands = {}
            for r in (1, 2, 3):
                run = f"v1-{setting}-{src}-r{r}"
                params = R.json.loads((FW / "runs" / f"v1-{setting}-{dst}-r{r}" / "args.json").read_text())["params"]
                p = resolve(run, "@sel")
                cands[f"{src}-r{r}-in-{dst}"] = R.M.candidate(dst, {f"{dst}.generator": p["source"]},
                                                              R.json.loads(params), run=run, key=p["key"],
                                                              role="program")
            spec = R._test_spec(f"swap-v1-{setting}-{src}-in-{dst}", setting, cands, 0)
            if a.density != "all":            # one density (target by default): about a third of the server time
                spec["groups"] = [g for g in spec["groups"] if g["setting"] == f"{setting}-{a.density}"]
                spec["sets"] = {k: spec["sets"][k] for g in spec["groups"] for k in g["sets"]}
                spec["candidates"] = {k: spec["candidates"][k] for g in spec["groups"] for k in g["candidates"]}
            R._write(spec)


if __name__ == "__main__":
    main()
