#!/usr/bin/env python
"""Ablation "the LLM itself" (plan_table_v1.md §8): the port with automatic parameter tuning only, no code changes.
Tested on the recipe-v1 test suite, so it merges with the table. No Claude calls.

    python scripts/make_port_tuned.py --pick tune_pick_port.json --family pibt --setting S1 --name test-v1-S1-porttuned

`--pick` is the stage-2 output of scripts/tune_baseline.py ({setting: params}). If the defaults win, the tuned port is
the port; the spec is still written (a re-test of the port, cheap), so a pipeline step that runs it never waits on a
missing file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402
from run_recipe import _test_spec, _write  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--setting", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    params = json.loads(Path(a.pick).read_text()).get(a.setting)
    if params is None:
        raise SystemExit(f"{a.setting}: no pick in {a.pick}")
    if not params:
        print(f"{a.setting}: the defaults win; the tuned port is the port (writing a re-test of it)")
    cands = {f"port-{a.family}-tuned": M.candidate(a.family, {}, params, role="baseline")}
    spec = _test_spec(a.name, a.setting, cands)
    spec["kind"] = "recipe-test-port-tuned"
    spec["tuned_params"] = params
    _write(spec)


if __name__ == "__main__":
    main()
