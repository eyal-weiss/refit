#!/usr/bin/env python
"""The large-agent LNS2 port (planners/lns2.py) as a baseline column of the recipe-v1 table (docs/plan_after_v1.md §1),
with its parameters tuned per setting (docs/metrics_reports/lns2_tuned_v1.json, written by tune_baseline.py --pick). Same
test sets as `run_recipe.py baselines`, so the results merge in scripts/table_report.py. No Claude calls.

    python scripts/make_lns2_baseline.py --setting S2 --name test-v1-S2-lns2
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

TUNED = FW.parent / "docs" / "metrics_reports" / "lns2_tuned_v1.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--per", type=int, default=0, help="smoke test only: sets per combination")
    ap.add_argument("--tuned", default=str(TUNED), help="the tuned parameters per setting (tune_baseline.py --pick)")
    a = ap.parse_args()
    params = json.loads(Path(a.tuned).read_text())[a.setting]
    cands = {"lns2-tuned": M.candidate("lns2", {}, params, role="baseline")}
    spec = _test_spec(a.name, a.setting, cands, a.per)
    spec["kind"] = "recipe-test-lns2"
    _write(spec)
    print(f"{a.setting}: lns2 params {params}")


if __name__ == "__main__":
    main()
