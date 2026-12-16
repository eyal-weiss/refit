#!/usr/bin/env python
"""Published methods as baseline columns of the recipe-v1 table (plan_table_v1.md §2): MD-PIBT in R (its own setting:
squares, model 1), and the LayeredMAPF large-agent solvers (LA-CBS, LA-CBSH2-RTC, LA-LaCAM) in S1. Same test sets as
`run_recipe.py baselines`, so the results merge in scripts/table_report.py. No Claude calls.

    python scripts/make_published_baselines.py --setting S1 --name test-v1-S1-published
    python scripts/make_published_baselines.py --setting R --name test-v1-R-published [--per 2]   # --per: smoke test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402
from run_recipe import _test_spec, _write  # noqa: E402

PUBLISHED = {
    "R": {"md-pibt": M.REFS["mdpibt"]},
    "S1": {"la-cbs": ("lamapf", {"solver": "cbs"}), "la-cbsh2rtc": ("lamapf", {"solver": "cbsh2rtc"}),
           "la-lacam": ("lamapf", {"solver": "lacam"})},
}
# LA-MAPF in the settings with turns: the adapter plans in our exact
# semantics for every motion model and pivot, so the same three solvers run on a sample (--per 1) in S2, S3 and H.
for _s in ("S2", "S3", "H"):
    PUBLISHED[_s] = dict(PUBLISHED["S1"])


# The same solvers inside the author's instance decompositions (Layered LA-MAPF's bipartition, Break Loops), as in his
# papers; a sample first (--per 1: one instance per map type x structure x density), option (c).
DECOMPOSED = {"S1": {f"la-{d}-{s}": ("lamapf", {"solver": f"{d}-{s}"}) for d in ("bp", "bl") for s in ("cbs", "lacam")}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=sorted(PUBLISHED))
    ap.add_argument("--name", required=True)
    ap.add_argument("--per", type=int, default=0, help="smoke test only: sets per combination")
    ap.add_argument("--decomposed", action="store_true", help="LA-MAPF solvers inside the author's decompositions")
    a = ap.parse_args()
    table = DECOMPOSED if a.decomposed else PUBLISHED
    cands = {lab: M.candidate(fam, {}, params, role="baseline") for lab, (fam, params) in table[a.setting].items()}
    spec = _test_spec(a.name, a.setting, cands, a.per)
    spec["kind"] = "recipe-test-published"
    _write(spec)


if __name__ == "__main__":
    main()
