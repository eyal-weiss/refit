#!/usr/bin/env python
"""Check on the selection rule: each run's most-covering program on validation, tested on the
same sets as the recipe's test. The rule's choice stays the main row; this is a labelled extra row. No Claude calls.

    python scripts/make_cov_row.py --runs v1-S3-pibt-r1,v1-S3-pibt-r2,v1-S3-pibt-r3 --name test-v1-S3-pibt-cov

Programs are labelled with run "v1+cov-<setting>-<family>-r<k>", so scripts/table_report.py shows them as the row
"tool: <family>+cov". The most-covering program is select_final.choose's second value (the first in candidate order
wins a tie: the seed, then the round champions).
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
from select_final import choose  # noqa: E402


def most_covering(run: str) -> dict:
    res = json.loads((FW / "runs" / "exp" / f"sel-{run}" / "results.json").read_text())
    meta = res["spec_meta"]["runs"][run]
    progs = [lab for lab, c in res["candidates"].items() if c["meta"].get("run") == run]
    recs = {lab: {} for lab in progs}
    for lab in progs:
        for s in meta["val_sets"]:
            recs[lab].update(res["records"].get(lab, {}).get(s, {}))
    val = [i for s in meta["val_sets"] for i in res["sets"][s]]
    chosen, best, stats = choose(progs, recs, val)
    key = res["candidates"][best]["meta"]["key"]
    des = json.loads((FW / "runs" / run / "designer" / "designer.json").read_text())
    p = next(p for p in des["programs"] if p["key"] == key)
    print(f"{run}: most-covering {key[:8]} ({stats[best]['solved']}/{len(val)}); "
          f"rule's choice {res['candidates'][chosen]['meta']['key'][:8]} ({stats[chosen]['solved']}/{len(val)})")
    return {"key": key, "source": p["source"], "family": des["family"], "slot": des["slot"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    cands, setting = {}, None
    for run in a.runs.split(","):
        args = json.loads((FW / "runs" / run / "args.json").read_text())
        setting = setting or args["setting"]
        if args["setting"] != setting:
            raise SystemExit("one setting per test spec")
        p = most_covering(run)
        tag = "v1+cov" + run[2:] if run.startswith("v1") else run + "+cov"   # v1-S2.. -> v1+cov-S2.., v1+transfer-.. -> v1+cov+transfer-..
        cands[tag] = M.candidate(p["family"], {p["slot"]: p["source"]}, json.loads(args["params"]), run=tag,
                                 key=p["key"], role="program")
    spec = _test_spec(a.name, setting, cands)
    spec["kind"] = "recipe-test-cov"
    _write(spec)


if __name__ == "__main__":
    main()
