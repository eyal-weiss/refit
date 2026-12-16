#!/usr/bin/env python
"""Three-group solvability counts per landscape cell, from a results store (read-only).

    python scripts/solvability_groups.py runs/landscape-mixed [more stores ...]

For every cell of a bench_task_baselines.py store (instances named "bench-<motion>-<agents>-<k>"):
  n          task sets in the cell
  certified  solved by at least one planner run in the store (a validated plan: certainly solvable)
  unknown    solved by no run (solvability unknown; deciding it is intractable for large agents)
Prints one JSON object per store: {"<motion>|<agents>": {"n", "certified", "unknown"}}.
Any run in the store counts, whatever code version produced it: every plan passed the validator.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

NAME = re.compile(r"^bench-(?P<motion>[a-z0-9_]+)-(?P<agents>\d+)-\d+$")


def groups(store: Path) -> dict:
    cells = defaultdict(set)
    for p in (store / "instances").glob("*.json"):
        m = NAME.match(json.loads(p.read_text()).get("name", ""))
        if m:
            cells[f"{m['motion']}|{m['agents']}"].add(p.stem)
    db = sqlite3.connect(f"file:{store / 'results.sqlite'}?mode=ro", uri=True)
    solved = {iid for (iid,) in db.execute("SELECT DISTINCT instance FROM runs WHERE status = 'solved' AND valid = 1")}
    db.close()
    return {cell: {"n": len(iids), "certified": len(iids & solved), "unknown": len(iids - solved)}
            for cell, iids in sorted(cells.items(), key=lambda kv: (kv[0].split("|")[0], int(kv[0].split("|")[1])))}


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(json.dumps({"store": arg, "cells": groups(Path(arg))}, indent=1))
