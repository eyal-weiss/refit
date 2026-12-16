#!/usr/bin/env python
"""Write a QD-MAPPER task-adversary config (fork: qd-mapper/config/tasks/) for any fleet and motion model on the fixed
32x32 warehouse, from the model-1 mixed-fleet template. Only the fleet, the motion model and the genotype size change.

    python scripts/make_task_config.py --shape mixed --agents 100 --motion translate4
    -> qd-mapper/config/tasks/advevolve_tasks_m1_mixed_n100.gin

Fleets (the density sweep's ratios): mixed = 2x2, 3x2, 1x1 in 4:2:8; squares = 2x2, 3x3, 1x1 in 4:2:8; 1x1 = all 1x1.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
FORK = FW.parent / "qd-mapper"
TEMPLATE = FORK / "config" / "tasks" / "advevolve_pibt_tasks_mixed_m1.gin"
MOTION = {"translate4": "m1", "forward_rotate": "m2", "forward_backward_rotate": "m2b"}


def fleet(shape: str, n: int) -> str:
    if shape == "1x1":
        return f"{n}x1x1"
    a, b = round(4 * n / 14), round(2 * n / 14)
    return f"{a}x2x2,{b}x{'3x2' if shape == 'mixed' else '3x3'},{n - a - b}x1x1"


def write(shape: str, n: int, motion: str) -> Path:
    s = TEMPLATE.read_text()
    f = fleet(shape, n)
    k = sum(int(part.split("x")[0]) for part in f.split(","))
    for pat, rep in ((r"^Manager\.sol_size = .*$", f"Manager.sol_size = {4 * k + 1}  # 4 * {k} agents + 1 (trailing hyperparameter)"),
                     (r"^WarehouseManager\.task_fleet = .*$", f"WarehouseManager.task_fleet = '{f}'  # {shape}, {k} agents"),
                     (r"^WarehouseManager\.task_motion = .*$", f"WarehouseManager.task_motion = '{motion}'")):
        s, n_sub = re.subn(pat, rep, s, flags=re.M)
        assert n_sub == 1, pat
    out = FORK / "config" / "tasks" / f"advevolve_tasks_{MOTION[motion]}_{shape}_n{k}.gin"
    out.write_text(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True, choices=["mixed", "squares", "1x1"])
    ap.add_argument("--agents", type=int, nargs="+", required=True)
    ap.add_argument("--motion", required=True, choices=sorted(MOTION))
    args = ap.parse_args()
    for n in args.agents:
        print(write(args.shape, n, args.motion).relative_to(FW.parent))


if __name__ == "__main__":
    main()
