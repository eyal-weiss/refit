"""Minimal counterexamples for the failure atlas (delta debugging on instances).

Given an instance on which a ``failing`` candidate does not solve but a
``reference`` candidate does, repeatedly try to make it smaller while that
stays true:

1. drop chunks of agents (ddmin: halves, then quarters, ... then single agents);
2. delete obstacle components (4-connected), largest first;
3. crop the map to the agents' bounding box plus a margin.

The result is usually a handful of agents on a small map, a picture a human can
read to name the mechanism that fails (and the start of an ablation).
"""
from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np
from scipy.ndimage import label

from ..core.cspace import Context
from ..core.geometry import cells_at
from ..core.instance import Agent, Instance
from ..core.plan import validate
from ..eval.candidate import Candidate
from ..planners import make_planner


def solves(cand: Candidate, inst: Instance, time_limit: float, seed: int = 0) -> bool:
    try:
        ctx = Context(inst)
    except Exception:  # noqa: BLE001 - an invalid shrunk instance is simply not interesting
        return False
    if ctx.solvable_individually():
        return False
    res = make_planner(cand.family, cand.sources_dict(), cand.params_dict(), seed=seed).solve(ctx, time_limit)
    return res.plan is not None and validate(inst, res.plan).valid


def _valid_instance(inst: Instance) -> bool:
    seen = set()
    for a in inst.agents:
        for pose in (a.start,):
            cells = cells_at(a.kind.shape, *pose)
            if cells & seen or not inst.pose_free(a.kind, pose):
                return False
            seen |= cells
    goals = set()
    for a in inst.agents:
        gx, gy, gh = a.goal
        h = gh if gh is not None else a.start[2]
        cells = cells_at(a.kind.shape, gx, gy, h)
        if cells & goals:
            return False
        goals |= cells
    return True


def shrink(inst: Instance, failing: Candidate, reference: Candidate, time_limit: float = 3.0,
           margin: int = 2, log: Optional[Callable[[str], None]] = None) -> Instance:
    log = log or (lambda s: None)

    def interesting(x: Instance) -> bool:
        return _valid_instance(x) and not solves(failing, x, time_limit) and solves(reference, x, time_limit)

    if not interesting(inst):
        raise ValueError("the instance is not a counterexample (failing solves it, or reference does not)")
    cur = inst
    # 1. agents (ddmin)
    k = 2
    while cur.n_agents > 1:
        n = cur.n_agents
        chunk = max(1, n // k)
        reduced = False
        for start in range(0, n, chunk):
            keep: List[Agent] = cur.agents[:start] + cur.agents[start + chunk:]
            if not keep:
                continue
            cand = cur.with_agents(keep)
            if interesting(cand):
                cur = cand
                log(f"agents: {n} -> {cur.n_agents}")
                k = max(2, k - 1)
                reduced = True
                break
        if not reduced:
            if chunk == 1:
                break
            k = min(n, 2 * k)
    # 2. obstacle components
    lab, m = label(cur.grid)
    sizes = sorted(((int((lab == j).sum()), j) for j in range(1, m + 1)), reverse=True)
    for _, j in sizes:
        g = cur.grid.copy()
        g[lab == j] = False
        cand = Instance(g, cur.agents, cur.semantics, cur.name, dict(cur.meta))
        if interesting(cand):
            cur = cand
    log(f"obstacle cells: {int(inst.grid.sum())} -> {int(cur.grid.sum())}")
    # 3. crop
    xs, ys = [], []
    for a in cur.agents:
        gx, gy, gh = a.goal
        for (x, y) in cells_at(a.kind.shape, *a.start) | cells_at(a.kind.shape, gx, gy, gh if gh is not None else a.start[2]):
            xs.append(x)
            ys.append(y)
    x0, x1 = max(0, min(xs) - margin), min(cur.width, max(xs) + margin + 1)
    y0, y1 = max(0, min(ys) - margin), min(cur.height, max(ys) + margin + 1)
    if (x0, y0, x1, y1) != (0, 0, cur.width, cur.height):
        moved = [Agent(a.kind, (a.start[0] - x0, a.start[1] - y0, a.start[2]),
                       (a.goal[0] - x0, a.goal[1] - y0, a.goal[2])) for a in cur.agents]
        cand = Instance(np.ascontiguousarray(cur.grid[y0:y1, x0:x1]), moved, cur.semantics, cur.name, dict(cur.meta))
        if interesting(cand):
            cur = cand
            log(f"cropped to {cur.width}x{cur.height}")
    cur.meta = {**cur.meta, "shrunk_from": inst.digest(), "failing": failing.key, "reference": reference.key}
    return cur
