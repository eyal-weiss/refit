"""Feasibility of task sets for turning bodies.

In model 2 a turn occupies every cell the body sweeps, so next to a wall or shelf an agent may be unable to turn. An
agent that cannot turn anywhere it can reach drives back and forth along one line ("rail-bound"); two such agents that
must pass each other on the same line make a task set unsolvable.

- ``turnable_mask(space)``: the poses from which an agent of that kind, alone on the map, can reach all four headings.
  Computed once per kind from the strongly connected components of the pose graph, so it also covers forward-only
  motion (directed reachability).
- ``proven_stuck_pair(ctx, R1)``: a sound sufficient condition for unsolvability (two non-turning agents on parallel
  lines whose bodies overlap across the line and whose order along it must swap). Confirmed by a complete solver on
  189 flagged pairs (scripts/rail_pair_check.py).

The well-formed task generator (adversary/tasks.py, ``well_formed=True``) places starts and goals only on turnable
poses and keeps ``proven_stuck_pair`` as a safety net, which by construction should never fire.
"""
from __future__ import annotations

import collections
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..core.cspace import Context, CSpace


def reach(sp: CSpace, start: int) -> set:
    """Poses an agent of this space can reach from `start`, alone on the map."""
    seen = {start}
    q = collections.deque([start])
    while q:
        p = q.popleft()
        for nq, _ in sp.succ(p):
            if nq not in seen:
                seen.add(nq)
                q.append(nq)
    return seen


def _sccs(nodes: List[int], succ) -> List[List[int]]:
    """Strongly connected components (iterative Tarjan), in reverse topological order: every component is listed
    after all components it can reach."""
    index: Dict[int, int] = {}
    low: Dict[int, int] = {}
    on_stack = set()
    stack: List[int] = []
    comps: List[List[int]] = []
    counter = 0
    for root in nodes:
        if root in index:
            continue
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        work = [(root, iter(succ(root)))]
        while work:
            v, it = work[-1]
            pushed = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    work.append((w, iter(succ(w))))
                    pushed = True
                    break
                if w in on_stack:
                    low[v] = min(low[v], index[w])
            if pushed:
                continue
            work.pop()
            if work:
                u = work[-1][0]
                low[u] = min(low[u], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                comps.append(comp)
    return comps


def turnable_mask(sp: CSpace) -> np.ndarray:
    """Boolean mask over pose ids: True where the agent, alone, can reach poses of all four headings."""
    valid = [int(p) for p in np.flatnonzero(sp.valid.reshape(-1))]
    succ = lambda p: [q for q, _ in sp.succ(p) if q != p]
    comps = _sccs(valid, succ)
    comp_of: Dict[int, int] = {}
    for c, members in enumerate(comps):
        for p in members:
            comp_of[p] = c
    reach_bits = [0] * len(comps)
    for c, members in enumerate(comps):          # successors' components come earlier in this order
        bits = 0
        for p in members:
            bits |= 1 << sp.pose(p)[2]
            for q in succ(p):
                d = comp_of[q]
                if d != c:
                    bits |= reach_bits[d]
        reach_bits[c] = bits
    mask = np.zeros(sp.n_poses, dtype=bool)
    for p, c in comp_of.items():
        mask[p] = reach_bits[c] == 0b1111
    return mask


def one_heading_reach(ctx: Context) -> Dict[int, set]:
    """{agent: reachable poses} for the agents that can never change heading."""
    R1 = {}
    for i in range(ctx.n):
        sp = ctx.space[i]
        R = reach(sp, ctx.start[i])
        if len({sp.pose(p)[2] for p in R}) == 1:
            R1[i] = R
    return R1


def proven_stuck_pair(ctx: Context, R1: Dict[int, set]) -> Optional[Tuple[int, int]]:
    """A sufficient condition for unsolvability: two agents that can never turn (one reachable heading) move along
    parallel lines (or one cannot move at all), their bodies overlap across the line, and their order along it must swap
    between start and goal. They can never pass each other (no turn, no side step), so no plan exists."""
    W = ctx.W
    info = {}
    for i, R in R1.items():
        sp = ctx.space[i]
        xs = {sp.pose(p)[0] for p in R}
        ys = {sp.pose(p)[1] for p in R}
        axis = "static" if len(R) == 1 else ("x" if len(ys) == 1 else ("y" if len(xs) == 1 else None))
        if axis is None:
            continue

        def box(p, sp=sp):
            c = sp.cells(p)
            cx = [q % W for q in c]
            cy = [q // W for q in c]
            return min(cx), max(cx), min(cy), max(cy)
        goal = next(p for p in R if p in ctx.goal_sets[i])
        info[i] = (axis, box(ctx.start[i]), box(goal))
    ids = sorted(info)
    for k, i in enumerate(ids):
        for j in ids[k + 1:]:
            ai, aj = info[i][0], info[j][0]
            if ai == aj == "static":
                continue
            axis = ai if ai != "static" else aj
            if aj not in (axis, "static") or ai not in (axis, "static"):
                continue
            lo, hi = (2, 3) if axis == "x" else (0, 1)     # across-line extent (constant along a rail) must overlap
            if info[i][1][hi] < info[j][1][lo] or info[j][1][hi] < info[i][1][lo]:
                continue
            a, b = (0, 1) if axis == "x" else (2, 3)

            def before(bi, bj):
                return bi[b] < bj[a]
            if before(info[i][1], info[j][1]) != before(info[i][2], info[j][2]):
                return i, j
    return None
