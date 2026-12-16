"""The read-only view of an instance that slot code receives.

Slot programs must only use the public attributes and methods documented in
``WORLD_API_DOC`` (the static check rejects access to ``_private`` names).
Dynamic state (current poses, candidate moves, current solution) is passed to
each slot as plain lists, tuples and dicts.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Dict, List, Tuple

from ..core.cspace import UNREACHABLE, Context

WORLD_API_DOC = """\
`view` (read-only, same for the whole run):
  view.n_agents, view.width, view.height        ints
  view.agents[i]   dict: id, length, width, area (cells), pivot (x, y) in body coordinates at heading 0,
                         motion ("translate4" | "forward_rotate" | ...), start (x, y, h),
                         goal (x, y, h or None), start_dist (steps from start to goal alone)
  view.free(x, y)            -> bool   cell is inside the map and not an obstacle
  view.dist(i, pose)         -> int    steps for agent i from pose (x, y, h) to its goal,
                                       ignoring other agents (>= view.INF if unreachable)
  view.fits(i, pose)         -> bool   agent i's body fits on free cells at pose
  view.cells(i, pose)        -> list of (x, y) cells covered by agent i's body at pose
  view.neighbours(i, pose)   -> list of poses reachable in one step on the empty map (incl. waiting)
  view.INF                   unreachable-distance threshold
Headings h: 0 = +x, 1 = +y, 2 = -x, 3 = -y. Poses are (x, y, h) tuples.
"""


class World:
    INF = int(UNREACHABLE)

    def __init__(self, ctx: Context):
        self._ctx = ctx
        self.n_agents = ctx.n
        self.width = ctx.W
        self.height = ctx.H
        agents: List[Dict] = []
        for i, a in enumerate(ctx.inst.agents):
            agents.append({
                "id": i,
                "length": a.kind.shape.length,
                "width": a.kind.shape.width,
                "area": a.kind.shape.area,
                "pivot": tuple(float(v) for v in a.kind.shape._pivot),
                "motion": a.kind.motion,
                "start": tuple(a.start),
                "goal": tuple(a.goal),
                "start_dist": int(ctx.dist[i][ctx.start[i]]),
            })
        # Read-only: slot code shares this object across calls within a run.
        self.agents = tuple(MappingProxyType(d) for d in agents)

    def free(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height and not self._ctx.inst.grid[y, x]

    def _pid(self, i: int, pose) -> int:
        sp = self._ctx.space[i]
        x, y, h = pose
        if not (0 <= x < sp.W and 0 <= y < sp.H) or not (0 <= h < 4):
            return -1
        return sp.pid(x, y, h)

    def dist(self, i: int, pose) -> int:
        p = self._pid(i, pose)
        if p < 0 or not self._ctx.space[i].is_valid(p):
            return self.INF
        return int(self._ctx.dist[i][p])

    def fits(self, i: int, pose) -> bool:
        p = self._pid(i, pose)
        return p >= 0 and self._ctx.space[i].is_valid(p)

    def cells(self, i: int, pose) -> List[Tuple[int, int]]:
        p = self._pid(i, pose)
        if p < 0:
            return []
        W = self.width
        return sorted((c % W, c // W) for c in self._ctx.space[i].cells(p))

    def neighbours(self, i: int, pose) -> List[Tuple[int, int, int]]:
        p = self._pid(i, pose)
        if p < 0 or not self._ctx.space[i].is_valid(p):
            return []
        sp = self._ctx.space[i]
        return [sp.pose(q) for q, _ in sp.succ(p)]
