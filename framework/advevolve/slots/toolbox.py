"""The toolbox: the host's fast planning primitives, offered to slot code as `view.toolbox`.

Evolved PIBT steps re-implemented reservation tables and space-time A* in Python (docs/analysis_currA_step.md), which
is slow at high density. With the planner parameter ``toolbox: true`` the host exposes its own versions (C++ when
built, planners/native.py; the Python reference otherwise) behind a guarded facade:

- every argument is checked in Python first (agent index, pose on the map and valid for the agent's body, paths made
  of legal moves, bounded lengths and caps), so slot code cannot crash the native core;
- searches stop at the run's time budget (the host's deadline), so a slow program times out as before;
- a table is owned by the slot code (keep it in module state); the host never reads it, and validity of the plan is
  checked by the host as always.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from ..core.cspace import Context

TOOLBOX_DOC = """\
`view.toolbox` (fast planning primitives of the host, C++; use them instead of writing your own reservation table or
space-time search):
  tb = view.toolbox
  table = tb.new_table()        an empty space-time reservation table; keep it in module state if you reuse it.
                                Time t counts steps from when YOU decide (e.g. table built at timestep step.time = T:
                                its t = 0 is timestep T); bodies, turn sweeps and following are modelled exactly.
  table.add_path(i, poses)      reserve agent i's poses [p0, p1, ...] at t = 0, 1, ...; consecutive poses must be equal
                                (wait) or one legal move apart; the agent stays at the last pose for good (parked)
  table.hold(i, pose, k)        reserve agent i standing at `pose` for t = 0 .. k-1
  table.path(i, start, cap=20000)  shortest space-time path (list of poses from `start` at t = 0 to agent i's goal, where
                                it can then stay for good) avoiding everything reserved, or None (no path within the
                                horizon, the expansion cap, or the run's time budget). Cost grows with the cap.
  table.step_ok(i, a, b, t)     can agent i move from pose a to pose b between t and t + 1 without conflicts?
  table.occupant(t, x, y)       agent reserved on cell (x, y) at time t, or None
Invalid arguments raise ValueError (the host then uses the baseline for that call).
"""


class PlanTable:
    MAX_PATH = 5000
    MAX_HOLD = 10000
    MAX_CAP = 1_000_000

    def __init__(self, ctx: Context, budget):
        from ..planners.common import new_reservations
        self._ctx, self._budget = ctx, budget
        self._res = new_reservations(ctx)

    def _agent(self, i) -> int:
        if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < self._ctx.n:
            raise ValueError(f"agent index {i!r} out of range")
        return i

    def _pid(self, i: int, pose) -> int:
        try:
            x, y, h = (int(v) for v in pose)
        except (TypeError, ValueError):
            raise ValueError(f"pose {pose!r} is not (x, y, h)") from None
        sp = self._ctx.space[i]
        if not (0 <= x < self._ctx.W and 0 <= y < self._ctx.H and 0 <= h < 4):
            raise ValueError(f"pose {pose!r} is off the map")
        p = sp.pid(x, y, h)
        if not bool(sp.valid.reshape(-1)[p]):
            raise ValueError(f"agent {i}'s body does not fit at {pose!r}")
        return p

    def add_path(self, i, poses: Sequence) -> None:
        i = self._agent(i)
        if not 1 <= len(poses) <= self.MAX_PATH:
            raise ValueError("a path has 1 to 5000 poses")
        pids = [self._pid(i, p) for p in poses]
        sp = self._ctx.space[i]
        for a, b in zip(pids, pids[1:]):
            if a != b and b not in {q for q, _ in sp.succ(a)}:
                raise ValueError(f"{sp.pose(a)} -> {sp.pose(b)} is not a legal move of agent {i}")
        self._res.add_path(i, pids)

    def hold(self, i, pose, k) -> None:
        i = self._agent(i)
        if not isinstance(k, int) or not 0 <= k <= self.MAX_HOLD:
            raise ValueError("k must be an int in 0..10000")
        self._res.hold(i, self._pid(i, pose), k)

    def path(self, i, start, cap: int = 20000) -> Optional[List[Tuple[int, int, int]]]:
        from ..planners.common import space_time_astar
        i = self._agent(i)
        cap = int(cap)
        if not 1 <= cap <= self.MAX_CAP:
            raise ValueError("cap must be in 1..1000000")
        p = space_time_astar(self._ctx, i, self._res, self._budget, max_expansions=cap, start=self._pid(i, start))
        if p is None:
            return None
        sp = self._ctx.space[i]
        return [tuple(int(v) for v in sp.pose(q)) for q in p]

    def step_ok(self, i, a, b, t) -> bool:
        i = self._agent(i)
        if not isinstance(t, int) or t < 0:
            raise ValueError("t must be a non-negative int")
        pa, pb = self._pid(i, a), self._pid(i, b)
        if pa != pb and pb not in {q for q, _ in self._ctx.space[i].succ(pa)}:
            raise ValueError("not a legal move")
        return bool(self._res.step_ok(i, pa, pb, t))

    def occupant(self, t, x, y) -> Optional[int]:
        if not (isinstance(t, int) and t >= 0 and 0 <= int(x) < self._ctx.W and 0 <= int(y) < self._ctx.H):
            raise ValueError("bad time or cell")
        return self._res.occupant(t, int(y) * self._ctx.W + int(x))


class Toolbox:
    def __init__(self, ctx: Context, budget):
        self._ctx, self._budget = ctx, budget
        from ..planners import native
        self.native = native.available()

    def new_table(self) -> PlanTable:
        return PlanTable(self._ctx, self._budget)
