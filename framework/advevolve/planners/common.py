"""Building blocks shared by the planner families.

* :class:`Reservations` + :func:`space_time_astar` — single-agent planning
  against already-planned agents (prioritized planning, LNS repair).
* :class:`JointStep` — incremental construction of one joint step with
  conflict checks and undo (PIBT-style generators inside PIBT and LaCAM).
* :func:`step_valid` — host-side check of a joint step proposed by slot code.

All of them implement the semantics of :mod:`advevolve.core.collision` on
integer pose ids and cell ids from :mod:`advevolve.core.cspace`.
"""
from __future__ import annotations

import heapq
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from ..core.cspace import UNREACHABLE, Context

_EMPTY: FrozenSet[int] = frozenset()


class Budget:
    """Wall-clock deadline shared by a planner run."""

    def __init__(self, seconds: float):
        self.t0 = time.perf_counter()
        self.deadline = self.t0 + seconds

    def expired(self) -> bool:
        return time.perf_counter() > self.deadline

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def remaining(self) -> float:
        return max(0.0, self.deadline - time.perf_counter())


# --------------------------------------------------------------------------
# Space-time reservations (one agent at a time)
# --------------------------------------------------------------------------
class Reservations:
    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.following = ctx.sem.following
        self.occ: List[Dict[int, int]] = []        # occ[t][cell] = agent at time t
        self.sweep: List[Dict[int, int]] = []      # sweep[t][cell] = agent turning in step t -> t+1
        self.touch: List[Dict[int, int]] = []      # touch[t][cell] = agent touching cell in step t -> t+1
        self.moves: List[Dict[int, FrozenSet[int]]] = []  # moves[t][agent] = end cells, for moving agents
        self.parked: Dict[int, Tuple[int, int]] = {}      # cell -> (agent, from time), forever
        self.last_use: Dict[int, int] = defaultdict(lambda: -1)
        self.paths: Dict[int, List[int]] = {}

    def _grow(self, t: int) -> None:
        while len(self.occ) <= t:
            self.occ.append({})
            self.sweep.append({})
            self.touch.append({})
            self.moves.append({})

    @property
    def horizon(self) -> int:
        return len(self.occ)

    def add_path(self, i: int, path: Sequence[int]) -> None:
        sp = self.ctx.space[i]
        self._grow(len(path))
        lu = self.last_use
        for t, p in enumerate(path):
            for c in sp.cells(p):
                self.occ[t][c] = i
                if t > lu[c]:
                    lu[c] = t
        for t in range(len(path) - 1):
            start, end, sw, moving = sp.profile(path[t], path[t + 1])
            if moving:
                self.moves[t][i] = end
            if sw:
                for c in sw:
                    self.sweep[t][c] = i
                    if t > lu[c]:
                        lu[c] = t
            for c in (start | end | (sw or _EMPTY)):
                self.touch[t][c] = i
        tf = len(path) - 1
        for c in sp.cells(path[-1]):
            self.parked[c] = (i, tf)
        self.paths[i] = list(path)

    def occupant(self, t: int, c: int) -> Optional[int]:
        if t < len(self.occ):
            a = self.occ[t].get(c)
            if a is not None:
                return a
        pk = self.parked.get(c)
        if pk is not None and t >= pk[1]:
            return pk[0]
        return None

    def _toucher(self, t: int, c: int) -> Optional[int]:
        if t < len(self.touch):
            a = self.touch[t].get(c)
            if a is not None:
                return a
        pk = self.parked.get(c)
        if pk is not None and t >= pk[1]:
            return pk[0]
        return None

    def step_ok(self, i: int, a: int, b: int, t: int) -> bool:
        """May agent i step a -> b during step t -> t+1?"""
        start, end, sw, moving = self.ctx.space[i].profile(a, b)
        if not self.following:
            for c in (start | end | (sw or _EMPTY)):
                j = self._toucher(t, c)
                if j is not None and j != i:
                    return False
            return True
        for c in end:
            j = self.occupant(t + 1, c)
            if j is not None and j != i:
                return False
        in_range = t < len(self.occ)
        if moving and in_range:
            for c in end:
                j = self.occ[t].get(c)
                if j is not None and j != i:
                    e = self.moves[t].get(j)
                    if e is not None and e & start:
                        return False
        if sw:
            for c in sw:
                for j in (self.occupant(t, c), self.occupant(t + 1, c),
                          self.sweep[t].get(c) if in_range else None):
                    if j is not None and j != i:
                        return False
        if in_range and self.sweep[t]:
            sweep_t = self.sweep[t]
            for c in (start | end):
                j = sweep_t.get(c)
                if j is not None and j != i:
                    return False
        return True

    def hold(self, i: int, pid: int, k: int) -> None:
        """Reserve agent i's cells at pose pid for the first k timesteps (pp_pibt: an agent left without a plan
        stands still until the next retry, and later agents avoid it)."""
        self._grow(k)
        for c in self.ctx.space[i].cells(pid):
            for t in range(k):
                self.occ[t].setdefault(c, i)
                if t > self.last_use[c]:
                    self.last_use[c] = t

    def can_park(self, i: int, p: int, t: int) -> bool:
        """May agent i stop at pose p from time t onward without future conflicts?"""
        lu = self.last_use
        for c in self.ctx.space[i].cells(p):
            pk = self.parked.get(c)
            if pk is not None and pk[0] != i:
                return False
            if lu.get(c, -1) >= t:
                return False
        return True


def new_reservations(ctx: Context):
    """A reservation table: the native (C++) one when built and not disabled (ADVEVOLVE_NATIVE=0), else Python."""
    from . import native
    return native.NativeReservations(ctx) if native.available() else Reservations(ctx)


def space_time_astar(ctx: Context, i: int, res: Reservations, budget: Budget,
                     max_expansions: int = 200_000, extra_horizon: Optional[int] = None,
                     start: Optional[int] = None) -> Optional[List[int]]:
    """Shortest (sum-of-costs) path for agent i that avoids the reservations.

    Returns pose ids from t = 0 (at ``start``, default the agent's start pose) up to the time the agent parks at
    its goal. With native reservations (`new_reservations`), the C++ port runs the same search.
    """
    if getattr(res, "native", False):
        return res.astar(i, ctx.start[i] if start is None else start, budget.remaining(), max_expansions, extra_horizon)
    sp, dist = ctx.space[i], ctx.dist[i]
    s = ctx.start[i] if start is None else start
    if dist[s] >= UNREACHABLE:
        return None
    if extra_horizon is None:
        extra_horizon = 4 * (int(dist[s]) + 10)
    t_max = res.horizon + extra_horizon
    open_heap: List[Tuple[int, int, int, int]] = [(int(dist[s]), 0, s, 0)]  # (f, -g, pid, t)
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    closed = set()
    expansions = 0
    while open_heap:
        f, neg_g, p, t = heapq.heappop(open_heap)
        if (p, t) in closed:
            continue
        closed.add((p, t))
        expansions += 1
        if expansions > max_expansions or (expansions & 1023 == 0 and budget.expired()):
            return None
        if p in ctx.goal_sets[i] and res.can_park(i, p, t):
            path = [p]
            key = (p, t)
            while key in parent:
                key = parent[key]
                path.append(key[0])
            return path[::-1]
        if t >= t_max:
            continue
        for q, _ in sp.succ(p):
            if (q, t + 1) in closed:
                continue
            dq = dist[q]
            if dq >= UNREACHABLE or not res.step_ok(i, p, q, t):
                continue
            parent.setdefault((q, t + 1), (p, t))
            heapq.heappush(open_heap, (t + 1 + int(dq), -(t + 1), q, t + 1))
    return None


# --------------------------------------------------------------------------
# One joint step, built incrementally (PIBT-style)
# --------------------------------------------------------------------------
@dataclass
class _Prof:
    start: FrozenSet[int]
    end: FrozenSet[int]
    sweep: Optional[FrozenSet[int]]
    moving: bool
    reserve: FrozenSet[int] = _EMPTY


class JointStep:
    """Assign next poses to agents one at a time, with conflict checks and undo."""

    def __init__(self, ctx: Context, Q: Sequence[int]):
        self.ctx = ctx
        self.Q = Q
        self.following = ctx.sem.following
        self.cur: Dict[int, int] = {}
        for i, p in enumerate(Q):
            for c in ctx.space[i].cells(p):
                self.cur[c] = i
        self.nxt: Dict[int, int] = {}
        self.swp: Dict[int, int] = {}
        self.tch: Dict[int, int] = {}
        self.assign: List[Optional[int]] = [None] * len(Q)
        self.prof: List[Optional[_Prof]] = [None] * len(Q)
        self.log: List[int] = []
        self.checks = 0

    def check(self, i: int, b: int, sweep_blockers: Optional[List[int]] = None) -> Tuple[bool, List[int]]:
        """Is Q[i] -> b compatible with the agents assigned so far?

        Returns (ok, blockers): blockers are unassigned agents whose current
        cells i would enter; they must move away for the step to be valid.
        If ``sweep_blockers`` is a list, unassigned agents standing in the
        sweep of a turn are appended to it instead of failing the check (the
        caller can then clear them first; see PIBTGenerator).
        """
        self.checks += 1
        start, end, sw, moving = self.ctx.space[i].profile(self.Q[i], b)

        def fail() -> Tuple[bool, List[int]]:
            if sweep_blockers is not None:
                del sweep_blockers[:]   # a hard conflict: clearing the sweep would not help
            return False, []

        if not self.following:
            for c in (start | end | (sw or _EMPTY)):
                j = self.tch.get(c)
                if j is not None and j != i:
                    return fail()
                j = self.cur.get(c)
                if j is not None and j != i:
                    return fail()
            return True, []
        blockers = []
        for c in end:
            j = self.nxt.get(c)
            if j is not None and j != i:
                return fail()
            j = self.cur.get(c)
            if j is not None and j != i:
                pj = self.prof[j]
                if pj is None:
                    if j not in blockers:
                        blockers.append(j)
                elif pj.moving and pj.end & start:
                    return fail()   # swap
        if sw:
            for c in sw:
                j = self.cur.get(c)
                if j is not None and j != i:
                    if sweep_blockers is not None and self.prof[j] is None:
                        if j not in sweep_blockers:
                            sweep_blockers.append(j)
                    else:
                        return fail()
                for d in (self.nxt, self.swp):
                    j = d.get(c)
                    if j is not None and j != i:
                        return fail()
        if self.swp:
            for c in (start | end):
                j = self.swp.get(c)
                if j is not None and j != i:
                    return fail()
        if sweep_blockers:
            return False, blockers
        return True, blockers

    def do_assign(self, i: int, b: int, reserve: FrozenSet[int] = _EMPTY) -> None:
        """Assign Q[i] -> b. ``reserve``: extra cells no other agent may end on this step."""
        start, end, sw, moving = self.ctx.space[i].profile(self.Q[i], b)
        self.assign[i] = b
        self.prof[i] = _Prof(start, end, sw, moving, reserve)
        for c in end:
            self.nxt[c] = i
        for c in reserve:
            self.nxt.setdefault(c, i)
        if sw:
            for c in sw:
                self.swp[c] = i
        if not self.following:
            for c in (start | end | (sw or _EMPTY)):
                self.tch[c] = i
        self.log.append(i)

    def mark(self) -> int:
        return len(self.log)

    def undo(self, mark: int) -> None:
        while len(self.log) > mark:
            i = self.log.pop()
            pr = self.prof[i]
            for c in pr.end | pr.reserve:
                if self.nxt.get(c) == i:
                    del self.nxt[c]
            if pr.sweep:
                for c in pr.sweep:
                    if self.swp.get(c) == i:
                        del self.swp[c]
            if not self.following:
                for c in (pr.start | pr.end | (pr.sweep or _EMPTY)):
                    if self.tch.get(c) == i:
                        del self.tch[c]
            self.assign[i] = None
            self.prof[i] = None

    def result(self) -> Optional[List[int]]:
        if any(a is None for a in self.assign):
            return None
        return list(self.assign)


def _profiles_conflict(a, b, following: bool) -> bool:
    sa, ea, wa, ma = a
    sb, eb, wb, mb = b
    if not following:
        return bool((sa | ea | (wa or _EMPTY)) & (sb | eb | (wb or _EMPTY)))
    if ea & eb:
        return True
    if ma and mb and ea & sb and eb & sa:
        return True
    if wa and wa & (sb | eb | (wb or _EMPTY)):
        return True
    if wb and wb & (sa | ea | (wa or _EMPTY)):
        return True
    return False


def step_valid(ctx: Context, Q: Sequence[int], Qn: Sequence[int]) -> bool:
    """Host-side check that Q -> Qn is a legal, conflict-free joint step."""
    if len(Qn) != len(Q):
        return False
    profs = []
    for i, (a, b) in enumerate(zip(Q, Qn)):
        if b != a and b not in ctx.space[i].neighbours(a):
            return False
        profs.append(ctx.space[i].profile(a, b))
    by_cell: Dict[int, List[int]] = defaultdict(list)
    for i, (s, e, w, _) in enumerate(profs):
        for c in (s | e | (w or _EMPTY)):
            by_cell[c].append(i)
    seen = set()
    for idx in by_cell.values():
        for k in range(len(idx)):
            for m in range(k + 1, len(idx)):
                pair = (idx[k], idx[m])
                if pair in seen:
                    continue
                seen.add(pair)
                if _profiles_conflict(profs[pair[0]], profs[pair[1]], ctx.sem.following):
                    return False
    return True
