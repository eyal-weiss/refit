"""Compiled configuration spaces: the planner-side view of an instance.

For every agent kind (shape + motion model) we compile the graph of poses that
fit on the map, with integer pose ids and flattened cell ids, so planners work
with ints and sets instead of geometry. This is the "resource" abstraction the
planners are written against:

    pose p          -> cells(p): frozenset of cell ids the body covers
    step p -> q     -> profile(p, q): (start cells, end cells, sweep cells | None, moving)

Model 3 (non-grid graphs, other shapes) only needs a different compiler that
produces the same pose graph and cell (resource) sets.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import footprint, rotation_sweep
from .instance import Agent, AgentKind, Instance, Semantics
from .motion import Pose, actions

UNREACHABLE = np.iinfo(np.int32).max // 2


class CSpace:
    """Pose graph of one agent kind on one map."""

    def __init__(self, grid: np.ndarray, kind: AgentKind, sem: Semantics):
        self.grid = grid
        self.kind = kind
        self.sem = sem
        self.H, self.W = grid.shape
        self.HW = self.H * self.W
        self.n_poses = 4 * self.HW
        self._acts = actions(kind.motion)
        free = ~grid
        self.valid = np.zeros((4, self.H, self.W), dtype=bool)
        for h in range(4):
            self.valid[h] = self._fits(free, footprint(kind.shape, h))
        self._turn_ok: Dict[Tuple[int, int], np.ndarray] = {}
        for h in range(4):
            for turn in (1, -1):
                ok = self.valid[h] & self.valid[(h + turn) % 4]
                if sem.rotation_sweep:
                    ok &= self._fits(free, rotation_sweep(kind.shape, h, turn))
                self._turn_ok[(h, turn)] = ok
        self._succ: Dict[int, List[Tuple[int, int]]] = {}
        self._cells: Dict[int, FrozenSet[int]] = {}
        self._sweep: Dict[Tuple[int, int], FrozenSet[int]] = {}
        self._dist: Dict[Tuple[int, int, Optional[int]], np.ndarray] = {}

    def _fits(self, free: np.ndarray, offsets: Sequence[Tuple[int, int]]) -> np.ndarray:
        """mask[y, x] = all cells (x+a, y+b) are inside the map and free."""
        H, W = self.H, self.W
        out = np.ones((H, W), dtype=bool)
        for a, b in offsets:
            shifted = np.zeros((H, W), dtype=bool)
            ys0, ys1 = max(0, -b), min(H, H - b)
            xs0, xs1 = max(0, -a), min(W, W - a)
            if ys0 < ys1 and xs0 < xs1:
                shifted[ys0:ys1, xs0:xs1] = free[ys0 + b:ys1 + b, xs0 + a:xs1 + a]
            out &= shifted
        return out

    # ---- pose ids --------------------------------------------------------
    def pid(self, x: int, y: int, h: int) -> int:
        return (h * self.H + y) * self.W + x

    def pose(self, pid: int) -> Pose:
        h, rem = divmod(pid, self.HW)
        y, x = divmod(rem, self.W)
        return (x, y, h)

    def is_valid(self, pid: int) -> bool:
        x, y, h = self.pose(pid)
        return bool(self.valid[h, y, x])

    def in_map(self, x: int, y: int) -> bool:
        return 0 <= x < self.W and 0 <= y < self.H

    # ---- cells -------------------------------------------------------------
    def cells(self, pid: int) -> FrozenSet[int]:
        c = self._cells.get(pid)
        if c is None:
            x, y, h = self.pose(pid)
            c = frozenset((y + b) * self.W + (x + a) for a, b in footprint(self.kind.shape, h))
            self._cells[pid] = c
        return c

    def sweep(self, pid: int, turn: int) -> FrozenSet[int]:
        key = (pid, turn)
        c = self._sweep.get(key)
        if c is None:
            x, y, h = self.pose(pid)
            c = frozenset((y + b) * self.W + (x + a) for a, b in rotation_sweep(self.kind.shape, h, turn))
            self._sweep[key] = c
        return c

    # ---- graph -------------------------------------------------------------
    def succ(self, pid: int) -> List[Tuple[int, int]]:
        """Valid successors as (next pid, turn); turn is 0 for wait/moves. Wait first."""
        s = self._succ.get(pid)
        if s is not None:
            return s
        x, y, h = self.pose(pid)
        out = []
        for act in self._acts:
            nx, ny, nh = act.apply((x, y, h))
            if not self.in_map(nx, ny):
                continue
            if act.turn:
                if self._turn_ok[(h, act.turn)][y, x]:
                    out.append((self.pid(nx, ny, nh), act.turn))
            elif self.valid[nh, ny, nx]:
                out.append((self.pid(nx, ny, nh), 0))
        self._succ[pid] = out
        return out

    def neighbours(self, pid: int) -> List[int]:
        return [q for q, _ in self.succ(pid)]

    def pred(self, pid: int) -> List[int]:
        """Valid predecessors (poses with a legal step into pid), excluding pid itself."""
        x, y, h = self.pose(pid)
        out = []
        for act in self._acts:
            if act.is_wait:
                continue
            px, py, ph = act.invert((x, y, h))
            if not self.in_map(px, py) or not self.valid[ph, py, px]:
                continue
            if act.turn and not self._turn_ok[(ph, act.turn)][py, px]:
                continue
            out.append(self.pid(px, py, ph))
        return out

    def profile(self, a: int, b: int) -> Tuple[FrozenSet[int], FrozenSet[int], Optional[FrozenSet[int]], bool]:
        """(start cells, end cells, sweep cells or None, moving) of the step a -> b."""
        if a == b:
            c = self.cells(a)
            return c, c, None, False
        sweep = None
        if self.sem.rotation_sweep:
            for q, turn in self.succ(a):
                if q == b:
                    if turn:
                        sweep = self.sweep(a, turn)
                    break
        return self.cells(a), self.cells(b), sweep, True

    def goal_pids(self, goal: Tuple[int, int, Optional[int]]) -> List[int]:
        gx, gy, gh = goal
        hs = range(4) if gh is None else (gh,)
        return [self.pid(gx, gy, h) for h in hs if self.in_map(gx, gy) and self.valid[h, gy, gx]]

    def dist_to(self, goal: Tuple[int, int, Optional[int]]) -> np.ndarray:
        """Steps from every pose to the goal (reverse BFS); UNREACHABLE if none."""
        key = tuple(goal)
        d = self._dist.get(key)
        if d is not None:
            return d
        d = np.full(self.n_poses, UNREACHABLE, dtype=np.int32)
        q = deque()
        for g in self.goal_pids(goal):
            d[g] = 0
            q.append(g)
        while q:
            u = q.popleft()
            du = d[u] + 1
            for v in self.pred(u):
                if d[v] > du:
                    d[v] = du
                    q.append(v)
        self._dist[key] = d
        return d

    def component(self, pid: int) -> np.ndarray:
        """Boolean mask of poses reachable from pid (forward BFS)."""
        seen = np.zeros(self.n_poses, dtype=bool)
        seen[pid] = True
        q = deque([pid])
        while q:
            u = q.popleft()
            for v, _ in self.succ(u):
                if not seen[v]:
                    seen[v] = True
                    q.append(v)
        return seen


class Context:
    """Everything planners need about one instance, compiled once."""

    def __init__(self, inst: Instance):
        self.inst = inst
        self.sem = inst.semantics
        self.n = inst.n_agents
        self.H, self.W = inst.grid.shape
        self.spaces: Dict[AgentKind, CSpace] = {k: CSpace(inst.grid, k, inst.semantics) for k in inst.kinds()}
        self.space: List[CSpace] = [self.spaces[a.kind] for a in inst.agents]
        self.start: List[int] = [self.space[i].pid(*a.start) for i, a in enumerate(inst.agents)]
        self.dist: List[np.ndarray] = [self.space[i].dist_to(a.goal) for i, a in enumerate(inst.agents)]
        self.goal_sets: List[FrozenSet[int]] = [frozenset(self.space[i].goal_pids(a.goal))
                                                for i, a in enumerate(inst.agents)]

    def at_goal(self, i: int, pid: int) -> bool:
        return pid in self.goal_sets[i]

    def h(self, i: int, pid: int) -> int:
        return int(self.dist[i][pid])

    def lower_bound_soc(self) -> int:
        return int(sum(self.dist[i][self.start[i]] for i in range(self.n)))

    def solvable_individually(self) -> List[int]:
        """Agents whose goal is unreachable even when alone."""
        return [i for i in range(self.n) if self.dist[i][self.start[i]] >= UNREACHABLE]

    def poses(self, i: int, pids: Sequence[int]) -> List[Pose]:
        """Poses of agent i along a sequence of its pose ids."""
        return [self.space[i].pose(p) for p in pids]

    def poses_all(self, Q: Sequence[int]) -> List[Pose]:
        """Poses of all agents in a joint configuration."""
        return [self.space[i].pose(p) for i, p in enumerate(Q)]
