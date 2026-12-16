"""Collision semantics for one timestep, shared by every planner and the validator.

Each agent's step is summarised as a :class:`Transition`: the cells its body
covers at the start, at the end, and (for a turn, when sweeps are on) the cells
it sweeps. Two transitions conflict according to :class:`Semantics`:

following = True (default; generalises the standard vertex/swap conventions)
    vertex  ends overlap
    swap    both agents move, and each one ends on cells the other starts on
    sweep   a turning agent's sweep meets the other's start, end or sweep cells
following = False
    any overlap between the cells the two agents touch during the step
    (start | end | sweep) is a conflict; no agent may enter vacated cells.

For 1x1 agents with ``translate4`` and following = True this is exactly the
standard vertex + swap conflict rule.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

from .geometry import cells_at, sweep_cells_at
from .instance import AgentKind, Semantics
from .motion import Pose, action_between

Cell = Tuple[int, int]
_EMPTY: FrozenSet[Cell] = frozenset()


@dataclass(frozen=True)
class Transition:
    start: FrozenSet[Cell]
    end: FrozenSet[Cell]
    sweep: Optional[FrozenSet[Cell]]
    moving: bool

    def touched(self) -> FrozenSet[Cell]:
        return self.start | self.end | (self.sweep or _EMPTY)


def make_transition(kind: AgentKind, a: Pose, b: Pose, sem: Semantics) -> Transition:
    """Transition for a legal single-step move from pose a to pose b."""
    act = action_between(kind.motion, a, b)
    if act is None:
        raise ValueError(f"{kind.name}: no single action from {a} to {b}")
    start = cells_at(kind.shape, *a)
    end = start if act.is_wait else cells_at(kind.shape, *b)
    sweep = sweep_cells_at(kind.shape, *a, act.turn) if (act.turn and sem.rotation_sweep) else None
    return Transition(start, end, sweep, moving=not act.is_wait)


def conflict(t1: Transition, t2: Transition, sem: Semantics) -> Optional[str]:
    """Conflict type between two agents' simultaneous transitions, or None."""
    if not sem.following:
        return "occupancy" if t1.touched() & t2.touched() else None
    if t1.end & t2.end:
        return "vertex"
    if t1.moving and t2.moving and (t1.end & t2.start) and (t2.end & t1.start):
        return "swap"
    if t1.sweep is not None and t1.sweep & (t2.start | t2.end | (t2.sweep or _EMPTY)):
        return "sweep"
    if t2.sweep is not None and t2.sweep & (t1.start | t1.end | (t1.sweep or _EMPTY)):
        return "sweep"
    return None


def candidate_pairs(transitions: Sequence[Transition]) -> Iterable[Tuple[int, int]]:
    """Pairs of agents whose touched cells intersect (a superset of conflicts)."""
    by_cell: Dict[Cell, List[int]] = defaultdict(list)
    for i, tr in enumerate(transitions):
        for c in tr.touched():
            by_cell[c].append(i)
    seen = set()
    for idx in by_cell.values():
        for k in range(len(idx)):
            for m in range(k + 1, len(idx)):
                p = (idx[k], idx[m])
                if p not in seen:
                    seen.add(p)
                    yield p


def step_conflicts(transitions: Sequence[Transition], sem: Semantics) -> List[Tuple[int, int, str]]:
    """All conflicting pairs in one joint step."""
    out = []
    for i, j in candidate_pairs(transitions):
        kind = conflict(transitions[i], transitions[j], sem)
        if kind:
            out.append((i, j, kind))
    return out


def static_ok(grid, cells: Iterable[Cell]) -> bool:
    """True if every cell is inside the map and obstacle-free."""
    h, w = grid.shape
    for (x, y) in cells:
        if not (0 <= x < w and 0 <= y < h) or grid[y, x]:
            return False
    return True
