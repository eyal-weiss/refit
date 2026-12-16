"""Placing a fleet of rectangular agents on a map (starts and goals).

Starts are pairwise non-overlapping, goals are pairwise non-overlapping, and
every agent's goal is reachable from its start in its own configuration space
(so no agent is trivially stuck). Larger bodies are placed first.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set, Tuple

import numpy as np

from ..core.cspace import CSpace
from ..core.geometry import BodyShape
from ..core.instance import Agent, AgentKind, Instance, Semantics
from ..core.motion import rotates


# Named pivots for the fleet syntax (body coordinates at heading 0; core/geometry.py says which pivots are allowed).
PIVOTS = {"rear": (0.5, 0.5)}      # the centre of a rear corner cell: the body turns about one rear wheel (setting H)


@dataclass(frozen=True)
class FleetEntry:
    length: int
    width: int
    count: int
    motion: str = "translate4"
    pivot: Optional[Tuple[float, float]] = None

    @property
    def kind(self) -> AgentKind:
        pivot = self.pivot if self.length > 1 or self.width > 1 else None     # a 1x1 body only turns about its centre
        return AgentKind(BodyShape(self.length, self.width, pivot), self.motion)


@dataclass(frozen=True)
class Fleet:
    entries: Tuple[FleetEntry, ...]
    goal_heading_any: bool = True

    @property
    def n_agents(self) -> int:
        return sum(e.count for e in self.entries)

    def describe(self) -> str:
        return " + ".join(f"{e.count}x[{e.length}x{e.width}{'' if e.pivot is None else f' pivot {e.pivot}'} {e.motion}]"
                          for e in self.entries)

    @staticmethod
    def parse(text: str, motion: str = "translate4") -> "Fleet":
        """'4x2x2,6x1x1' -> four 2x2 and six 1x1 agents. A pivot follows '@': a name from PIVOTS ('4x2x2@rear') or
        body coordinates at heading 0 ('4x3x2@1:1'); without one, the body's default pivot."""
        entries = []
        for part in text.split(","):
            body, _, piv = part.strip().partition("@")
            c, l, w = (int(v) for v in body.split("x"))
            pivot = None
            if piv:
                pivot = PIVOTS[piv] if piv in PIVOTS else tuple(float(v) for v in piv.split(":"))
            entries.append(FleetEntry(l, w, c, motion, pivot))
        return Fleet(tuple(entries))


def place_fleet(grid: np.ndarray, fleet: Fleet, rng: random.Random, sem: Semantics = Semantics(),
                tries_per_agent: int = 200, name: str = "instance") -> Optional[Instance]:
    """Random starts and goals for the fleet, or None if placement fails."""
    kinds = []
    for e in fleet.entries:
        kinds += [e.kind] * e.count
    order = sorted(range(len(kinds)), key=lambda i: -kinds[i].shape.area)
    spaces = {k: CSpace(grid, k, sem) for k in set(kinds)}
    taken_s: Set[int] = set()
    taken_g: Set[int] = set()
    agents: List[Optional[Agent]] = [None] * len(kinds)
    for i in order:
        kind = kinds[i]
        sp = spaces[kind]
        headings = range(4) if rotates(kind.motion) else (0,)  # model 1: the shape fixes the orientation
        valid = [(x, y, h) for h in headings for y, x in zip(*np.nonzero(sp.valid[h]))]
        if not valid:
            return None
        placed = False
        for _ in range(tries_per_agent):
            s = valid[rng.randrange(len(valid))]
            if sp.cells(sp.pid(*s)) & taken_s:
                continue
            reach = sp.component(sp.pid(*s))
            for _ in range(tries_per_agent):
                g = valid[rng.randrange(len(valid))]
                gp = sp.pid(*g)
                if not reach[gp] or sp.cells(gp) & taken_g or g[:2] == s[:2]:
                    continue
                taken_s |= sp.cells(sp.pid(*s))
                taken_g |= sp.cells(gp)
                if rotates(kind.motion):
                    gh = None if fleet.goal_heading_any else int(g[2])
                else:
                    gh = int(s[2])
                agents[i] = Agent(kind, (int(s[0]), int(s[1]), int(s[2])), (int(g[0]), int(g[1]), gh))
                placed = True
                break
            if placed:
                break
        if not placed:
            return None
    return Instance(grid.copy(), list(agents), sem, name, {"fleet": fleet.describe()})


def random_instance(grid: np.ndarray, fleet: Fleet, seed: int, sem: Semantics = Semantics(),
                    attempts: int = 20, name: Optional[str] = None) -> Optional[Instance]:
    rng = random.Random(seed)
    for _ in range(attempts):
        inst = place_fleet(grid, fleet, rng, sem, name=name or f"seed{seed}")
        if inst is not None:
            return inst
    return None
