"""The setting registry.

A setting is what a user of the tool brings (docs/using_the_tool.md): a motion model, the bodies and their pivots, and
the conflict rules. Everything setting-specific downstream is derived from one entry here: the fleet at a given size,
the semantics, the task generator (well-formed by default) and the setting's description in Claude's prompt, which
is generated rather than hand-written so a new setting needs no prompt text from a human.

    from advevolve.settings import SETTINGS
    s = SETTINGS["S2"]; s.fleet(40); s.task_space(grid, 40); s.description()
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .adversary.placement import Fleet
from .adversary.tasks import LargeAgentTaskSpace
from .core.instance import Semantics
from .core.motion import MOTION_MODELS, rotates

# Fleets by body family: counts in ratio 4:2:8 (as in the density sweep and every high-density run so far).
BODIES = {"mixed": ((2, 2), (3, 2), (1, 1)), "squares": ((2, 2), (3, 3), (1, 1)), "1x1": ((1, 1),)}


@dataclass(frozen=True)
class Setting:
    name: str
    title: str
    motion: str
    bodies: str = "mixed"
    pivot: Optional[str] = None          # a named pivot (adversary/placement.PIVOTS) for bodies larger than 1x1
    rotation_sweep: bool = True
    following: bool = True
    well_formed: bool = True
    held_out: bool = False               # no planner runs before recipe v1 is frozen (plan §6)
    # map types for testing only (decision D5; <date>: model 2 holds out rooms, since the tight warehouse cannot
    # host its fleet under the well-formed rule)
    held_out_maps: tuple = ("warehouse-tight", "scatter")

    def fleet(self, n: int) -> str:
        shapes = BODIES[self.bodies]
        if len(shapes) == 1:
            counts = [n]
        else:
            a, b = round(4 * n / 14), round(2 * n / 14)
            counts = [a, b, n - a - b]
        piv = f"@{self.pivot}" if self.pivot else ""
        return ",".join(f"{c}x{l}x{w}{piv if (l, w) != (1, 1) else ''}" for c, (l, w) in zip(counts, shapes))

    def mean_area(self) -> float:
        """Mean body area of the fleet mix (cells per agent)."""
        f = Fleet.parse(self.fleet(14), self.motion)
        return sum(e.count * e.length * e.width for e in f.entries) / f.n_agents

    def agents_for(self, coverage: float, free_cells: int) -> int:
        """Fleet size whose bodies cover `coverage` of a map's free cells."""
        return max(1, round(coverage * free_cells / self.mean_area()))

    def semantics(self) -> Semantics:
        return Semantics(following=self.following, rotation_sweep=self.rotation_sweep)

    def task_space(self, grid: np.ndarray, n: int) -> LargeAgentTaskSpace:
        return LargeAgentTaskSpace(np.asarray(grid, dtype=bool), Fleet.parse(self.fleet(n), self.motion),
                                   self.semantics(), well_formed=self.well_formed)

    def description(self) -> str:
        """The setting's paragraph in Claude's prompt (designer/prompts.py), generated from this entry."""
        names = {a.name for a in MOTION_MODELS[self.motion]}
        acts = []
        if {"+x", "+y", "-x", "-y"} <= names:
            acts.append("move one cell along +x, +y, -x or -y")
        if "forward" in names:
            acts.append("move one cell forward along its heading")
        if "backward" in names:
            acts.append("move one cell backward")
        if {"turn+", "turn-"} <= names:
            acts.append("turn 90 degrees left or right about its pivot")
        lines = [f"Motion ({self.motion}): each step an agent waits or does one of: " + "; ".join(acts) + "."]
        if not rotates(self.motion):
            lines.append("The heading never changes, so a body keeps its orientation all run.")
        elif self.rotation_sweep:
            lines.append("A turn occupies every cell the body sweeps while turning; next to walls a body may have no "
                         "room to turn.")
        else:
            lines.append("A turn happens in place and occupies only the body's own cells.")
        bodies = []
        for e in Fleet.parse(self.fleet(14), self.motion).entries:
            sh = e.kind.shape
            px, py = sh._pivot
            where = "its centre" if (px, py) == (sh.length / 2, sh.width / 2) else f"({px:g}, {py:g})"
            bodies.append(f"{sh.length}x{sh.width}" + (f" (pivot at {where})" if rotates(self.motion) else ""))
        lines.append("Bodies (length x width cells, length along the heading): " + ", ".join(bodies) +
                     (". Pivots are in body coordinates at heading 0, from the rear-right corner."
                      if rotates(self.motion) else "."))
        lines.append("An agent may enter a cell another agent leaves in the same step." if self.following else
                     "An agent may not enter a cell another agent occupies at the start of the step.")
        return "\n".join(lines)


SETTINGS: Dict[str, Setting] = {s.name: s for s in (
    Setting("S1", "model 1, mixed fleet", "translate4"),
    Setting("S2", "model 2 + backward, mixed fleet", "forward_backward_rotate", held_out_maps=("rooms", "scatter")),
    Setting("S3", "model 2 forward-only, mixed fleet", "forward_rotate", held_out_maps=("rooms", "scatter")),
    Setting("R", "model 1, squares (MD-PIBT's setting)", "translate4", bodies="squares"),
    Setting("H", "model 2 + backward, mixed fleet turning about a rear cell (held out)", "forward_backward_rotate",
            pivot="rear", held_out=True, held_out_maps=("rooms", "scatter")),
)}
