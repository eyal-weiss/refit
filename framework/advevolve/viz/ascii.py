"""Plain-text renderings of instances and runs, for LLM prompts and logs."""
from __future__ import annotations

import string
from typing import List, Optional, Sequence

from ..core.geometry import cells_at
from ..core.instance import Instance
from ..core.motion import Pose

_LABELS = string.ascii_uppercase + string.ascii_lowercase + string.digits


def render(inst: Instance, poses: Optional[Sequence[Pose]] = None, show_goals: bool = True,
           max_agents: int = len(_LABELS)) -> str:
    """Map with agents drawn as letters (upper case at ``poses``/starts, lower case at goals).

    '@' obstacle, '.' free, '+' overlap of goal footprints with something else.
    """
    H, W = inst.height, inst.width
    canvas: List[List[str]] = [["@" if inst.grid[y, x] else "." for x in range(W)] for y in range(H)]
    poses = poses or [a.start for a in inst.agents]
    if show_goals:
        for i, a in enumerate(inst.agents[:max_agents]):
            gx, gy, gh = a.goal
            h = gh if gh is not None else a.start[2]
            for (x, y) in cells_at(a.kind.shape, gx, gy, h):
                if 0 <= x < W and 0 <= y < H:
                    canvas[y][x] = _LABELS[i].lower() if canvas[y][x] == "." else "+"
    for i, p in enumerate(poses[:max_agents]):
        for (x, y) in cells_at(inst.agents[i].kind.shape, *p):
            if 0 <= x < W and 0 <= y < H:
                canvas[y][x] = _LABELS[i]
    return "\n".join("".join(r) for r in canvas)


def legend(inst: Instance, max_agents: int = len(_LABELS)) -> str:
    rows = []
    for i, a in enumerate(inst.agents[:max_agents]):
        rows.append(f"{_LABELS[i]}: {a.kind.shape.length}x{a.kind.shape.width} {a.kind.motion} "
                    f"start={tuple(a.start)} goal={tuple(a.goal)}")
    return "\n".join(rows)
