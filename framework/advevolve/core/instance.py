"""Problem instances: a grid map, a fleet of rectangular agents, starts and goals.

JSON format (version 1)::

    {
      "format": "advevolve-instance/1",
      "name": "...",
      "semantics": {"following": true, "rotation_sweep": true},
      "map": {"width": W, "height": H, "rows": ["..@@..", ...]},   # rows[y][x]; '@','T','O' = obstacle
      "agents": [{"shape": {"length": 2, "width": 1}, "motion": "translate4",
                  "start": [x, y, h], "goal": [x, y, h_or_null]}, ...],
      "meta": {...}
    }

A goal heading of ``null`` means any heading is accepted at the goal.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import BodyShape, cells_at
from .motion import Pose, actions

OBSTACLE_CHARS = set("@TOW")
FORMAT = "advevolve-instance/1"


@dataclass(frozen=True)
class Semantics:
    """How simultaneous moves of two agents may interact within one timestep.

    following:      an agent may enter cells that another agent leaves in the
                    same step (the standard MAPF convention, generalised). If
                    False, each moving agent blocks its start and end cells for
                    the whole step.
    rotation_sweep: a turning agent occupies every cell its body sweeps. If
                    False, turning only occupies the start and end footprints.
    """

    following: bool = True
    rotation_sweep: bool = True

    def to_dict(self) -> dict:
        return {"following": self.following, "rotation_sweep": self.rotation_sweep}

    @staticmethod
    def from_dict(d: Optional[dict]) -> "Semantics":
        d = d or {}
        return Semantics(bool(d.get("following", True)), bool(d.get("rotation_sweep", True)))


@dataclass(frozen=True)
class AgentKind:
    """Everything about an agent except where it starts and ends."""

    shape: BodyShape
    motion: str = "translate4"

    def __post_init__(self) -> None:
        actions(self.motion)  # validates the name

    @property
    def name(self) -> str:
        return f"{self.shape.name}/{self.motion}"


@dataclass(frozen=True)
class Agent:
    kind: AgentKind
    start: Pose
    goal: Tuple[int, int, Optional[int]]

    def goal_matches(self, pose: Pose) -> bool:
        gx, gy, gh = self.goal
        return pose[0] == gx and pose[1] == gy and (gh is None or pose[2] == gh)


@dataclass
class Instance:
    grid: np.ndarray                 # bool array [H, W]; True = obstacle
    agents: List[Agent]
    semantics: Semantics = field(default_factory=Semantics)
    name: str = "unnamed"
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def height(self) -> int:
        return int(self.grid.shape[0])

    @property
    def width(self) -> int:
        return int(self.grid.shape[1])

    @property
    def n_agents(self) -> int:
        return len(self.agents)

    def kinds(self) -> List[AgentKind]:
        seen: Dict[AgentKind, None] = {}
        for a in self.agents:
            seen.setdefault(a.kind, None)
        return list(seen)

    def pose_free(self, kind: AgentKind, pose: Pose) -> bool:
        """True if the body fits on free in-bounds cells at this pose."""
        for (x, y) in cells_at(kind.shape, *pose):
            if not (0 <= x < self.width and 0 <= y < self.height) or self.grid[y, x]:
                return False
        return True

    # ---- serialisation -------------------------------------------------
    def to_dict(self) -> dict:
        rows = ["".join("@" if self.grid[y, x] else "." for x in range(self.width))
                for y in range(self.height)]
        return {
            "format": FORMAT,
            "name": self.name,
            "semantics": self.semantics.to_dict(),
            "map": {"width": self.width, "height": self.height, "rows": rows},
            "agents": [{"shape": a.kind.shape.to_dict(), "motion": a.kind.motion,
                        "start": list(a.start), "goal": list(a.goal)} for a in self.agents],
            "meta": self.meta,
        }

    @staticmethod
    def from_dict(d: dict) -> "Instance":
        if d.get("format", FORMAT) != FORMAT:
            raise ValueError(f"unsupported instance format {d.get('format')}")
        grid = grid_from_rows(d["map"]["rows"])
        agents = []
        for a in d["agents"]:
            kind = AgentKind(BodyShape.from_dict(a["shape"]), a.get("motion", "translate4"))
            s = tuple(int(v) for v in a["start"])
            g = a["goal"]
            goal = (int(g[0]), int(g[1]), None if len(g) < 3 or g[2] is None else int(g[2]))
            agents.append(Agent(kind, s, goal))
        return Instance(grid, agents, Semantics.from_dict(d.get("semantics")),
                        d.get("name", "unnamed"), d.get("meta", {}))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @staticmethod
    def load(path) -> "Instance":
        return Instance.from_dict(json.loads(Path(path).read_text()))

    def digest(self) -> str:
        """Content hash (ignores name and meta), used as a cache key."""
        d = self.to_dict()
        d.pop("name"), d.pop("meta")
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    def with_agents(self, agents: Sequence[Agent], name: Optional[str] = None) -> "Instance":
        return Instance(self.grid, list(agents), self.semantics, name or self.name, dict(self.meta))


def grid_from_rows(rows: Sequence[str]) -> np.ndarray:
    h, w = len(rows), max(len(r) for r in rows)
    grid = np.ones((h, w), dtype=bool)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            grid[y, x] = ch in OBSTACLE_CHARS
    return grid


def load_movingai_map(path) -> np.ndarray:
    """Read a MovingAI ``.map`` file into an obstacle grid."""
    lines = Path(path).read_text().splitlines()
    i = next(k for k, line in enumerate(lines) if line.strip() == "map")
    return grid_from_rows(lines[i + 1:])
