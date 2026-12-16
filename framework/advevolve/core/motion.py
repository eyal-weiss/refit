"""Motion models: which actions an agent can take from a pose.

* ``translate4`` (model 1): wait, or move one cell along +x, +y, -x, -y. The
  heading never changes.
* ``forward_rotate`` (model 2): wait, move one cell forward along the heading,
  or turn +-90 degrees in place about the pivot (the turn sweeps cells).
* ``forward_backward_rotate``: model 2 plus a backward move.
* ``omni_rotate``: model 1 moves plus turns, for robots that drive sideways.

Every action takes one timestep. A transition is described by the cells the
body covers at the start, at the end, and (for turns) while it sweeps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .geometry import HEADING_VECTORS

Pose = Tuple[int, int, int]  # (x, y, heading)


@dataclass(frozen=True)
class Action:
    name: str
    dx: int = 0          # world-frame translation; resolved from the heading for forward/backward
    dy: int = 0
    turn: int = 0        # +1 / -1 quarter turn, 0 for none
    relative: int = 0    # +1 forward, -1 backward, 0 world-frame

    @property
    def is_wait(self) -> bool:
        return self.dx == 0 and self.dy == 0 and self.turn == 0 and self.relative == 0

    def apply(self, pose: Pose) -> Pose:
        x, y, h = pose
        if self.relative:
            vx, vy = HEADING_VECTORS[h]
            return (x + self.relative * vx, y + self.relative * vy, h)
        return (x + self.dx, y + self.dy, (h + self.turn) % 4)

    def invert(self, pose: Pose) -> Pose:
        """Pose from which this action leads to ``pose``."""
        x, y, h = pose
        if self.relative:
            vx, vy = HEADING_VECTORS[h]
            return (x - self.relative * vx, y - self.relative * vy, h)
        return (x - self.dx, y - self.dy, (h - self.turn) % 4)


WAIT = Action("wait")
MOVES4 = (Action("+x", 1, 0), Action("+y", 0, 1), Action("-x", -1, 0), Action("-y", 0, -1))
FORWARD = Action("forward", relative=1)
BACKWARD = Action("backward", relative=-1)
TURN_L = Action("turn+", turn=1)
TURN_R = Action("turn-", turn=-1)

MOTION_MODELS = {
    "translate4": (WAIT,) + MOVES4,
    "forward_rotate": (WAIT, FORWARD, TURN_L, TURN_R),
    "forward_backward_rotate": (WAIT, FORWARD, BACKWARD, TURN_L, TURN_R),
    "omni_rotate": (WAIT,) + MOVES4 + (TURN_L, TURN_R),
}


def actions(motion: str) -> Tuple[Action, ...]:
    try:
        return MOTION_MODELS[motion]
    except KeyError:
        raise ValueError(f"unknown motion model {motion!r}; known: {sorted(MOTION_MODELS)}") from None


def rotates(motion: str) -> bool:
    return any(a.turn for a in actions(motion))


def action_between(motion: str, a: Pose, b: Pose) -> Optional[Action]:
    """The action that takes pose ``a`` to pose ``b`` in one step, if any."""
    for act in actions(motion):
        if act.apply(a) == tuple(b):
            return act
    return None


def neighbours(motion: str, pose: Pose) -> List[Tuple[Action, Pose]]:
    """Kinematic successors, ignoring the map and other agents."""
    return [(a, a.apply(pose)) for a in actions(motion)]
