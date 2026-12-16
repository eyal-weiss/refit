import numpy as np
import pytest

from advevolve.core.geometry import BodyShape
from advevolve.core.instance import Agent, AgentKind, Instance, Semantics
from advevolve.core.plan import Plan, validate

UNIT = AgentKind(BodyShape(1, 1), "translate4")
BIG = AgentKind(BodyShape(2, 2), "translate4")
UNIT_ROT = AgentKind(BodyShape(1, 1), "forward_rotate")


def inst(agents, h=6, w=6, following=True, sweep=True, obstacles=()):
    g = np.zeros((h, w), dtype=bool)
    for x, y in obstacles:
        g[y, x] = True
    return Instance(g, agents, Semantics(following, sweep))


def test_standard_mapf_vertex_and_swap():
    a = Agent(UNIT, (0, 0, 0), (1, 0, 0))
    b = Agent(UNIT, (1, 0, 0), (0, 0, 0))
    swap = Plan([[(0, 0, 0), (1, 0, 0)], [(1, 0, 0), (0, 0, 0)]])
    rep = validate(inst([a, b]), swap)
    assert not rep.valid and "swap" in rep.errors[0]
    c = Agent(UNIT, (0, 0, 0), (1, 1, 0))
    d = Agent(UNIT, (2, 1, 0), (1, 2, 0))
    # Both agents enter (1, 1) at t = 2.
    rep = validate(inst([c, d]), Plan([[(0, 0, 0), (1, 0, 0), (1, 1, 0)],
                                       [(2, 1, 0), (2, 1, 0), (1, 1, 0), (1, 2, 0)]]))
    assert not rep.valid and "vertex" in rep.errors[0]
    # Entering a cell its occupant leaves in the same step is "following": legal.
    rep = validate(inst([c, Agent(UNIT, (2, 1, 0), (2, 2, 0))]),
                   Plan([[(0, 0, 0), (1, 0, 0), (1, 1, 0)], [(2, 1, 0), (1, 1, 0), (1, 2, 0), (2, 2, 0)]]))
    assert rep.valid


def test_following_allowed_only_with_following_semantics():
    a = Agent(UNIT, (0, 0, 0), (2, 0, 0))
    b = Agent(UNIT, (1, 0, 0), (3, 0, 0))
    plan = Plan([[(0, 0, 0), (1, 0, 0), (2, 0, 0)], [(1, 0, 0), (2, 0, 0), (3, 0, 0)]])
    assert validate(inst([a, b], following=True), plan).valid
    rep = validate(inst([a, b], following=False), plan)
    assert not rep.valid and "occupancy" in rep.errors[0]


def test_large_agents_overlap_is_vertex_conflict():
    # 2x2 bodies (corner pivot): pose (x, y) covers x-1..x, y-1..y.
    a = Agent(BIG, (1, 1, 0), (3, 1, 0))
    b = Agent(BIG, (4, 1, 0), (4, 3, 0))
    plan = Plan([[(1, 1, 0), (2, 1, 0), (3, 1, 0)], [(4, 1, 0), (4, 1, 0), (4, 2, 0), (4, 3, 0)]])
    rep = validate(inst([a, b]), plan)
    assert not rep.valid and "vertex" in rep.errors[0]


def test_rotation_sweep_conflict():
    # A 1x1 body turning sweeps its four edge neighbours.
    a = Agent(UNIT_ROT, (2, 2, 0), (2, 2, None))
    b = Agent(UNIT, (3, 2, 0), (3, 2, 0))
    plan = Plan([[(2, 2, 0), (2, 2, 1)], [(3, 2, 0)]])
    rep = validate(inst([a, b]), plan)
    assert not rep.valid and "sweep" in rep.errors[0]
    assert validate(inst([a, b], sweep=False), plan).valid
    # A diagonal neighbour is only touched, never swept.
    c = Agent(UNIT, (3, 3, 0), (3, 3, 0))
    assert validate(inst([a, c]), Plan([[(2, 2, 0), (2, 2, 1)], [(3, 3, 0)]])).valid


def test_rotation_sweeping_obstacle_is_illegal():
    a = Agent(UNIT_ROT, (2, 2, 0), (2, 2, None))
    rep = validate(inst([a], obstacles=[(2, 3)]), Plan([[(2, 2, 0), (2, 2, 1)]]))
    assert not rep.valid and "sweeps an obstacle" in rep.errors[0]


def test_illegal_motion_and_goal():
    a = Agent(UNIT_ROT, (1, 1, 0), (3, 1, None))
    rep = validate(inst([a]), Plan([[(1, 1, 0), (1, 2, 0), (2, 2, 0)]]))   # sideways move not allowed
    assert not rep.valid
    rep = validate(inst([a]), Plan([[(1, 1, 0), (2, 1, 0)]]))              # ends before the goal
    assert not rep.valid and "goal" in rep.errors[0]


def test_costs():
    a = Agent(UNIT, (0, 0, 0), (2, 0, 0))
    b = Agent(UNIT, (0, 2, 0), (0, 2, 0))
    rep = validate(inst([a, b]), Plan([[(0, 0, 0), (1, 0, 0), (2, 0, 0)], [(0, 2, 0)]]))
    assert rep.valid and rep.soc == 2 and rep.makespan == 2
