import random

import numpy as np
import pytest

from advevolve.adversary import maps
from advevolve.adversary.placement import Fleet, random_instance
from advevolve.core.cspace import Context
from advevolve.core.geometry import BodyShape
from advevolve.core.instance import Agent, AgentKind, Instance, Semantics
from advevolve.core.plan import validate
from advevolve.planners import FAMILIES, make_planner
from advevolve.slots.loader import SlotCompileError, compile_slot


def small_instance(motion="translate4", following=True, seed=3, map_family="empty"):
    grid = maps.FAMILIES[map_family](16, 16, random.Random(seed))
    fleet = Fleet.parse("2x2x2,1x3x2,3x1x1", motion)
    return random_instance(grid, fleet, seed=seed, sem=Semantics(following, True))


@pytest.mark.parametrize("family", sorted(FAMILIES))
@pytest.mark.parametrize("following", [True, False])
def test_planners_return_valid_plans(family, following):
    if family == "lamapf":                 # needs external/LayeredMAPF and scripts/build_lamapf.sh (not in a fresh clone)
        from advevolve.planners import lamapf
        try:
            lamapf._binary()
        except FileNotFoundError:
            pytest.skip("LA-MAPF driver not built (scripts/build_lamapf.sh)")
    for seed in range(3):
        inst = small_instance(following=following, seed=seed)
        res = make_planner(family, seed=seed).solve(Context(inst), time_limit=3.0)
        if res.plan is not None:
            rep = validate(inst, res.plan)
            assert rep.valid, rep.errors
            assert res.status == "solved"


def test_lacam_solves_where_pibt_need_not():
    solved = 0
    for seed in range(4):
        inst = small_instance(seed=seed, map_family="warehouse")
        res = make_planner("lacam", seed=seed).solve(Context(inst), time_limit=5.0)
        if res.status == "solved":
            assert validate(inst, res.plan).valid
            solved += 1
    assert solved >= 3


def test_lacam_reports_no_solution_when_exhausted():
    # Two 1x1 agents in a dead-end corridor of length 2 must swap: impossible.
    g = np.ones((3, 4), dtype=bool)
    g[1, 1:3] = False
    k = AgentKind(BodyShape(1, 1), "translate4")
    inst = Instance(g, [Agent(k, (1, 1, 0), (2, 1, 0)), Agent(k, (2, 1, 0), (1, 1, 0))])
    res = make_planner("lacam").solve(Context(inst), time_limit=5.0)
    assert res.status == "no_solution"


def test_bad_slot_code_falls_back_and_stays_valid():
    bad_rank = "def rank_moves(agent, options, state, view):\n    return [99, -1]\n"
    crash_prio = "def agent_priority(agent, state, view):\n    return 1 / 0\n"
    inst = small_instance(seed=1)
    pl = make_planner("lacam", sources={"lacam.rank_moves": bad_rank, "lacam.agent_priority": crash_prio})
    res = pl.solve(Context(inst), time_limit=3.0)
    stats = {s["slot"]: s for s in res.stats["slots"]}
    assert stats["lacam.rank_moves"]["violations"] > 0
    assert stats["lacam.agent_priority"]["exceptions"] > 0
    if res.plan is not None:
        assert validate(inst, res.plan).valid


@pytest.mark.parametrize("source", [
    "import os\ndef f(view):\n    return []\n",
    "def f(view):\n    return view._ctx\n",
    "def f(view):\n    return open('/etc/passwd').read()\n",
    "def f(view):\n    return eval('1')\n",
])
def test_loader_rejects_unsafe_code(source):
    with pytest.raises(SlotCompileError):
        compile_slot(source, "f")


def test_rotation_model_runs():
    inst = small_instance(motion="forward_backward_rotate", following=False, seed=2)
    for family in ("pp", "lacam"):
        res = make_planner(family).solve(Context(inst), time_limit=3.0)
        if res.plan is not None:
            assert validate(inst, res.plan).valid
