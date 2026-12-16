import random

import pytest

from advevolve.adversary import maps
from advevolve.adversary.placement import Fleet, random_instance
from advevolve.core.cspace import Context
from advevolve.core.instance import Semantics
from advevolve.core.plan import validate
from advevolve.planners import make_planner
from advevolve.planners.generator_slot import GENERATOR_DEFAULT

# The default program with a comment added: same behaviour, but routed through the slot path.
VIA_SLOT = GENERATOR_DEFAULT + "\n# routed through the slot\n"


@pytest.mark.parametrize("motion", ["translate4", "forward_backward_rotate"])
def test_default_generator_program_matches_builtin(motion):
    for s in range(4):
        inst = random_instance(maps.FAMILIES["random"](16, 16, random.Random(s)),
                               Fleet.parse("2x2x2,1x3x2,4x1x1", motion), seed=s, sem=Semantics(True))
        params = {"max_generator_calls": 3000}
        a = make_planner("lacam", params=params, seed=s).solve(Context(inst), 30.0)
        b = make_planner("lacam", sources={"lacam.generator": VIA_SLOT}, params=params, seed=s).solve(Context(inst), 30.0)
        assert a.status == b.status
        assert a.stats["generator_calls"] == b.stats["generator_calls"]
        assert a.stats["high_level_nodes"] == b.stats["high_level_nodes"]
        if a.plan is not None:
            assert a.plan.paths == b.plan.paths
            assert validate(inst, b.plan).valid


def test_broken_generator_falls_back_and_stays_valid():
    bad = "def generate(order, step, view):\n    step.assign(order[0], (999, 999, 0))\n"
    inst = random_instance(maps.FAMILIES["empty"](12, 12, random.Random(0)), Fleet.parse("2x2x2,3x1x1"), seed=0)
    res = make_planner("lacam", sources={"lacam.generator": bad}).solve(Context(inst), 10.0)
    st = {x["slot"]: x for x in res.stats["slots"]}
    assert st["lacam.generator"]["exceptions"] > 0
    assert res.status == "solved" and validate(inst, res.plan).valid


def test_lazy_generator_keeps_completeness():
    # A generator that assigns nobody: every agent waits, so only LaCAM's constraints move agents.
    lazy = "def generate(order, step, view):\n    return None\n"
    inst = random_instance(maps.FAMILIES["empty"](8, 8, random.Random(1)), Fleet.parse("1x2x2,2x1x1"), seed=1)
    res = make_planner("lacam", sources={"lacam.generator": lazy}).solve(Context(inst), 60.0)
    assert res.status == "solved" and validate(inst, res.plan).valid


@pytest.mark.parametrize("motion", ["translate4", "forward_backward_rotate"])
def test_pibt_generator_slot_matches_builtin(motion):
    for s in range(4):
        inst = random_instance(maps.FAMILIES["empty"](16, 16, random.Random(s)),
                               Fleet.parse("2x2x2,1x3x2,4x1x1", motion), seed=s, sem=Semantics(True))
        a = make_planner("pibt", seed=s).solve(Context(inst), 30.0)
        b = make_planner("pibt", sources={"pibt.generator": VIA_SLOT}, seed=s).solve(Context(inst), 30.0)
        assert a.status == b.status and a.stats.get("steps") == b.stats.get("steps")
        if a.plan is not None:
            assert a.plan.paths == b.plan.paths
            assert validate(inst, b.plan).valid


def test_step_time_is_the_timestep():
    # step.time: PIBT's timestep, seen by evolved generator code
    from advevolve.adversary import maps
    from advevolve.adversary.placement import Fleet, random_instance
    from advevolve.core.cspace import Context
    from advevolve.core.instance import Semantics
    from advevolve.planners import make_planner
    src = ("SEEN = []\n"
           "def generate(order, step, view):\n"
           "    SEEN.append(step.time)\n"
           "    for i in order:\n"
           "        if step.assigned(i) is None:\n"
           "            ok, b = step.check(i, step.pose(i))\n"
           "            if ok and not b:\n"
           "                step.assign(i, step.pose(i))\n"
           "    if len(SEEN) > 1 and SEEN[-1] != SEEN[-2] + 1:\n"
           "        raise RuntimeError('time did not advance by one')\n")
    inst = random_instance(maps.warehouse(16, 16, aisle=3), Fleet.parse("2x2x2,4x1x1", "translate4"), seed=0, sem=Semantics(True))
    planner = make_planner("pibt", sources={"pibt.generator": src}, params={"max_steps": 6}, seed=0)
    planner.solve(Context(inst), 10.0)
    rt = planner.slots["pibt.generator"]
    assert rt.calls >= 2 and rt.exceptions == 0, rt.first_error
