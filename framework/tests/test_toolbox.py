"""The toolbox (slots/toolbox.py): host planning primitives for slot code, guarded."""
import pytest

from advevolve.adversary import maps
from advevolve.adversary.placement import Fleet, random_instance
from advevolve.core.cspace import Context
from advevolve.core.instance import Semantics
from advevolve.planners import make_planner
from advevolve.planners.common import Budget, new_reservations, space_time_astar
from advevolve.slots.toolbox import Toolbox

# A generator that plans every agent once with the toolbox (prioritized planning) and then follows the plans.
FOLLOW_PLANS = """
MEM = {}
def generate(order, step, view):
    if "paths" not in MEM:
        tb = view.toolbox
        table = tb.new_table()
        paths = {}
        for i in range(view.n_agents):
            p = table.path(i, step.pose(i), cap=100000)
            if p is None:
                table.hold(i, step.pose(i), 500)
                continue
            table.add_path(i, p)
            paths[i] = p
        MEM["paths"], MEM["t0"] = paths, step.time
    k = step.time - MEM["t0"] + 1
    pending = [i for i in order if step.assigned(i) is None]
    progress = True
    while pending and progress:          # agents moving into cells others leave this step: assign the leavers first
        progress = False
        for i in list(pending):
            p = MEM["paths"].get(i)
            nxt = tuple(p[min(k, len(p) - 1)]) if p else tuple(step.pose(i))
            if nxt not in {tuple(o["pose"]) for o in step.options(i)}:
                pending.remove(i)
                continue
            ok, blockers = step.check(i, nxt)
            if ok and not blockers:
                step.assign(i, nxt)
                pending.remove(i)
                progress = True
"""


def inst(motion="forward_backward_rotate", seed=1):
    return random_instance(maps.warehouse(20, 20, aisle=3), Fleet.parse("3x2x2,2x3x2,5x1x1", motion), seed=seed,
                           sem=Semantics(True))


def test_path_matches_the_host_search():
    ctx = Context(inst())
    table = Toolbox(ctx, Budget(60.0)).new_table()
    ref = new_reservations(ctx)
    for i in range(3):
        p = table.path(i, ctx.space[i].pose(ctx.start[i]))
        q = space_time_astar(ctx, i, ref, Budget(60.0), max_expansions=20000)
        assert p == [tuple(int(v) for v in ctx.space[i].pose(x)) for x in q]
        table.add_path(i, p)
        ref.add_path(i, q)


def test_bad_arguments_raise_value_error():
    ctx = Context(inst())
    table = Toolbox(ctx, Budget(60.0)).new_table()
    start = ctx.space[0].pose(ctx.start[0])
    for call in (lambda: table.path(99, start), lambda: table.path(0, (-1, 0, 0)), lambda: table.path(0, start, cap=0),
                 lambda: table.add_path(0, [start, (start[0] + 5, start[1], start[2])]), lambda: table.hold(0, start, -1),
                 lambda: table.occupant(-1, 0, 0), lambda: table.add_path(True, [start])):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("motion,seed", [("translate4", 2), ("forward_backward_rotate", 1)])
def test_a_toolbox_program_plans_and_solves(motion, seed):
    # one prioritized-planning pass in a fixed order (no restarts): instances where that order works
    planner = make_planner("pibt", sources={"pibt.generator": FOLLOW_PLANS}, params={"toolbox": True}, seed=0)
    r = planner.solve(Context(inst(motion, seed=seed)), 30.0)
    rt = planner.slots["pibt.generator"]
    assert rt.exceptions == 0, rt.first_error
    assert r.status == "solved"


def test_no_toolbox_by_default():
    planner = make_planner("pibt", sources={"pibt.generator": FOLLOW_PLANS}, seed=0)
    planner.solve(Context(inst(seed=2)), 10.0)
    rt = planner.slots["pibt.generator"]
    assert rt.exceptions > 0 and "toolbox" in rt.first_error            # falls back to the baseline
