"""The native reservation table and space-time A* (native/stcore) must match the Python reference exactly."""
import random

import numpy as np
import pytest

from advevolve.adversary import maps
from advevolve.adversary.placement import Fleet, random_instance
from advevolve.core.cspace import Context
from advevolve.core.instance import Instance, Semantics
from advevolve.planners import make_planner, native
from advevolve.planners.common import Budget, Reservations, space_time_astar
from advevolve.planners.pp import plan_in_order

pytestmark = pytest.mark.skipif(not native.available(), reason="native core not built (scripts/build_stcore.sh)")

CASES = [(motion, following, seed) for motion in ("translate4", "forward_rotate", "forward_backward_rotate")
         for following in (True, False) for seed in range(3)]


def instance(motion, following, seed, fleet="4x2x2,2x3x2,8x1x1", size=20):
    grid = maps.warehouse(size, size, aisle=3) if seed % 2 == 0 else maps.random_obstacles(size, size, 0.12, random.Random(seed))
    return random_instance(grid, Fleet.parse(fleet, motion), seed=seed, sem=Semantics(following=following))


def python_only(fn):
    saved = native._MODULE
    native._MODULE = False
    try:
        return fn()
    finally:
        native._MODULE = saved


@pytest.mark.parametrize("motion,following,seed", CASES)
def test_reservation_queries_match(motion, following, seed):
    ctx = Context(instance(motion, following, seed))
    order = list(range(ctx.n))
    paths, _ = python_only(lambda: plan_in_order(ctx, order, Budget(60.0)))
    py, nat = Reservations(ctx), native.NativeReservations(ctx)
    for i, p in list(paths.items())[: max(1, len(paths) // 2)]:
        py.add_path(i, p)
        nat.add_path(i, p)
    py.hold(ctx.n - 1, ctx.start[ctx.n - 1], 5)
    nat.hold(ctx.n - 1, ctx.start[ctx.n - 1], 5)
    assert py.horizon == nat.horizon
    rng = random.Random(seed)
    for _ in range(3000):
        i = rng.randrange(ctx.n)
        sp = ctx.space[i]
        a = rng.choice([p for p in paths.get(i, [ctx.start[i]])])
        succ = sp.succ(a)
        b = rng.choice(succ)[0] if succ else a
        t = rng.randrange(0, py.horizon + 3)
        assert py.step_ok(i, a, b, t) == nat.step_ok(i, a, b, t), (i, a, b, t)
        assert py.can_park(i, b, t) == nat.can_park(i, b, t), (i, b, t)
        c = rng.choice(sorted(sp.cells(a)))
        assert py.occupant(t, c) == nat.occupant(t, c)


@pytest.mark.parametrize("motion,following,seed", CASES)
def test_prioritized_paths_match(motion, following, seed):
    ctx = Context(instance(motion, following, seed))
    order = random.Random(seed).sample(range(ctx.n), ctx.n)
    p_py, f_py = python_only(lambda: plan_in_order(ctx, order, Budget(120.0)))
    p_nat, f_nat = plan_in_order(ctx, order, Budget(120.0), native.NativeReservations(ctx))
    assert f_py == f_nat
    assert p_py == p_nat


def test_start_and_caps_match():
    ctx = Context(instance("forward_backward_rotate", True, 1))
    for res in (Reservations(ctx), native.NativeReservations(ctx)):
        res.add_path(0, [ctx.start[0]] * 6)
    py, nat = Reservations(ctx), native.NativeReservations(ctx)
    py.add_path(0, [ctx.start[0]] * 6)
    nat.add_path(0, [ctx.start[0]] * 6)
    for i in range(1, ctx.n):
        for cap in (50, 400, 200_000):
            a = space_time_astar(ctx, i, py, Budget(60.0), max_expansions=cap, extra_horizon=7)
            b = space_time_astar(ctx, i, nat, Budget(60.0), max_expansions=cap, extra_horizon=7)
            assert a == b, (i, cap)


@pytest.mark.parametrize("family", ["pp", "lns", "pp_pibt"])
@pytest.mark.parametrize("motion", ["translate4", "forward_backward_rotate"])
def test_planners_match(family, motion):
    inst = instance(motion, True, 2, fleet="3x2x2,2x3x2,6x1x1")
    # pp_pibt's first search restarts until a share of the time limit: a time-bound loop, so fix it to a number of
    # attempts here (the faster native search would otherwise try more orders and may find a different plan).
    params = {"lns": {"max_iterations": 30}, "pp": {"max_attempts": 50}, "pp_pibt": {"first_share": 0.0, "attempts": 8}}[family]
    r_py = python_only(lambda: make_planner(family, params=params, seed=1).solve(Context(inst), 60.0))
    r_nat = make_planner(family, params=params, seed=1).solve(Context(inst), 60.0)
    assert r_py.status == r_nat.status
    if r_py.plan is not None:
        assert r_py.plan.to_dict() == r_nat.plan.to_dict()


@pytest.mark.parametrize("motion", ["forward_rotate", "forward_backward_rotate"])
@pytest.mark.parametrize("fleet", ["4x2x2,2x3x2,8x1x1", "20x1x1"])
def test_turn_in_place_matches(motion, fleet):
    # rotation_sweep = False (turns occupy only the start and end footprints): the native table drops the sweeps
    d = instance(motion, True, 1, fleet=fleet).to_dict()
    d["semantics"]["rotation_sweep"] = False
    inst = Instance.from_dict(d)
    order = random.Random(1).sample(range(len(inst.agents)), len(inst.agents))
    ctx = Context(inst)
    assert python_only(lambda: plan_in_order(Context(inst), order, Budget(120.0))) == \
        plan_in_order(ctx, order, Budget(120.0), native.NativeReservations(ctx))
