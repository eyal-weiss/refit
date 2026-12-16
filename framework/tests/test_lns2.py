"""The LNS2 baseline (planners/lns2.py): its soft reservations agree with the hard ones, the native port matches the
Python reference exactly, and the planner returns valid plans."""
import random

import numpy as np
import pytest

from advevolve.adversary import maps
from advevolve.adversary.placement import Fleet, random_instance
from advevolve.core.cspace import Context
from advevolve.core.geometry import BodyShape
from advevolve.core.instance import Agent, AgentKind, Instance, Semantics
from advevolve.core.plan import validate
from advevolve.planners import make_planner, native
from advevolve.planners.common import Budget, Reservations, space_time_astar
from advevolve.planners.lns2 import NativeSoftReservations, SoftReservations, soft_astar
from advevolve.planners.pp import plan_in_order

CASES = [(motion, following, seed) for motion in ("translate4", "forward_rotate", "forward_backward_rotate")
         for following in (True, False) for seed in range(3)]
needs_native = pytest.mark.skipif(not native.available(), reason="native core not built (scripts/build_stcore.sh)")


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


def soft_paths(ctx, res, order):
    """Plan agents in order with the soft search (Python reference), storing each path; returns {agent: path}."""
    out = {}
    for i in order:
        p, _ = soft_astar(ctx, i, res, Budget(60.0), 200_000)
        assert p is not None
        res.add_path(i, p)
        out[i] = p
    return out


@pytest.mark.parametrize("motion,following,seed", CASES)
def test_soft_agrees_with_hard(motion, following, seed):
    """A step or parking is free in the soft table exactly when the hard table allows it."""
    ctx = Context(instance(motion, following, seed))
    paths, _ = python_only(lambda: plan_in_order(ctx, list(range(ctx.n)), Budget(60.0)))
    hard, soft = Reservations(ctx), SoftReservations(ctx)
    for i, p in list(paths.items())[: max(1, len(paths) // 2)]:
        hard.add_path(i, p)
        soft.add_path(i, p)
    rng = random.Random(seed)
    for _ in range(2000):
        i = rng.randrange(ctx.n)
        a = rng.choice(paths.get(i, [ctx.start[i]]))
        succ = ctx.space[i].succ(a)
        b = rng.choice(succ)[0] if succ else a
        t = rng.randrange(0, hard.horizon + 3)
        if i in soft.paths:
            continue
        assert hard.step_ok(i, a, b, t) == (not soft.step_conflicts(i, a, b, t)), (i, a, b, t)
        assert hard.can_park(i, b, t) == (not soft.park_conflicts(i, b, t)), (i, b, t)


@pytest.mark.parametrize("motion,following,seed", CASES)
def test_soft_search_finds_collision_free_paths(motion, following, seed):
    """Whenever the hard search finds a path against the stored ones, the soft search finds one with no collision."""
    ctx = Context(instance(motion, following, seed))
    res = SoftReservations(ctx)
    order = random.Random(seed).sample(range(ctx.n), ctx.n)
    for i in order:
        hard = Reservations(ctx)
        for j, p in res.paths.items():
            hard.add_path(j, p)
        h = space_time_astar(ctx, i, hard, Budget(60.0))
        s, _ = soft_astar(ctx, i, res, Budget(60.0), 400_000)
        assert s is not None
        if h is not None:
            assert not res.path_conflicts(i, s), (i, len(h), len(s))
            assert len(s) == len(h)                 # same objective: shortest among the collision-free paths
        res.add_path(i, s)


@needs_native
@pytest.mark.parametrize("motion,following,seed", CASES)
def test_native_soft_matches_python(motion, following, seed):
    ctx = Context(instance(motion, following, seed))
    order = random.Random(seed).sample(range(ctx.n), ctx.n)
    py, nat = SoftReservations(ctx), NativeSoftReservations(ctx)
    paths = soft_paths(ctx, py, order)                  # paths with collisions in general
    for i in order:
        nat.add_path(i, paths[i])
    rng = random.Random(seed)
    removed = rng.sample(order, len(order) // 3)
    for i in removed:
        py.remove_path(i)
        nat.remove_path(i)
    assert py.static_from() == nat.static_from()
    for _ in range(2000):
        i = rng.choice(removed)
        a = rng.choice(paths[i])
        succ = ctx.space[i].succ(a)
        b = rng.choice(succ)[0] if succ else a
        t = rng.randrange(0, py.static_from() + 3)
        assert py.step_conflicts(i, a, b, t) == nat.step_conflicts(i, a, b, t), (i, a, b, t)
        assert py.park_conflicts(i, b, t) == nat.park_conflicts(i, b, t), (i, b, t)
        c = rng.choice(sorted(ctx.space[i].cells(a)))
        assert py.occupants(t, c) == nat.occupants(t, c)
        assert py.parked_on(c) == nat.parked_on(c)
    cells = ctx.space[order[0]].cells(ctx.start[order[0]])
    assert py.occ_history(cells) == nat.occ_history(cells)
    for i in removed:
        assert py.path_conflicts(i, paths[i]) == nat.path_conflicts(i, paths[i])
        for cap in (60, 5000, 200_000):
            assert soft_astar(ctx, i, py, Budget(60.0), cap) == soft_astar(ctx, i, nat, Budget(60.0), cap), (i, cap)


@pytest.mark.parametrize("motion,following,seed", CASES)
def test_lns2_returns_valid_plans(motion, following, seed):
    inst = instance(motion, following, seed)
    res = make_planner("lns2", seed=seed).solve(Context(inst), time_limit=20.0)
    assert res.status in ("solved", "timeout")
    if res.status == "solved":
        rep = validate(inst, res.plan)
        assert rep.valid, rep.errors
    again = make_planner("lns2", seed=seed).solve(Context(inst), time_limit=20.0)
    if res.status == "solved" and again.status == "solved":
        assert again.plan.paths == res.plan.paths      # deterministic for a seed


def wall_instance():
    """One point agent two cells from its goal, behind a wall of 31 parked point agents with the gap at the far end:
    the only collision-free route is a 64-step detour."""
    kind = AgentKind(BodyShape(1, 1), "translate4")
    agents = [Agent(kind, (0, 15, 0), (0, 17, None))] + [Agent(kind, (x, 16, 0), (x, 16, None)) for x in range(31)]
    return Instance(np.zeros((32, 32), dtype=bool), agents)


def collisions(ctx, res, i, path):
    return sum(len(res.step_conflicts(i, a, b, t)) for t, (a, b) in enumerate(zip(path, path[1:]))) + \
        len(res.park_conflicts(i, path[-1], len(path) - 1))


@pytest.mark.parametrize("use_native", [False, True])
def test_soft_search_takes_a_long_detour_to_avoid_collisions(use_native):
    if use_native and not native.available():
        pytest.skip("native core not built")
    ctx = Context(wall_instance())

    def run(extra_horizon=None):
        res = (NativeSoftReservations if use_native else SoftReservations)(ctx)
        ref = SoftReservations(ctx)
        for i in range(1, ctx.n):
            res.add_path(i, [ctx.start[i]])
            ref.add_path(i, [ctx.start[i]])
        p, _ = soft_astar(ctx, 0, res, Budget(60.0), 2_000_000, extra_horizon)
        return p, collisions(ctx, ref, 0, p)

    p, c = run() if use_native else python_only(run)
    assert c == 0 and len(p) - 1 == 64
    # the horizon of the runs (0 + 4 * (2 + 10) = 48 steps) returned a colliding shortcut
    p, c = run(48) if use_native else python_only(lambda: run(48))
    assert c > 0 and len(p) - 1 == 2
