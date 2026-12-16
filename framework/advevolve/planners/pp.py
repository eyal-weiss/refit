"""Prioritized planning (PP) for large agents.

Agents are planned one at a time with space-time A* against the paths of the
agents planned before them. On failure the failing agent is moved to the front
and PP restarts, until the time limit.

Slot ``pp.priority_order`` decides the initial order. Param ``max_attempts`` (0 = no cap) bounds
the number of orders tried, a deterministic effort budget like LaCAM's ``max_generator_calls``.
Guarantee: none to lose
(PP is incomplete); every returned plan is valid because the validator checks it.
"""
from __future__ import annotations

from typing import List, Optional

from ..core.cspace import Context
from ..core.plan import Plan
from ..slots.api import WORLD_API_DOC, World
from ..slots.spec import SlotSpec, register
from .base import Planner, Result, is_permutation, register_family
from .common import Budget, Reservations, new_reservations, space_time_astar

PRIORITY_ORDER = register(SlotSpec(
    name="pp.priority_order",
    family="pp",
    function="priority_order",
    signature="def priority_order(view) -> list[int]",
    contract=(
        "Return a permutation of range(view.n_agents): the order in which agents are planned. "
        "Earlier agents get their paths first; later agents must avoid them. Must be deterministic."
    ),
    default_source='''\
def priority_order(view):
    # Large bodies first (they have the fewest ways around others), then longer trips first.
    return sorted(range(view.n_agents),
                  key=lambda i: (-view.agents[i]["area"], -view.agents[i]["start_dist"], i))
''',
    guarantee="None (PP is incomplete). Plans are always valid.",
    api_doc=WORLD_API_DOC,
))


def plan_in_order(ctx: Context, order: List[int], budget: Budget, res: Optional[Reservations] = None):
    """Plan agents in order. Returns (paths dict, index of failing agent or None)."""
    res = res or new_reservations(ctx)
    paths = {}
    for i in order:
        if budget.expired():
            return paths, i
        p = space_time_astar(ctx, i, res, budget)
        if p is None:
            return paths, i
        res.add_path(i, p)
        paths[i] = p
    return paths, None


@register_family
class PrioritizedPlanning(Planner):
    family = "pp"
    slot_specs = [PRIORITY_ORDER]
    default_params = {"restarts": True, "max_attempts": 0}   # 0 = no attempt cap

    def _solve(self, ctx: Context, world: World, budget: Budget) -> Result:
        n = ctx.n
        order = self.slots["pp.priority_order"].call(world, check=lambda o: is_permutation(o, n))
        order = [int(i) for i in order]
        attempts = 0
        cap = int(self.params["max_attempts"])
        tried = set()
        while True:
            attempts += 1
            paths, failed = plan_in_order(ctx, order, budget)
            if failed is None:
                plan = Plan([ctx.poses(i, paths[i]) for i in range(n)])
                return Result("solved", plan, stats={"attempts": attempts, "effort": attempts, "effort_limit": cap})
            if budget.expired() or not self.params["restarts"] or (cap and attempts >= cap):
                return Result("timeout" if budget.expired() else "failed",
                              stats={"attempts": attempts, "failed_agent": failed, "effort": attempts,
                                     "effort_limit": cap})
            tried.add(tuple(order))
            order.remove(failed)
            order.insert(0, failed)        # the agent that failed goes first next time
            if tuple(order) in tried:      # avoid cycling between orders: random restart
                self.rng.shuffle(order)
