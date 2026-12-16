"""Anytime large neighbourhood search (MAPF-LNS style) for large agents.

Start from an initial solution (prioritized planning; LaCAM if PP fails), then
repeatedly remove a neighbourhood of agents and replan them with space-time A*
against everyone else. A replanned solution replaces the current one only if
it is complete and its sum of costs is no larger.

Slot ``lns.select_neighborhood`` picks the agents to replan. Param ``max_iterations`` (0 = until the
time limit) makes the improvement budget deterministic. Guarantee for any
code in the slot: the solution never gets worse and is always valid (anytime).

Param ``oracle_k`` (default 0 = off) is a measuring device, not a planner: each iteration repairs the
slot's neighbourhood and k - 1 others (alternately random agents and the default rule seeded on another
delayed agent) and keeps the best. It estimates how far a better neighbourhood rule could get at the
same iteration count (the headroom of the slot; protocol, "headroom"); it does k times the repair work.
"""
from __future__ import annotations

import numbers
from typing import Dict, List

from ..core.cspace import Context
from ..core.plan import Plan
from ..slots.api import WORLD_API_DOC, World
from ..slots.spec import SlotSpec, register
from .base import Planner, Result, make_planner, register_family
from .common import Budget, new_reservations, space_time_astar
from .pp import plan_in_order

SELECT_NEIGHBORHOOD = register(SlotSpec(
    name="lns.select_neighborhood",
    family="lns",
    function="select_neighborhood",
    signature="def select_neighborhood(view, solution, size, iteration) -> list[int]",
    contract=(
        "Choose which agents to remove and replan in this LNS iteration. `solution` is a dict: "
        "paths (list, per agent, of poses (x, y, h) from t = 0 until the agent parks at its goal), "
        "costs (list of path costs), delays (cost minus the agent's distance when alone), soc (sum "
        "of costs), history (list of (neighbourhood, improved: bool) for past iterations, most "
        "recent last, at most 50). `size` is the suggested neighbourhood size; `iteration` counts "
        "from 0. Return a non-empty list of distinct agent ids (at most view.n_agents). "
        "Must be deterministic (the rules below say what state it may keep)."
    ),
    default_source='''\
def select_neighborhood(view, solution, size, iteration):
    # Agent-based neighbourhood: the most delayed agent plus the agents whose paths
    # come closest to it (a spatial neighbourhood around the worst detour).
    n = view.n_agents
    delays = solution["delays"]
    ranked = sorted(range(n), key=lambda i: (-delays[i], i))
    seed = ranked[iteration % max(1, min(n, size))]
    sx, sy = view.agents[seed]["start"][0], view.agents[seed]["start"][1]
    path = solution["paths"][seed]
    def gap(j):
        best = 10 ** 9
        for t, (x, y, h) in enumerate(solution["paths"][j]):
            px, py, ph = path[min(t, len(path) - 1)]
            best = min(best, abs(x - px) + abs(y - py))
        return best
    others = sorted((j for j in range(n) if j != seed), key=lambda j: (gap(j), j))
    return [seed] + others[: max(0, size - 1)]
''',
    guarantee="Anytime: the solution is always valid and its sum of costs never increases.",
    api_doc=WORLD_API_DOC,
))


def _valid_neighborhood(out, n: int) -> bool:
    if not isinstance(out, (list, tuple)) or not 0 < len(out) <= n:
        return False
    if len(set(out)) != len(out):
        return False
    return all(isinstance(k, numbers.Integral) and not isinstance(k, bool) and 0 <= k < n for k in out)


@register_family
class LNS(Planner):
    family = "lns"
    slot_specs = [SELECT_NEIGHBORHOOD]
    default_params = {"size": 8, "init_fraction": 0.5, "max_iterations": 0,   # 0 = until the time limit
                      "oracle_k": 0}

    def _solve(self, ctx: Context, world: World, budget: Budget) -> Result:
        n = ctx.n
        init_budget = Budget(budget.remaining() * self.params["init_fraction"])
        order = sorted(range(n), key=lambda i: (-world.agents[i]["area"], -world.agents[i]["start_dist"], i))
        paths, failed = plan_in_order(ctx, order, init_budget)
        init = "pp"
        if failed is not None:
            lacam = make_planner("lacam", seed=self.seed)
            r = lacam._solve(ctx, world, Budget(budget.remaining()))
            if r.status != "solved":
                return Result("timeout" if budget.expired() else r.status, stats={"init": "lacam", "init_status": r.status})
            init = "lacam"
            paths = {}
            for i, poses in enumerate(r.plan.paths):
                paths[i] = [ctx.space[i].pid(*q) for q in poses]
        paths = {i: self._trim(p) for i, p in paths.items()}
        soc = sum(len(p) - 1 for p in paths.values())
        lb = ctx.lower_bound_soc()
        history: List = []
        stats: Dict = {"init": init, "initial_soc": soc, "lower_bound": lb, "iterations": 0,
                       "improvements": 0, "soc_trace": [(round(budget.elapsed(), 3), soc)]}
        size = min(self.params["size"], n)
        it = 0
        cap = int(self.params["max_iterations"])
        while not budget.expired() and soc > lb and not (cap and it >= cap):
            sol = {"paths": [ctx.poses(i, paths[i]) for i in range(n)],
                   "costs": [len(paths[i]) - 1 for i in range(n)],
                   "delays": [len(paths[i]) - 1 - world.agents[i]["start_dist"] for i in range(n)],
                   "soc": soc, "history": history[-50:]}
            nb = self.slots["lns.select_neighborhood"].call(
                world, sol, size, it, check=lambda o: _valid_neighborhood(o, n))
            nb = [int(k) for k in nb]
            new, new_soc = self._repair(ctx, paths, soc, nb, budget)
            for j in range(1, int(self.params["oracle_k"])):      # measuring device only (see module doc)
                if j % 2:
                    alt = self.rng.sample(range(n), len(nb))
                else:
                    alt = self.slots["lns.select_neighborhood"].default_fn(world, sol, size, it + j)
                cand, cand_soc = self._repair(ctx, paths, soc, [int(k) for k in alt], budget)
                if cand is not None and (new is None or cand_soc < new_soc):
                    nb, new, new_soc = [int(k) for k in alt], cand, cand_soc
            improved = False
            if new is not None:
                if new_soc <= soc:
                    improved = new_soc < soc
                    paths.update(new)
                    soc = new_soc
                    if improved:
                        stats["improvements"] += 1
                        stats["soc_trace"].append((round(budget.elapsed(), 3), soc))
            history.append((tuple(nb), improved))
            it += 1
        stats["iterations"] = it
        stats["final_soc"] = soc
        plan = Plan([ctx.poses(i, paths[i]) for i in range(n)])
        return Result("solved", plan, stats=stats)

    def _repair(self, ctx: Context, paths: Dict, soc: int, nb: List[int], budget: Budget):
        """Replan the agents in `nb` in random order against everyone else: (new paths, new SoC) or (None, None)."""
        res = new_reservations(ctx)
        nbset = set(nb)
        for j in range(ctx.n):
            if j not in nbset:
                res.add_path(j, paths[j])
        order = list(nb)
        self.rng.shuffle(order)
        new = {}
        for i in order:
            p = space_time_astar(ctx, i, res, budget)
            if p is None:
                return None, None
            res.add_path(i, p)
            new[i] = p
        return new, soc - sum(len(paths[i]) - 1 for i in nb) + sum(len(new[i]) - 1 for i in nb)

    @staticmethod
    def _trim(p: List[int]) -> List[int]:
        k = len(p)
        while k > 1 and p[k - 1] == p[k - 2]:
            k -= 1
        return list(p[:k])
