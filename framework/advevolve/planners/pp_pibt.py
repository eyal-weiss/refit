"""Online prioritized planning executed by PIBT pushing: a hand-written baseline (family ``pp_pibt``, no slots).

The ablation of the best evolved PIBT step (docs/result_ablation.md) traced its results to a few ideas: whole-trip
prioritized planning with order restarts, redone during the run from the current configuration, with an exact model
of turn sweeps, and PIBT pushing as the fallback. This planner implements those ideas directly on the framework's
own machinery (PP's reservations and space-time A*, which model sweeps exactly; the large-agent PIBT step), to
separate what Claude found from how it implemented it.

Every timestep t, from configuration Q:

1. (Re)plan when needed: at t = 0, when a planned agent is off its plan, and every ``retry`` steps while some agents
   have no plan. Planning is PP from Q: agents one at a time with space-time A* against the plans of earlier agents.
   At t = 0 it restarts until a complete plan or until ``first_share`` of the time limit is used, with PP's A*
   expansion cap (``first_expansions``); later replans try at most ``attempts`` orders with ``max_expansions``.
   Agents without a complete path are skipped; then they move to the front and planning restarts, up to
   ``attempts`` orders. The order that plans the most agents is kept (the latest on ties); agents it could not plan stay unplanned,
   and their current cells stay reserved for the next ``retry`` steps, so planned agents route around them.
2. One joint step with the PIBT generator: planned agents first, in plan order, each preferring its planned next
   pose; unplanned agents after them, by PIBT's priority, preferring moves toward their goals. Agents in the way are
   pushed out, as in PIBT.

The slot ``pp_pibt.replan`` (plan_table_v1.md, 3c) decides step 1: whether to (re)plan now, which agents, and in what
order. With ``keep``, agents that are on their plans keep them (reserved first) and only the listed agents are planned,
so a replan can be partial; plans therefore carry their own start times. The default reproduces the rule above.

Guarantee: none, as for PIBT and PP; the validator checks every plan, and every step is checked by the host.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

import numbers

from ..core.cspace import Context
from ..core.plan import Plan
from ..slots.api import WORLD_API_DOC, World
from ..slots.spec import SlotSpec, register
from .base import Planner, Result, register_family
from .common import Budget, Reservations, new_reservations, space_time_astar, step_valid
from .pibt import PIBTGenerator


class _Priority:
    """PIBT's agent order: planned agents first in plan order, then the rest by PIBT's default priority."""

    def __init__(self, ctx: Context):
        self.rank: Dict[int, int] = {}
        self.cells = ctx.W * ctx.H

    def call(self, i, state, world, check=None):
        if i in self.rank:
            return 1e9 - self.rank[i]
        return state["elapsed"] + state["dist"] / (1.0 + self.cells)


class _Prefer:
    """PIBT's move ranking: the planned next pose first, then closer to the goal, fewer agents in the way, waiting."""

    def __init__(self):
        self.next: Dict[int, Tuple[int, int, int]] = {}

    def call(self, i, options, state, world, check=None):
        nxt = self.next.get(i)
        return sorted(range(len(options)),
                      key=lambda k: (tuple(options[k]["pose"]) != nxt, options[k]["dist"], options[k]["blockers"],
                                     not options[k]["wait"]))


REPLAN = register(SlotSpec(
    name="pp_pibt.replan",
    family="pp_pibt",
    function="replan",
    signature="def replan(view, state) -> dict | None",
    contract=(
        "Called once per timestep, before the agents move. Decide whether to (re)plan now, which agents, and in what "
        "priority order. `state` is a dict: time (the timestep), poses (list of (x, y, h) per agent), at_goal (list of "
        "bool), planned (dict agent -> steps left on its plan), off_plan (planned agents not where their plan says), "
        "unplanned (agents without a plan), order (the current priority order: all agent ids, planned ones first), "
        "last_plan (timestep of the last replan), replans (how many so far), retry (the host's retry interval), "
        "time_used (share of the time limit used). Return None to keep the current plans this step, or a dict "
        "{\"order\": [agent ids], \"keep\": bool}. The listed agents are planned now, in that order (prioritized "
        "planning with restarts against everything reserved). keep=False: every agent is planned, the unlisted ones "
        "after the listed, in their current order. keep=True: every unlisted agent that is on its plan keeps it and is "
        "reserved first; unlisted agents without a plan stay unplanned. A planned agent that is off its plan cannot "
        "keep it: if you leave it out, the host appends it to the list. Agent ids must be distinct and in range."
    ),
    default_source='''\
def replan(view, state):
    # Plan everyone at the start, whenever a planned agent is off its plan, and every `retry` steps while some
    # agents have no plan; keep the current order (planned agents first).
    t = state["time"]
    if t == 0 or state["off_plan"] or (state["unplanned"] and t - state["last_plan"] >= state["retry"]):
        return {"order": list(state["order"]), "keep": False}
    return None
''',
    guarantee="None to lose (pp_pibt is incomplete); every step is checked by the host, so plans are always valid.",
    api_doc=WORLD_API_DOC,
))


def _valid_replan(out, n: int) -> bool:
    if out is None:
        return True
    if not isinstance(out, dict) or not isinstance(out.get("order"), (list, tuple)):
        return False
    order = out["order"]
    if len(set(order)) != len(order) or len(order) > n:
        return False
    if not isinstance(out.get("keep", False), bool):
        return False
    return all(isinstance(k, numbers.Integral) and not isinstance(k, bool) and 0 <= k < n for k in order)


@register_family
class PPPIBT(Planner):
    family = "pp_pibt"
    slot_specs = [REPLAN]
    default_params = {"attempts": 5, "first_share": 0.5, "first_expansions": 200000, "max_expansions": 20000,
                      "retry": 10, "max_steps": 0}

    def _order0(self, ctx: Context) -> List[int]:
        # PP's built-in order: large bodies first, then longer trips first.
        return sorted(range(ctx.n), key=lambda i: (-ctx.inst.agents[i].kind.shape.area, -int(ctx.dist[i][ctx.start[i]]), i))

    def _hold(self, res: Reservations, i: int, pid: int) -> None:
        # An agent left without a plan stands still until the next retry: later agents avoid its cells until then.
        res.hold(i, pid, int(self.params["retry"]) + 1)

    def _plan(self, ctx: Context, Q: Sequence[int], order: List[int], budget: Budget, rng: random.Random,
              attempts: int, until: float = 0.0, expansions: int = 20000,
              kept: Optional[Dict[int, List[int]]] = None):
        """PP from Q with order restarts: ``attempts`` orders, or more while budget.elapsed() < until. ``kept``: plan
        suffixes (from now) of agents that keep their plans; they are reserved before anyone is planned."""
        best: Optional[Tuple[Dict[int, List[int]], List[int]]] = None
        tried = set()
        order = list(order)
        a = 0
        while a < attempts or budget.elapsed() < until:
            a += 1
            tried.add(tuple(order))
            res = new_reservations(ctx)
            for i, p in (kept or {}).items():
                res.add_path(i, p)
            paths: Dict[int, List[int]] = {}
            failed: List[int] = []
            for i in order:
                p = None if budget.expired() else space_time_astar(
                    ctx, i, res, budget, max_expansions=expansions, start=Q[i])
                if p is None:
                    failed.append(i)
                    self._hold(res, i, Q[i])
                    continue
                res.add_path(i, p)
                paths[i] = p
            if best is None or len(paths) >= len(best[0]):   # ties: the later order, whose unplanned agents hold first
                best = (paths, [i for i in order if i in paths])
            if not failed or budget.expired():
                break
            order = failed + [i for i in order if i not in failed]
            if tuple(order) in tried:
                rng.shuffle(order)
        return best

    def _solve(self, ctx: Context, world: World, budget: Budget) -> Result:
        n = ctx.n
        rng = random.Random(self.seed)
        prio, prefer = _Priority(ctx), _Prefer()
        gen = PIBTGenerator(ctx, world, prio, prefer)
        Q = list(ctx.start)
        elapsed = [0] * n
        configs = [Q]
        order = self._order0(ctx)
        paths: Dict[int, List[int]] = {}         # agent -> plan (pose ids), started at timestep start[agent]
        start: Dict[int, int] = {}
        last_plan, replans = -10 ** 9, 0
        max_steps = self.params["max_steps"] or 8 * (ctx.H + ctx.W) + 4 * n
        retry = int(self.params["retry"])
        slot = self.slots["pp_pibt.replan"]
        at = lambda i, k: paths[i][min(k - start[i], len(paths[i]) - 1)]     # agent i's planned pose at timestep k
        for t in range(max_steps):
            if all(ctx.at_goal(i, Q[i]) for i in range(n)):
                return Result("solved", Plan.from_configs([ctx.poses_all(c) for c in configs]),
                              stats={"steps": t, "replans": replans})
            if budget.expired():
                return Result("timeout", stats={"steps": t, "replans": replans,
                                                "at_goal": sum(ctx.at_goal(i, Q[i]) for i in range(n))})
            off = [i for i in paths if Q[i] != at(i, t)]
            state = {"time": t, "poses": ctx.poses_all(Q), "at_goal": [ctx.at_goal(i, Q[i]) for i in range(n)],
                     "planned": {i: max(0, len(paths[i]) - 1 - (t - start[i])) for i in paths}, "off_plan": off,
                     "unplanned": [i for i in order if i not in paths], "order": list(order), "last_plan": last_plan,
                     "replans": replans, "retry": retry, "time_used": budget.elapsed() / max(1e-9, budget.deadline - budget.t0)}
            out = slot.call(world, state, check=lambda o: _valid_replan(o, n))
            if t == 0 and out is None:
                out = {"order": list(order), "keep": False}      # everyone is planned at the start
            if out is not None:
                listed = list(out["order"]) + [i for i in off if i not in out["order"]]
                keep = bool(out.get("keep", False)) and t > 0
                kept = {i: paths[i][min(t - start[i], len(paths[i]) - 1):] for i in order
                        if keep and i in paths and i not in listed}
                if not keep:
                    listed += [i for i in order if i not in listed]
                first = (budget.deadline - budget.t0) * float(self.params["first_share"]) if t == 0 else 0.0
                cap = int(self.params["first_expansions"] if t == 0 else self.params["max_expansions"])
                new, planned = self._plan(ctx, Q, listed, budget, rng, int(self.params["attempts"]), first, cap, kept)
                paths = {i: p for i, p in paths.items() if i in kept}
                paths.update(new)
                start = {i: (start[i] if i in kept else t) for i in paths}
                order = [i for i in order if i in kept] + planned + [i for i in order if i not in paths]
                last_plan, replans = t, replans + 1
            prio.rank = {i: k for k, i in enumerate(i for i in order if i in paths)}
            prefer.next = {i: ctx.space[i].pose(at(i, t + 1)) for i in paths}
            gen.time = t
            Qn = gen.step(Q, gen.order(Q, elapsed), elapsed)
            if Qn is None or not step_valid(ctx, Q, Qn):
                return Result("failed", stats={"steps": t, "replans": replans, "reason": "no valid step"})
            Q = Qn
            elapsed = [0 if ctx.at_goal(i, Q[i]) else elapsed[i] + 1 for i in range(n)]
            configs.append(Q)
        if all(ctx.at_goal(i, Q[i]) for i in range(n)):
            return Result("solved", Plan.from_configs([ctx.poses_all(c) for c in configs]),
                          stats={"steps": max_steps, "replans": replans})
        return Result("failed", stats={"steps": max_steps, "replans": replans, "reason": "step limit",
                                       "at_goal": sum(ctx.at_goal(i, Q[i]) for i in range(n))})
