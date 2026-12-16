"""LaCAM for large agents: lazy search over joint configurations.

High level: depth-first search over joint configurations. Each high-level node
keeps a lazily expanded tree of constraints ("agent i moves to pose q next"),
built in the node's agent order. For every constraint the configuration
generator (large-agent PIBT, with evolvable slots) proposes a successor that
satisfies it. The host checks every proposal with :func:`step_valid`.

Completeness (for any code in the slots): the constraint tree of a node
eventually fixes every agent's next pose, so every valid successor of every
reached configuration is eventually considered, whatever the generator
returns; the configuration space is finite. Hence LaCAM finds a solution if
one exists, and reports ``no_solution`` once the search space is exhausted.
See docs/guarantees.md for the argument and its assumptions.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

from ..core.cspace import Context
from ..core.plan import Plan
from ..slots.api import World
from .base import Planner, Result, register_family
from .common import Budget, step_valid
from .generator_slot import GENERATOR, SlotGenerator
from .pibt import PIBTGenerator, make_pibt_slots


class _Constraint:
    __slots__ = ("parent", "who", "where", "depth")

    def __init__(self, parent: Optional["_Constraint"], who: int, where: int, depth: int):
        self.parent, self.who, self.where, self.depth = parent, who, where, depth

    def items(self) -> List[Tuple[int, int]]:
        out = []
        c = self
        while c is not None and c.depth > 0:
            out.append((c.who, c.where))
            c = c.parent
        return out[::-1]


class _Node:
    __slots__ = ("Q", "parent", "elapsed", "order", "tree", "depth")

    def __init__(self, Q: Tuple[int, ...], parent: Optional["_Node"], elapsed: List[int], order: List[int]):
        self.Q, self.parent, self.elapsed, self.order = Q, parent, elapsed, order
        self.tree = deque([_Constraint(None, -1, -1, 0)])
        self.depth = 0 if parent is None else parent.depth + 1


@register_family
class LaCAM(Planner):
    family = "lacam"
    slot_specs = list(make_pibt_slots("lacam")) + [GENERATOR]
    default_params = {"shuffle_successors": True, "max_generator_calls": 0}   # 0 = no deterministic budget

    def _solve(self, ctx: Context, world: World, budget: Budget) -> Result:
        gen = PIBTGenerator(ctx, world, self.slots["lacam.agent_priority"], self.slots["lacam.rank_moves"])
        if not self.slots["lacam.generator"].is_default:
            gen = SlotGenerator(gen, self.slots["lacam.generator"])
        n = ctx.n
        Q0 = tuple(ctx.start)
        el0 = [0] * n
        root = _Node(Q0, None, el0, gen.order(Q0, el0))
        explored: Dict[Tuple[int, ...], _Node] = {Q0: root}
        open_: List[_Node] = [root]
        stats = {"high_level_nodes": 1, "generator_calls": 0, "generator_fail": 0, "rejected_steps": 0,
                 "call_limit": self.params["max_generator_calls"]}
        limit = self.params["max_generator_calls"]
        while open_:
            if budget.expired() or (limit and stats["generator_calls"] >= limit):
                stats["explored"] = len(explored)
                stats["reason"] = "time" if budget.expired() else "generator call budget"
                return Result("timeout", stats=stats)
            N = open_[-1]
            if all(ctx.at_goal(i, N.Q[i]) for i in range(n)):
                configs = []
                node = N
                while node is not None:
                    configs.append(ctx.poses_all(node.Q))
                    node = node.parent
                stats["explored"] = len(explored)
                return Result("solved", Plan.from_configs(configs[::-1]), stats=stats)
            if not N.tree:
                open_.pop()
                continue
            C = N.tree.popleft()
            if C.depth < n:
                i = N.order[C.depth]
                succ = [q for q, _ in ctx.space[i].succ(N.Q[i])]
                if self.params["shuffle_successors"]:
                    self.rng.shuffle(succ)
                for q in succ:
                    N.tree.append(_Constraint(C, i, q, C.depth + 1))
            cons = C.items()
            if len(cons) == n:
                # Fully constrained: the successor is determined. The host builds it
                # itself, so completeness never depends on what the generator does.
                Qn = [0] * n
                for i, q in cons:
                    Qn[i] = q
            else:
                gen.time = N.depth
                stats["generator_calls"] += 1
                # Slot code runs inside SlotGenerator, which catches its errors; an exception
                # reaching here is a host bug and must surface, not be counted as "no successor".
                Qn = gen.step(N.Q, N.order, N.elapsed, cons)
                if Qn is None:
                    stats["generator_fail"] += 1
                    continue
                if not isinstance(Qn, (list, tuple)) or len(Qn) != n:
                    stats["rejected_steps"] += 1
                    continue
            if any(Qn[i] != q for i, q in cons) or not step_valid(ctx, N.Q, Qn):
                stats["rejected_steps"] += 1
                continue
            Qn = tuple(Qn)
            M = explored.get(Qn)
            if M is not None:
                open_.append(M)
                continue
            el = [0 if ctx.at_goal(i, Qn[i]) else N.elapsed[i] + 1 for i in range(n)]
            M = _Node(Qn, N, el, gen.order(Qn, el))
            explored[Qn] = M
            open_.append(M)
            stats["high_level_nodes"] += 1
        stats["explored"] = len(explored)
        return Result("no_solution", stats=stats)
