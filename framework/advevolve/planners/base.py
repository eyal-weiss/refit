"""Planner interface and family registry."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type

from ..core.cspace import Context
from ..core.plan import Plan
from ..slots.api import World
from ..slots.runtime import SlotRuntime, make_runtimes
from ..slots.spec import SlotSpec
from .common import Budget

STATUSES = ("solved", "timeout", "failed", "no_solution")


@dataclass
class Result:
    status: str                       # one of STATUSES
    plan: Optional[Plan] = None
    runtime: float = 0.0
    stats: Dict[str, Any] = field(default_factory=dict)


class Planner:
    """Base class. Subclasses set ``family`` and ``slot_specs`` and implement ``_solve``."""

    family: str = "base"
    slot_specs: List[SlotSpec] = []
    default_params: Dict[str, Any] = {}

    def __init__(self, sources: Optional[Dict[str, str]] = None, params: Optional[Dict[str, Any]] = None,
                 seed: int = 0):
        params = dict(params or {})
        # Reserved for every family: may slot code keep state between calls within this run? (loader)
        self.slot_memory = bool(params.pop("slot_memory", True))
        # Reserved too: expose the host's planning primitives to slot code as view.toolbox (slots/toolbox.py, step 3b)
        self.toolbox = bool(params.pop("toolbox", False))
        self.slots: Dict[str, SlotRuntime] = make_runtimes(self.slot_specs, sources, self.slot_memory)
        self.params = {**self.default_params, **params}
        unknown = set(self.params) - set(self.default_params)
        if unknown:
            raise KeyError(f"{self.family}: unknown params {sorted(unknown)}")
        self.seed = seed
        self.rng = random.Random(seed)

    def solve(self, ctx: Context, time_limit: float) -> Result:
        budget = Budget(time_limit)
        world = World(ctx)
        if self.toolbox:
            from ..slots.toolbox import Toolbox
            world.toolbox = Toolbox(ctx, budget)
        if ctx.solvable_individually():
            res = Result("no_solution", stats={"reason": "some agent cannot reach its goal alone",
                                               "agents": ctx.solvable_individually()[:10]})
        else:
            res = self._solve(ctx, world, budget)
        res.runtime = budget.elapsed()
        res.stats["slots"] = [rt.stats() for rt in self.slots.values()]
        return res

    def _solve(self, ctx: Context, world: World, budget: Budget) -> Result:
        raise NotImplementedError


FAMILIES: Dict[str, Type[Planner]] = {}


def register_family(cls: Type[Planner]) -> Type[Planner]:
    FAMILIES[cls.family] = cls
    return cls


def make_planner(family: str, sources: Optional[Dict[str, str]] = None,
                 params: Optional[Dict[str, Any]] = None, seed: int = 0) -> Planner:
    try:
        cls = FAMILIES[family]
    except KeyError:
        raise KeyError(f"unknown planner family {family!r}; known: {sorted(FAMILIES)}") from None
    return cls(sources, params, seed)


def is_permutation(out, n: int) -> bool:
    return isinstance(out, (list, tuple)) and len(out) == n and sorted(out) == list(range(n))
