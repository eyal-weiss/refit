"""Adapter for the published MD-PIBT large-agent solver (baseline, no slots).

Jiang, Zhang, Veerapaneni, Li, "Planning over MAPF Agent Dependencies via
Multi-Dependency PIBT", IROS 2026. Code: github.com/lunjohnzhang/MD-PIBT (MIT),
file ``oneshot/MDPIBT_bigagents/multi_size_MDPIBT.py``.

Supported setting (the one MD-PIBT implements): square agents, model 1
(``translate4``), following allowed. Other instances return ``failed`` with a
reason. Agents are anchored by their top-left cell there, by their pivot cell
here; the adapter converts both ways. The solver's own validity check is
commented out upstream, so every plan goes through our validator like any
other planner's.

The module path comes from ``$ADVEVOLVE_MDPIBT`` or defaults to
``<project>/external/MD-PIBT/...``. Its debugging trap (``pdb.set_trace()`` in
an "impossible" branch) is replaced by an exception, and ``tqdm`` by a stub.
"""
from __future__ import annotations

import importlib.util
import os
import random
import sys
import types
from pathlib import Path
from typing import Optional

import numpy as np

from ..core.cspace import Context
from ..core.geometry import footprint
from ..core.plan import Plan
from ..slots.api import World
from .base import Planner, Result, register_family
from .common import Budget

_DEFAULT = Path(__file__).resolve().parents[3] / "external/MD-PIBT/oneshot/MDPIBT_bigagents/multi_size_MDPIBT.py"
_MODULE: Optional[types.ModuleType] = None


class MDPIBTInternalError(RuntimeError):
    pass


def _trap():
    raise MDPIBTInternalError("MD-PIBT reached pdb.set_trace() (replan requested with no parents)")


def _load() -> types.ModuleType:
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    path = Path(os.environ.get("ADVEVOLVE_MDPIBT", _DEFAULT))
    if not path.exists():
        raise FileNotFoundError(f"MD-PIBT source not found at {path}; clone github.com/lunjohnzhang/MD-PIBT "
                                f"into external/ or set ADVEVOLVE_MDPIBT")
    if "tqdm" not in sys.modules:
        stub = types.ModuleType("tqdm")

        class _Bar:
            def __init__(self, *a, **k):
                pass

            def update(self, *a, **k):
                pass

            def close(self):
                pass

        stub.tqdm = _Bar
        sys.modules["tqdm"] = stub
    spec = importlib.util.spec_from_file_location("mdpibt_upstream", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.pdb = types.SimpleNamespace(set_trace=_trap)
    mod.print = lambda *a, **k: None   # silence per-run prints inside the module
    _MODULE = mod
    return mod


@register_family
class MDPIBT(Planner):
    family = "mdpibt"
    slot_specs = []
    default_params = {"window_size": 3, "max_replans": 100, "commit_steps": 1, "max_bump_agents": 1000,
                      "find_path_strat": "EPIBT", "allow_replan_l2h": True, "parent_selection_strat": "10",
                      "max_steps_mult": 10}

    def _solve(self, ctx: Context, world: World, budget: Budget) -> Result:
        inst = ctx.inst
        why = None
        if not inst.semantics.following:
            why = "MD-PIBT implements following-allowed semantics only"
        for a in inst.agents:
            if a.kind.motion != "translate4":
                why = "MD-PIBT supports translate4 (model 1) only"
            elif a.kind.shape.length != a.kind.shape.width:
                why = "MD-PIBT supports square agents only"
        if why:
            return Result("failed", stats={"reason": why})
        mod = _load()
        grid = inst.grid.astype(int)
        sizes = [a.kind.shape.length for a in inst.agents]
        offs = []   # top-left cell of each body relative to its pivot cell
        for a in inst.agents:
            fp = footprint(a.kind.shape, a.start[2])
            offs.append((min(c[0] for c in fp), min(c[1] for c in fp)))
        starts = np.array([(a.start[1] + oy, a.start[0] + ox) for a, (ox, oy) in zip(inst.agents, offs)], dtype=int)
        goals = np.array([(a.goal[1] + oy, a.goal[0] + ox) for a, (ox, oy) in zip(inst.agents, offs)], dtype=int)
        inflated = {s: mod.inflate_map(grid, s) for s in set(sizes)}
        dists = [mod.compute_distances_bfs(inflated[s], tuple(g)) for s, g in zip(sizes, goals)]
        valid = [d[s[0], s[1]] for d, s in zip(dists, starts) if d[s[0], s[1]] != -1]
        max_steps = self.params["max_steps_mult"] * (max(valid) if valid else 200)
        args = types.SimpleNamespace(timeLimit=max(1, int(budget.remaining())), **{
            k: v for k, v in self.params.items() if k != "max_steps_mult"})
        np.random.seed(self.seed)
        random.seed(self.seed)
        try:
            path, soc, makespan, at_goal, success, *_ = mod.simulate(
                grid, inflated, dists, starts, goals, max_steps, args, sizes)
        except MDPIBTInternalError as e:
            return Result("failed", stats={"reason": str(e)})
        stats = {"upstream_soc": int(soc), "upstream_makespan": int(makespan),
                 "agents_at_goal": int(at_goal), "steps": int(len(path) - 1)}
        if not success:
            return Result("timeout" if budget.expired() else "failed", stats=stats)
        paths = []
        for i, (ox, oy) in enumerate(offs):
            h = inst.agents[i].start[2]
            paths.append([(int(c) - ox, int(r) - oy, h) for r, c in path[:, i, :]])
        return Result("solved", Plan(paths).trimmed(), stats=stats)
