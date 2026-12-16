"""Adapter for LA-MAPF (baselines, no slots): LA-LaCAM, LA-CBS and LA-CBSH2-RTC.

Zhuo Yao, LayeredMAPF, github.com/JoeYao-bit/LayeredMAPF (MIT), branch
``minimize_dependency_remote_250621_breakloop``.

Upstream plans for its own block agents, which only move forward and whose turn
sweep is a strict subset of ours. The driver (``native/lamapf/driver.cpp``)
instead hands the solvers "table agents": footprints, legal steps and the cells
each step touches, all computed here from AdvEvolve's geometry. So they plan in
our exact semantics, for every motion model and pivot.

- Following is forbidden there: a step blocks its start, end and sweep cells for
  the whole step. On instances that allow following, plans are still valid,
  only conservative.
- Goals need a heading there. A goal with any heading gets the heading closest
  to the start whose footprint misses the goals fixed so far (start heading on
  ties).
- Upstream's own conflict checks have known gaps (e.g. the CBS target-conflict
  loop skips the last step of the longer path), so every plan goes through our
  validator like any other planner's.

The binary comes from ``$ADVEVOLVE_LAMAPF`` or ``native/lamapf/build/lamapf_driver``
(built by ``scripts/build_lamapf.sh``).
"""
from __future__ import annotations

import math
import os
import subprocess
import tempfile
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from ..core.cspace import UNREACHABLE, Context
from ..core.geometry import cells_at, footprint, rotation_sweep
from ..core.instance import AgentKind
from ..core.motion import actions
from ..core.plan import Plan
from ..slots.api import World
from .base import Planner, Result, register_family
from .common import Budget

_DEFAULT = Path(__file__).resolve().parents[2] / "native/lamapf/build/lamapf_driver"
_TABLES: Dict[Tuple[AgentKind, bool], str] = {}


def _binary() -> Path:
    path = Path(os.environ.get("ADVEVOLVE_LAMAPF", _DEFAULT))
    if not path.exists():
        raise FileNotFoundError(f"LA-MAPF driver not found at {path}; run scripts/build_lamapf.sh "
                                f"or set ADVEVOLVE_LAMAPF")
    return path


def _offsets(cells) -> str:
    cells = sorted(set(cells))
    return " ".join([str(len(cells))] + [f"{dx} {dy}" for dx, dy in cells])


def _table(kind: AgentKind, sweep: bool) -> str:
    """The driver's description of one agent kind (kind id and radius are filled in by the caller)."""
    key = (kind, sweep)
    if key not in _TABLES:
        fps = [footprint(kind.shape, h) for h in range(4)]
        lines = [f"fp {h} {_offsets(fps[h])}" for h in range(4)]
        steps = []
        radius = 0.0
        for h in range(4):
            for act in actions(kind.motion):
                if act.is_wait:
                    continue
                dx, dy, h2 = act.apply((0, 0, h))
                touched = set(fps[h]) | {(dx + a, dy + b) for a, b in fps[h2]}
                if act.turn and sweep:
                    touched |= set(rotation_sweep(kind.shape, h, act.turn))
                radius = max([radius] + [math.hypot(a, b) for a, b in touched])
                steps.append(f"step {h} {dx} {dy} {h2} {_offsets(touched)}")
        _TABLES[key] = f"radius {radius:.4f}\n" + "\n".join(lines + [f"steps {len(steps)}"] + steps)
    return _TABLES[key]


def _distances_from(space, start: int) -> np.ndarray:
    d = np.full(space.n_poses, UNREACHABLE, dtype=np.int32)
    d[start] = 0
    q = deque([start])
    while q:
        u = q.popleft()
        for v, _ in space.succ(u):
            if d[v] > d[u] + 1:
                d[v] = d[u] + 1
                q.append(v)
    return d


def goal_headings(ctx: Context, max_nodes: int = 20000) -> List[int]:
    """A heading for every goal such that goal footprints are disjoint (see the module docstring).

    Depth-first over agents with the fewest distinct goal footprints first, each agent's headings in
    order of distance from its start; greedy if the search exceeds ``max_nodes``."""
    options = []   # per agent: [(heading, goal cells)], preferred first
    for i, a in enumerate(ctx.inst.agents):
        gx, gy, gh = a.goal
        if gh is not None:
            hs = [gh]
        else:
            sp = ctx.space[i]
            d = _distances_from(sp, ctx.start[i])
            cands = sorted((int(d[sp.pid(gx, gy, h)]), h != a.start[2], h) for h in range(4)
                           if sp.valid[h, gy, gx] and d[sp.pid(gx, gy, h)] < UNREACHABLE)
            hs = [h for *_, h in cands] or [a.start[2]]
        options.append([(h, cells_at(a.kind.shape, gx, gy, h)) for h in hs])
    order = sorted(range(len(options)), key=lambda i: len({c for _, c in options[i]}))
    pick: Dict[int, int] = {}
    taken: set = set()
    nodes = 0

    def dfs(k: int) -> bool:
        nonlocal nodes
        if k == len(order):
            return True
        i = order[k]
        for h, cells in options[i]:
            nodes += 1
            if nodes > max_nodes:
                return False
            if cells & taken:
                continue
            pick[i] = h
            taken.update(cells)
            if dfs(k + 1):
                return True
            taken.difference_update(cells)
        return False

    if dfs(0):
        return [pick[i] for i in range(len(options))]
    taken.clear()
    out = []
    for opts in options:   # greedy fallback; the solver then reports the overlap
        h, cells = next(((h, c) for h, c in opts if not c & taken), opts[0])
        taken |= cells
        out.append(h)
    return out


@register_family
class LAMAPF(Planner):
    family = "lamapf"
    slot_specs = []
    default_params = {"solver": "lacam", "threads": 1}

    def _solve(self, ctx: Context, world: World, budget: Budget) -> Result:
        inst = ctx.inst
        # bp-* / bl-*: the solver inside the author's bipartition (Layered LA-MAPF) or Break Loops decomposition
        if self.params["solver"] not in ("lacam", "cbs", "cbsh2rtc", "bp-cbs", "bp-lacam", "bl-cbs", "bl-lacam"):
            raise ValueError(f"lamapf: unknown solver {self.params['solver']!r}")
        kinds = {k: n for n, k in enumerate(inst.kinds())}
        goals = goal_headings(ctx)
        rows = ["".join("@" if c else "." for c in row) for row in inst.grid]
        limit = max(0.05, budget.remaining() - 0.2)
        text = ["advevolve-lamapf 1", f"grid {inst.width} {inst.height}", *rows,
                f"solver {self.params['solver']}", f"time_limit {limit:.3f}", f"seed {self.seed}",
                f"threads {self.params['threads']}", f"kinds {len(kinds)}"]
        for k, n in kinds.items():
            text += [f"kind {n}", _table(k, inst.semantics.rotation_sweep)]
        text.append(f"agents {inst.n_agents}")
        text += [f"{kinds[a.kind]} {a.start[0]} {a.start[1]} {a.start[2]} {a.goal[0]} {a.goal[1]} {g}"
                 for a, g in zip(inst.agents, goals)]
        with tempfile.TemporaryDirectory(prefix="lamapf_") as d:
            f = Path(d) / "instance.txt"
            f.write_text("\n".join(text) + "\n")
            try:
                r = subprocess.run([str(_binary()), str(f)], capture_output=True, text=True,
                                   timeout=budget.remaining() + 2.0)
            except subprocess.TimeoutExpired:
                return Result("timeout", stats={"reason": "driver exceeded the time limit"})
        out = {}
        paths = []
        for line in r.stdout.splitlines():
            key, _, rest = line.partition(" ")
            if key == "path":
                v = [int(x) for x in rest.split()]
                paths.append([tuple(v[2 + 3 * t: 5 + 3 * t]) for t in range(v[1])])
            else:
                out[key] = rest
        stats = {"solver": self.params["solver"], "precompute_s": float(out.get("precompute_s", "nan")),
                 "goal_headings_fixed": sum(a.goal[2] is None for a in inst.agents)}
        if inst.semantics.following:
            stats["semantics"] = "following forbidden (conservative)"
        for k in ("levels", "largest_level"):            # decomposition-wrapped solvers (bp-*, bl-*)
            if k in out:
                stats[k] = int(out[k])
        if r.returncode != 0 or "status" not in out:
            stats["reason"] = (out.get("status") or r.stderr.strip()[-300:] or f"exit {r.returncode}")
            return Result("failed", stats=stats)
        if out["status"] != "solved":
            if out.get("solvable") == "0":
                stats["reason"] = "upstream precomputation: overlapping starts/goals or unusable pose"
            return Result("timeout" if budget.expired() or float(out.get("time_s", 0)) >= limit * 0.95
                          else "failed", stats=stats)
        stats["time_s"] = float(out["time_s"])
        return Result("solved", Plan(paths).trimmed(), stats=stats)
