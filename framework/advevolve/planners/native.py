"""The native (C++) reservation table and space-time A*, used when built (scripts/build_stcore.sh).

`native/stcore/stcore.cpp` ports `Reservations` and `space_time_astar` from :mod:`planners.common` line by line;
the Python versions stay the reference and the fallback, and tests/test_stcore.py checks that both return identical
paths. Set ADVEVOLVE_NATIVE=0 to force the Python versions.

Each agent kind's pose graph is exported once (cached on its CSpace) as flat arrays: the cells of every pose, the
successors of every pose in Python's order, and the sweep cells of every turn.
"""
from __future__ import annotations

import importlib.util
import os
import sysconfig
from pathlib import Path
from typing import List, Optional

import numpy as np

from ..core.cspace import Context, CSpace

_MODULE = None


def module():
    """The compiled extension, or None if it is not built (or disabled)."""
    global _MODULE
    if _MODULE is None:
        _MODULE = False
        path = Path(__file__).resolve().parents[2] / "native" / "stcore" / "build" / f"_stcore{sysconfig.get_config_var('EXT_SUFFIX')}"
        if os.environ.get("ADVEVOLVE_NATIVE", "1") != "0" and path.exists():
            spec = importlib.util.spec_from_file_location("_stcore", path)
            mod = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(mod)
                _MODULE = mod
            except ImportError:
                pass
    return _MODULE or None


def available() -> bool:
    return module() is not None


def _table(sp: CSpace):
    t = getattr(sp, "_native_table", None)
    if t is None:
        valid = sp.valid.reshape(-1)          # pid = (h * H + y) * W + x
        cell_off, cell_data, succ_off, succ_q, sw_off, sw_data = [0], [], [0], [], [0], []
        for pid in range(sp.n_poses):
            if valid[pid]:
                cell_data.extend(sorted(sp.cells(pid)))
                for q, turn in sp.succ(pid):
                    succ_q.append(q)
                    if turn and q != pid and sp.sem.rotation_sweep:
                        sw_data.extend(sorted(sp.sweep(pid, turn)))
                    sw_off.append(len(sw_data))
            cell_off.append(len(cell_data))
            succ_off.append(len(succ_q))
        arr = lambda v: np.asarray(v, dtype=np.int32)
        t = module().Table(sp.n_poses, arr(cell_off), arr(cell_data), arr(succ_off), arr(succ_q), arr(sw_off), arr(sw_data))
        sp._native_table = t
    return t


def _goal_masks(ctx: Context) -> List[np.ndarray]:
    m = getattr(ctx, "_native_goals", None)
    if m is None:
        m = []
        for i in range(ctx.n):
            g = np.zeros(ctx.space[i].n_poses, dtype=np.uint8)
            g[list(ctx.goal_sets[i])] = 1
            m.append(g)
        ctx._native_goals = m
    return m


class NativeReservations:
    """Same interface as planners.common.Reservations (add_path, hold, step_ok, can_park, occupant, horizon)."""

    native = True

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self._r = module().Reservations([_table(ctx.space[i]) for i in range(ctx.n)], bool(ctx.sem.following), ctx.H * ctx.W)
        self._goals = _goal_masks(ctx)

    @property
    def horizon(self) -> int:
        return self._r.horizon

    def add_path(self, i: int, path) -> None:
        self._r.add_path(i, [int(p) for p in path])

    def hold(self, i: int, pid: int, k: int) -> None:
        self._r.hold(i, int(pid), int(k))

    def step_ok(self, i: int, a: int, b: int, t: int) -> bool:
        return self._r.step_ok(i, int(a), int(b), int(t))

    def can_park(self, i: int, p: int, t: int) -> bool:
        return self._r.can_park(i, int(p), int(t))

    def occupant(self, t: int, c: int) -> Optional[int]:
        return self._r.occupant(int(t), int(c))

    def astar(self, i: int, start: int, seconds: float, max_expansions: int, extra_horizon: Optional[int]):
        return module().astar(self._r, i, int(start), self.ctx.dist[i], self._goals[i], int(max_expansions),
                              -1 if extra_horizon is None else int(extra_horizon), float(seconds))
