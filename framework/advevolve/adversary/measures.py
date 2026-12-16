"""Structural measures of a map relative to a fleet (QD behaviour descriptors).

QD-MAPPER indexes maps by obstacle count and tile-pattern KL divergence. For
large agents, what matters is how the free space compares with the bodies:
where the largest body fits, where it can turn, how many chokepoints its
configuration space has. Every measure is in [0, 1] (clipped) so archives
can use fixed ranges.
"""
from __future__ import annotations

from typing import Callable, Dict, Sequence

import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_cdt, label

from ..core.cspace import CSpace
from ..core.geometry import footprint
from ..core.instance import AgentKind, Semantics
from ..core.motion import rotates


def _largest(kinds: Sequence[AgentKind]) -> AgentKind:
    return max(kinds, key=lambda k: (k.shape.area, max(k.shape.length, k.shape.width)))


def density(grid: np.ndarray, kinds, sem) -> float:
    return float(grid.mean())


def unreachable_free(grid: np.ndarray, kinds, sem) -> float:
    """Fraction of free cells the largest body can never cover (too narrow for it)."""
    k = _largest(kinds)
    sp = CSpace(grid, k, sem)
    cover = np.zeros_like(grid)
    H, W = grid.shape
    for h in (range(4) if rotates(k.motion) else (0,)):
        ys, xs = np.nonzero(sp.valid[h])
        for a, b in footprint(k.shape, h):
            cover[ys + b, xs + a] = True
    free = ~grid
    return float(1.0 - cover[free].sum() / max(1, free.sum()))


def fragmentation(grid: np.ndarray, kinds, sem) -> float:
    """1 - (largest connected component / all valid positions) for the largest body."""
    k = _largest(kinds)
    sp = CSpace(grid, k, sem)
    lab, n = label(sp.valid[0])
    if n == 0:
        return 1.0
    sizes = np.bincount(lab.ravel())[1:]
    return float(1.0 - sizes.max() / sizes.sum())


def chokepoints(grid: np.ndarray, kinds, sem) -> float:
    """Articulation points of the largest body's position graph, per 100 positions (clipped to 1)."""
    k = _largest(kinds)
    sp = CSpace(grid, k, sem)
    ys, xs = np.nonzero(sp.valid[0])
    if len(ys) == 0:
        return 1.0
    g = nx.Graph()
    pos = set(zip(xs.tolist(), ys.tolist()))
    for (x, y) in pos:
        g.add_node((x, y))
        for dx, dy in ((1, 0), (0, 1)):
            if (x + dx, y + dy) in pos:
                g.add_edge((x, y), (x + dx, y + dy))
    n_art = sum(1 for _ in nx.articulation_points(g))
    return float(min(1.0, 100.0 * n_art / len(pos) / 10.0))


def rotation_room(grid: np.ndarray, kinds, sem) -> float:
    """Fraction of the largest rotating body's valid poses where it can turn."""
    rot = [k for k in kinds if rotates(k.motion)]
    if not rot:
        return 0.0
    k = _largest(rot)
    sp = CSpace(grid, k, sem)
    n_valid = sum(int(sp.valid[h].sum()) for h in range(4))
    if n_valid == 0:
        return 0.0
    n_turn = sum(int(sp._turn_ok[(h, 1)].sum()) for h in range(4))
    return float(n_turn / n_valid)


def narrowness(grid: np.ndarray, kinds, sem) -> float:
    """Mean free-space clearance (chessboard distance) relative to the largest body's width, inverted."""
    k = _largest(kinds)
    clear = distance_transform_cdt(~grid, metric="chessboard")
    free = ~grid
    if not free.any():
        return 1.0
    rel = clear[free].mean() / max(1, min(k.shape.length, k.shape.width))
    return float(np.clip(1.0 / (1.0 + rel), 0.0, 1.0))


MEASURES: Dict[str, Callable] = {
    "density": density,
    "unreachable_free": unreachable_free,
    "fragmentation": fragmentation,
    "chokepoints": chokepoints,
    "rotation_room": rotation_room,
    "narrowness": narrowness,
}


def compute(grid: np.ndarray, kinds: Sequence[AgentKind], names: Sequence[str],
            sem: Semantics = Semantics()) -> np.ndarray:
    return np.array([MEASURES[n](grid, kinds, sem) for n in names], dtype=float)
