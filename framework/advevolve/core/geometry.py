"""Rigid rectangular bodies on a grid: footprints and rotation sweeps.

Conventions
-----------
* Cell (x, y) is the unit square [x, x+1] x [y, y+1]. Maps are numpy arrays
  indexed ``grid[y, x]``.
* Headings: 0 = +x, 1 = +y, 2 = -x, 3 = -y. Turning by +1 is a +90 degree
  (counter-clockwise) rotation.
* A body is a ``length`` x ``width`` rectangle. At heading 0 its length runs
  along +x. Model 1 agents keep their heading forever; model 2 agents rotate.
* A body rotates about a fixed pivot. Only two pivot types keep a rotated body
  aligned with the grid: the centre of a cell ("cell" pivot) or a lattice
  corner ("corner" pivot). A pose ``(x, y, h)`` names the reference cell of the
  pivot: the pivot sits at the centre of cell (x, y), or at its lower-left
  corner (x, y).
* Footprints and sweeps are stored as integer offsets from the reference cell,
  so one table serves every position on every map.

Rotation sweep
--------------
A turning body occupies every cell whose interior meets the area swept by the
body's interior while it turns by 90 degrees (cells it only touches at an edge
or a corner are excluded). Because the body is convex and contains the pivot,
the swept area is star-shaped about the pivot, with radial function
``r_sweep(beta) = max_{phi in [0, pi/2]} r_body(beta - s*phi)``. We evaluate it
on ``N_RAYS`` rays and test each candidate cell along every ray. Overlaps
thinner than about 1e-3 cells can be missed; tests check the result against
brute-force sampling.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, FrozenSet, Optional, Tuple

import numpy as np
from scipy.ndimage import maximum_filter1d

HEADING_VECTORS: Tuple[Tuple[int, int], ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))
N_RAYS = 1 << 15
_EPS = 1e-9

Offsets = Tuple[Tuple[int, int], ...]


def _rot(u: float, v: float, h: int) -> Tuple[float, float]:
    """Rotate (u, v) by h * 90 degrees counter-clockwise."""
    for _ in range(h % 4):
        u, v = -v, u
    return u, v


@dataclass(frozen=True)
class BodyShape:
    """A rectangular body with a rotation pivot.

    ``pivot`` is given in body coordinates at heading 0, where the body spans
    [0, length] x [0, width]. ``None`` picks the geometric centre when length
    and width have the same parity, and otherwise the centre of the cell
    nearest to it (ties broken towards the rear and right).
    """

    length: int
    width: int
    pivot: Optional[Tuple[float, float]] = None
    _pivot: Tuple[float, float] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.length < 1 or self.width < 1:
            raise ValueError("body dimensions must be >= 1")
        if self.pivot is None:
            if self.length % 2 == self.width % 2:
                p = (self.length / 2, self.width / 2)
            else:
                px = self.length / 2 if self.length % 2 else self.length / 2 - 0.5
                py = self.width / 2 if self.width % 2 else self.width / 2 - 0.5
                p = (px, py)
        else:
            p = (float(self.pivot[0]), float(self.pivot[1]))
        fx, fy = p[0] % 1.0, p[1] % 1.0
        if not ((fx == 0.5 and fy == 0.5) or (fx == 0.0 and fy == 0.0)):
            raise ValueError(f"pivot {p} must be a cell centre or a lattice corner")
        if not (0 <= p[0] <= self.length and 0 <= p[1] <= self.width):
            raise ValueError(f"pivot {p} must lie inside the body")
        object.__setattr__(self, "_pivot", p)
        for h in range(4):
            if (0, 0) not in footprint(self, h):
                raise ValueError(f"pivot {p}: the reference cell must be covered by the body at every "
                                 f"heading (heading {h} fails); move the pivot inside the body")

    @property
    def pivot_point(self) -> Tuple[float, float]:
        return self._pivot

    @property
    def pivot_type(self) -> str:
        return "cell" if self._pivot[0] % 1.0 == 0.5 else "corner"

    @property
    def area(self) -> int:
        return self.length * self.width

    @property
    def name(self) -> str:
        return f"{self.length}x{self.width}"

    def bounds(self, heading: int) -> Tuple[float, float, float, float]:
        """Body rectangle relative to the pivot at a heading: (x0, x1, y0, y1)."""
        px, py = self._pivot
        corners = [_rot(u - px, v - py, heading)
                   for u in (0, self.length) for v in (0, self.width)]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        return min(xs), max(xs), min(ys), max(ys)

    def to_dict(self) -> dict:
        d = {"length": self.length, "width": self.width}
        if self.pivot is not None:
            d["pivot"] = list(self.pivot)
        return d

    @staticmethod
    def from_dict(d: dict) -> "BodyShape":
        piv = d.get("pivot")
        return BodyShape(int(d["length"]), int(d["width"]),
                         tuple(piv) if piv is not None else None)


def _pivot_shift(shape: BodyShape) -> float:
    """Offset from the reference cell's lower-left corner to the pivot."""
    return 0.5 if shape.pivot_type == "cell" else 0.0


@lru_cache(maxsize=None)
def footprint(shape: BodyShape, heading: int) -> Offsets:
    """Cells covered by the body at a heading, as offsets from the reference cell."""
    c = _pivot_shift(shape)
    x0, x1, y0, y1 = shape.bounds(heading)
    ax0, ax1 = int(round(x0 + c)), int(round(x1 + c))
    ay0, ay1 = int(round(y0 + c)), int(round(y1 + c))
    return tuple((a, b) for a in range(ax0, ax1) for b in range(ay0, ay1))


def _radial(bounds: Tuple[float, float, float, float], betas: np.ndarray) -> np.ndarray:
    """Distance from the pivot (origin) to the rectangle boundary along each ray."""
    x0, x1, y0, y1 = bounds
    cx, sy = np.cos(betas), np.sin(betas)
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(cx > 0, x1 / cx, np.where(cx < 0, x0 / cx, np.inf))
        ty = np.where(sy > 0, y1 / sy, np.where(sy < 0, y0 / sy, np.inf))
    return np.minimum(tx, ty)


@lru_cache(maxsize=None)
def rotation_sweep(shape: BodyShape, heading: int, turn: int) -> Offsets:
    """Cells whose interior the body's interior meets while turning by ``turn``
    (+1 or -1) quarter turns from ``heading``. Includes both end footprints."""
    if turn not in (1, -1):
        raise ValueError("turn must be +1 or -1")
    n = N_RAYS
    q = n // 4
    betas = (np.arange(n) + 0.5) * (2 * np.pi / n)
    r = _radial(shape.bounds(heading), betas)
    centred = maximum_filter1d(r, size=q + 1, mode="wrap")
    # centred[k] = max r[k - q/2 .. k + q/2]; shift to the window swept by the turn.
    r_sweep = np.roll(centred, q // 2) if turn == 1 else np.roll(centred, -(q // 2))

    c = _pivot_shift(shape)
    x0, x1, y0, y1 = shape.bounds(heading)
    rmax = max(np.hypot(x, y) for x in (x0, x1) for y in (y0, y1))
    lo, hi = int(np.floor(-rmax + c)) - 1, int(np.ceil(rmax + c)) + 1
    cx, sy = np.cos(betas), np.sin(betas)
    cells = []
    for a in range(lo, hi + 1):
        u0, u1 = a - c, a - c + 1
        with np.errstate(divide="ignore", invalid="ignore"):
            tx_a, tx_b = u0 / cx, u1 / cx
        tx_in, tx_out = np.minimum(tx_a, tx_b), np.maximum(tx_a, tx_b)
        for b in range(lo, hi + 1):
            v0, v1 = b - c, b - c + 1
            with np.errstate(divide="ignore", invalid="ignore"):
                ty_a, ty_b = v0 / sy, v1 / sy
            t_in = np.maximum(np.maximum(tx_in, np.minimum(ty_a, ty_b)), 0.0)
            t_out = np.minimum(np.minimum(tx_out, np.maximum(ty_a, ty_b)), r_sweep)
            if np.any(t_out - t_in > _EPS):
                cells.append((a, b))
    fp = set(footprint(shape, heading)) | set(footprint(shape, (heading + turn) % 4))
    swept = set(cells)
    missing = fp - swept
    if missing:  # cannot happen for a correct sweep; guard against sampling bugs
        raise AssertionError(f"sweep of {shape} misses its own footprint cells {missing}")
    return tuple(sorted(swept))


def cells_at(shape: BodyShape, x: int, y: int, heading: int) -> FrozenSet[Tuple[int, int]]:
    """World cells covered by a body at a pose."""
    return frozenset((x + a, y + b) for a, b in footprint(shape, heading))


def sweep_cells_at(shape: BodyShape, x: int, y: int, heading: int, turn: int) -> FrozenSet[Tuple[int, int]]:
    """World cells occupied while turning from a pose."""
    return frozenset((x + a, y + b) for a, b in rotation_sweep(shape, heading, turn))


def describe(shape: BodyShape) -> Dict[str, object]:
    """Human-readable summary, used in docs and prompts."""
    return {
        "shape": shape.name,
        "pivot": shape.pivot_point,
        "pivot_type": shape.pivot_type,
        "footprint_h0": footprint(shape, 0),
        "sweep_cells_h0_ccw": len(rotation_sweep(shape, 0, 1)),
    }
