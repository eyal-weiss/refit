import math

import numpy as np
import pytest

from advevolve.core.geometry import BodyShape, footprint, rotation_sweep

SHAPES = [(1, 1), (2, 2), (1, 2), (2, 1), (3, 2), (3, 3), (2, 4), (4, 1), (5, 3)]


def brute_sweep(shape: BodyShape, heading: int, turn: int, n_pts: int = 24, n_ang: int = 361):
    """Cells hit by the rotating body, by sampling interior points and angles."""
    x0, x1, y0, y1 = shape.bounds(heading)
    c = 0.5 if shape.pivot_type == "cell" else 0.0
    rmax = max(math.hypot(x, y) for x in (x0, x1) for y in (y0, y1))
    lo, hi = int(math.floor(-rmax + c)) - 1, int(math.ceil(rmax + c)) + 1
    u = (np.arange(n_pts) + 0.5) / n_pts
    phis = np.linspace(0, math.pi / 2, n_ang) * turn
    cos, sin = np.cos(-phis)[:, None], np.sin(-phis)[:, None]
    hit = set()
    for a in range(lo, hi + 1):
        for b in range(lo, hi + 1):
            px, py = np.meshgrid(a - c + u, b - c + u)
            px, py = px.ravel()[None, :], py.ravel()[None, :]
            rx, ry = px * cos - py * sin, px * sin + py * cos
            inside = (rx > x0 + 1e-9) & (rx < x1 - 1e-9) & (ry > y0 + 1e-9) & (ry < y1 - 1e-9)
            if inside.any():
                hit.add((a, b))
    return hit


@pytest.mark.parametrize("lw", SHAPES)
def test_footprint_area_and_alignment(lw):
    s = BodyShape(*lw)
    for h in range(4):
        fp = footprint(s, h)
        assert len(fp) == s.area
        assert len(set(fp)) == s.area


@pytest.mark.parametrize("lw", SHAPES)
@pytest.mark.parametrize("turn", [1, -1])
def test_sweep_matches_brute_force(lw, turn):
    s = BodyShape(*lw)
    for h in range(4):
        exact = set(rotation_sweep(s, h, turn))
        brute = brute_sweep(s, h, turn)
        assert brute <= exact, f"sweep misses cells {brute - exact}"
        assert exact <= brute, f"sweep has extra cells {exact - brute}"


def test_unit_square_sweeps_edge_neighbours_only():
    s = BodyShape(1, 1)
    assert set(rotation_sweep(s, 0, 1)) == {(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)}


def test_sweep_is_symmetric_between_directions():
    # Turning +1 from h and -1 from h+1 sweep the same region.
    for lw in SHAPES:
        s = BodyShape(*lw)
        for h in range(4):
            assert set(rotation_sweep(s, h, 1)) == set(rotation_sweep(s, (h + 1) % 4, -1))


def test_pivot_validation():
    with pytest.raises(ValueError):
        BodyShape(2, 2, pivot=(0.5, 1.0))   # edge midpoint: rotation would misalign
    assert BodyShape(2, 1).pivot_type == "cell"
    assert BodyShape(2, 2).pivot_type == "corner"
