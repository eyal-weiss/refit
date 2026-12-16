"""Hand-written map families (obstacle grids, True = obstacle).

These are the non-adversarial baselines and seeds for the adversary: random
obstacles, warehouse layouts with configurable aisle widths, rooms with doors
of configurable width, and corridor mazes. Aisle, door and corridor widths
matter far more for large agents than for 1x1 agents, so every family exposes
them as parameters.
"""
from __future__ import annotations

import random
from typing import Optional

import numpy as np


def empty(h: int, w: int) -> np.ndarray:
    return np.zeros((h, w), dtype=bool)


def random_obstacles(h: int, w: int, density: float, rng: random.Random) -> np.ndarray:
    g = np.zeros((h, w), dtype=bool)
    k = int(round(density * h * w))
    cells = rng.sample(range(h * w), k)
    for c in cells:
        g[c // w, c % w] = True
    return g


def random_blocks(h: int, w: int, n_blocks: int, max_side: int, rng: random.Random) -> np.ndarray:
    """Rectangular obstacles of random size, which leave corridors of varied width."""
    g = np.zeros((h, w), dtype=bool)
    for _ in range(n_blocks):
        bh, bw = rng.randint(1, max_side), rng.randint(1, max_side)
        y, x = rng.randrange(0, h - bh + 1), rng.randrange(0, w - bw + 1)
        g[y:y + bh, x:x + bw] = True
    return g


def warehouse(h: int, w: int, shelf_len: int = 6, shelf_depth: int = 2, aisle: int = 3,
              cross_aisle: int = 3, margin: int = 3) -> np.ndarray:
    """Rows of shelf blocks separated by aisles, with a free margin around them."""
    g = np.zeros((h, w), dtype=bool)
    y = margin
    while y + shelf_depth <= h - margin:
        x = margin
        while x + shelf_len <= w - margin:
            g[y:y + shelf_depth, x:x + shelf_len] = True
            x += shelf_len + cross_aisle
        y += shelf_depth + aisle
    return g


def rooms(h: int, w: int, room: int = 8, wall: int = 1, door: int = 2,
          rng: Optional[random.Random] = None) -> np.ndarray:
    """A grid of rooms; every wall between neighbouring rooms has one door."""
    rng = rng or random.Random(0)
    g = np.zeros((h, w), dtype=bool)
    step = room + wall
    for y in range(room, h, step):
        g[y:y + wall, :] = True
    for x in range(room, w, step):
        g[:, x:x + wall] = True
    for y in range(room, h, step):              # doors in horizontal walls
        for x0 in range(0, w, step):
            span = min(room, w - x0)
            if span > door:
                d = x0 + rng.randrange(0, span - door + 1)
                g[y:y + wall, d:d + door] = False
    for x in range(room, w, step):              # doors in vertical walls
        for y0 in range(0, h, step):
            span = min(room, h - y0)
            if span > door:
                d = y0 + rng.randrange(0, span - door + 1)
                g[d:d + door, x:x + wall] = False
    return g


def corridor_maze(h: int, w: int, corridor: int = 2, wall: int = 1, rng: Optional[random.Random] = None) -> np.ndarray:
    """A perfect maze (spanning tree) whose corridors are ``corridor`` cells wide."""
    rng = rng or random.Random(0)
    cell = corridor + wall
    ny, nx = max(1, (h - wall) // cell), max(1, (w - wall) // cell)
    g = np.ones((h, w), dtype=bool)
    seen = np.zeros((ny, nx), dtype=bool)
    stack = [(0, 0)]
    seen[0, 0] = True

    def carve(cy, cx):
        y0, x0 = wall + cy * cell, wall + cx * cell
        g[y0:y0 + corridor, x0:x0 + corridor] = False

    carve(0, 0)
    while stack:
        cy, cx = stack[-1]
        nbrs = [(cy + dy, cx + dx) for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 0 <= cy + dy < ny and 0 <= cx + dx < nx and not seen[cy + dy, cx + dx]]
        if not nbrs:
            stack.pop()
            continue
        ny_, nx_ = rng.choice(nbrs)
        seen[ny_, nx_] = True
        carve(ny_, nx_)
        y0, x0 = wall + min(cy, ny_) * cell, wall + min(cx, nx_) * cell
        if ny_ != cy:
            g[y0 + corridor:y0 + corridor + wall, x0:x0 + corridor] = False
        else:
            g[y0:y0 + corridor, x0 + corridor:x0 + corridor + wall] = False
        stack.append((ny_, nx_))
    return g


FAMILIES = {
    "empty": lambda h, w, rng: empty(h, w),
    "random": lambda h, w, rng: random_obstacles(h, w, 0.15, rng),
    "blocks": lambda h, w, rng: random_blocks(h, w, max(1, h * w // 40), 4, rng),
    "warehouse": lambda h, w, rng: warehouse(h, w),
    "rooms": lambda h, w, rng: rooms(h, w, rng=rng),
    "maze": lambda h, w, rng: corridor_maze(h, w, corridor=3, rng=rng),
}
