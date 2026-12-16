"""Map generators for the adversary: genotype -> obstacle grid.

* :class:`DirectGenerator` — the genotype is the bitmap itself; mutations flip
  cells or toggle rectangles. Simple, local, works with plain MAP-Elites.
* :class:`NCAGenerator` — QD-MAPPER's representation: the weights of a small
  neural cellular automaton (3x3 conv -> 1x1 -> 1x1, ``hidden`` channels)
  iterated ``steps`` times from a fixed seed map. A real vector genotype, so
  CMA-ME/CMA-MAE apply, and the same weights can generate larger maps.

Both repair the result so that the free space is one 4-connected component
(QD-MAPPER uses a MILP repair; this simple flood fill is the cheap stand-in).
"""
from __future__ import annotations

import random
from typing import Tuple

import numpy as np
from scipy.ndimage import label


def keep_largest_component(grid: np.ndarray) -> np.ndarray:
    lab, n = label(~grid)
    if n <= 1:
        return grid
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    keep = sizes.argmax()
    return grid | (lab != keep)


class DirectGenerator:
    def __init__(self, h: int, w: int, max_density: float = 0.45):
        self.h, self.w = h, w
        self.max_density = max_density

    def random(self, rng: random.Random) -> np.ndarray:
        g = np.zeros((self.h, self.w), dtype=bool)
        for _ in range(rng.randint(2, max(3, self.h * self.w // 60))):
            bh, bw = rng.randint(1, 5), rng.randint(1, 5)
            y, x = rng.randrange(self.h - bh + 1), rng.randrange(self.w - bw + 1)
            g[y:y + bh, x:x + bw] = True
        return self.repair(g)

    def mutate(self, g: np.ndarray, rng: random.Random) -> np.ndarray:
        g = g.copy()
        for _ in range(rng.randint(1, 3)):
            if rng.random() < 0.5:
                y, x = rng.randrange(self.h), rng.randrange(self.w)
                g[y, x] = not g[y, x]
            else:
                bh, bw = rng.randint(1, 4), rng.randint(1, 4)
                y, x = rng.randrange(self.h - bh + 1), rng.randrange(self.w - bw + 1)
                g[y:y + bh, x:x + bw] = rng.random() < 0.5
        return self.repair(g)

    def repair(self, g: np.ndarray) -> np.ndarray:
        while g.mean() > self.max_density:
            ys, xs = np.nonzero(g)
            k = len(ys) // 10 + 1
            idx = np.random.default_rng(int(g.sum())).choice(len(ys), k, replace=False)
            g[ys[idx], xs[idx]] = False
        return keep_largest_component(g)


class NCAGenerator:
    """Neural cellular automaton over 2 tile types (free, obstacle)."""

    def __init__(self, h: int, w: int, hidden: int = 32, steps: int = 50, seed_map: str = "centre"):
        self.h, self.w = h, w
        self.hidden = hidden
        self.steps = steps
        self.c = 2
        self.shapes = [(hidden, self.c, 3, 3), (hidden,), (hidden, hidden), (hidden,), (self.c, hidden), (self.c,)]
        self.dim = int(sum(np.prod(s) for s in self.shapes))
        self.seed_state = self._seed(seed_map)

    def _seed(self, kind: str) -> np.ndarray:
        s = np.zeros((self.c, self.h, self.w))
        s[0] = 1.0
        if kind == "centre":
            s[:, self.h // 2, self.w // 2] = (0.0, 1.0)
        return s

    def _unpack(self, theta: np.ndarray):
        out, k = [], 0
        for shp in self.shapes:
            n = int(np.prod(shp))
            out.append(np.asarray(theta[k:k + n]).reshape(shp))
            k += n
        return out

    def generate(self, theta: np.ndarray) -> np.ndarray:
        w1, b1, w2, b2, w3, b3 = self._unpack(theta)
        s = self.seed_state.copy()
        for _ in range(self.steps):
            p = np.pad(s, ((0, 0), (1, 1), (1, 1)), mode="constant")
            x = np.zeros((self.hidden, self.h, self.w))
            for dy in range(3):
                for dx in range(3):
                    x += np.einsum("oc,chw->ohw", w1[:, :, dy, dx], p[:, dy:dy + self.h, dx:dx + self.w])
            x = np.maximum(x + b1[:, None, None], 0.0)
            x = np.maximum(np.einsum("oc,chw->ohw", w2, x) + b2[:, None, None], 0.0)
            logits = np.einsum("oc,chw->ohw", w3, x) + b3[:, None, None]
            s = np.eye(self.c)[logits.argmax(0)].transpose(2, 0, 1)
        return keep_largest_component(s[1] > 0.5)

    def random_theta(self, rng: np.random.Generator, scale: float = 0.2) -> np.ndarray:
        return rng.normal(0.0, scale, self.dim)

    def bounds(self) -> Tuple[float, float]:
        return (-3.0, 3.0)
