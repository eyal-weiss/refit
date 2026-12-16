"""The map suite for recipe v1.

Nine 32x32 map types, each generated from a seed. Training, validation and test use different seeds, so programs are
always tested on map instances they never saw. Two informative types are held out for testing only (decision D5):
the tight-aisle warehouse and scattered obstacles. Whether a type is kept at all is decided by the inclusion rule
(baselines certify 20-95% of its sets at the target density, plan §5).

Layouts are written to data/layouts/suite/<type>_<seed>.json (committed and deployed), so every machine runs the same
maps:  python -m advevolve.adversary.map_suite   (writes the files and prints free-cell counts)
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np

from . import maps

SIZE = 32
SPLITS = {"train": (1, 2, 3, 4), "val": (101, 102), "test": (201, 202, 203)}
HELD_OUT = ("warehouse-tight", "scatter")       # test only (D5); the default, model 1 and squares
FW = Path(__file__).resolve().parents[2]
DIR = FW / "data" / "layouts" / "suite"


def _warehouse(depth: int, aisle: int, lens, cross, margins) -> Callable[..., np.ndarray]:
    return lambda rng, size=SIZE: maps.warehouse(size, size, shelf_len=rng.choice(lens), shelf_depth=depth,
                                                 aisle=aisle, cross_aisle=rng.choice(cross), margin=rng.choice(margins))


# Each generator takes (rng, size); the size defaults to the suite's 32. Larger maps keep
# each type's features (shelf, room, corridor and block sizes, obstacle share) and repeat them; blocks scale in number.
TYPES: Dict[str, Callable[..., np.ndarray]] = {
    "warehouse": _warehouse(2, 3, (5, 6, 7), (3, 4), (2, 3)),
    "warehouse-deep": _warehouse(3, 3, (5, 6, 7), (3, 4), (2,)),
    "warehouse-wide": _warehouse(2, 4, (7, 8, 9), (4,), (2,)),
    "warehouse-tight": _warehouse(3, 2, (5, 6, 7), (3,), (2,)),
    "rooms": lambda rng, size=SIZE: maps.rooms(size, size, room=rng.choice((7, 8, 9)), wall=1, door=rng.choice((2, 3)),
                                               rng=rng),
    "blocks": lambda rng, size=SIZE: maps.random_blocks(size, size, round(12 * (size / SIZE) ** 2), 5, rng),
    "scatter": lambda rng, size=SIZE: maps.random_obstacles(size, size, 0.10, rng),
    "maze": lambda rng, size=SIZE: maps.corridor_maze(size, size, corridor=3, wall=1, rng=rng),
    "empty": lambda rng, size=SIZE: maps.empty(size, size),
}


def grid(map_type: str, seed: int, size: int = SIZE) -> np.ndarray:
    key = f"{map_type}/{seed}" if size == SIZE else f"{map_type}/{seed}/{size}"
    return np.asarray(TYPES[map_type](random.Random(key), size), dtype=bool)


def path(map_type: str, seed: int, size: int = SIZE) -> Path:
    return (DIR if size == SIZE else DIR.parent / f"suite{size}") / f"{map_type}_{seed}.json"


def layout(map_type: str, seed: int, size: int = SIZE) -> str:
    """Repo-relative layout path for a spec (run_spec.py reads FRAMEWORK / path); writes the file if missing."""
    p = path(map_type, seed, size)
    if not p.exists():
        write(map_type, seed, size)
    return str(p.relative_to(FW))


def write(map_type: str, seed: int, size: int = SIZE) -> Path:
    g = grid(map_type, seed, size)
    p = path(map_type, seed, size)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = ["".join("@" if c else "." for c in row) for row in g]
    name = f"{map_type}_{seed}" if size == SIZE else f"{map_type}_{seed}_{size}"
    p.write_text(json.dumps({"name": name, "n_row": size, "n_col": size, "layout": rows,
                             "source": "advevolve/adversary/map_suite.py"}))
    return p


def types_for(split: str, held_out: Sequence[str] = HELD_OUT) -> List[str]:
    """Map types used in a split: held-out types only in the test split. Held-out types are per setting
    (Setting.held_out_maps; model 2 holds out rooms instead of the tight warehouse, which cannot host its fleet)."""
    return [t for t in TYPES if split == "test" or t not in held_out]


class SuiteTaskSpace:
    """Task sets for recipe v1: a balanced mix of map types x task structures for one setting and fleet size.

    `decode` cycles through (map type, structure, map seed) combinations in call order, interleaved so that any run of
    len(types) * len(structures) consecutive draws covers every type and structure once: a pool of 60 is balanced to
    within one set per combination. Same genotype size on every map (same fleet)."""

    def __init__(self, setting, n_agents: int, split: str, types: Sequence[str] = (),
                 structures: Sequence[str] = ("random", "flow", "swap"), coverage: float = 0.0,
                 agents_by_type: dict = None):
        """coverage > 0: density as coverage; each map instance gets the fleet size whose bodies
        cover that share of its free cells. agents_by_type: a fleet size per map type (per-type target densities, the
        gate decision). Either replaces n_agents."""
        from .tasks import StructuredTaskSpace
        self.types = list(types) or types_for(split, getattr(setting, "held_out_maps", HELD_OUT))
        self.structures = list(structures)
        self.seeds = SPLITS[split]
        self._base = {}
        self._spaces = {}
        self.agents = {}
        for t in self.types:
            for s in self.seeds:
                g = grid(t, s)
                n = (agents_by_type[t] if agents_by_type else
                     setting.agents_for(coverage, int((~g).sum())) if coverage else n_agents)
                self.agents[t, s] = n
                self._base[t, s] = setting.task_space(g, n)
        for (t, s), sp in self._base.items():
            for st in self.structures:
                self._spaces[t, st, s] = sp if st == "random" else StructuredTaskSpace(sp, st)
        self.genotype_size = max(sp.genotype_size for sp in self._base.values())   # each map uses its own prefix
        self.calls = 0
        self.fails = 0                # consecutive failed placements of the current combination
        self.last = None              # (map type, structure, map seed) of the latest decode, for labels

    def combo(self, k: int):
        T, S = len(self.types), len(self.structures)
        return self.types[k % T], self.structures[(k // T) % S], self.seeds[(k // (T * S)) % len(self.seeds)]

    def decode(self, genotype, name: str = "task-set"):
        """The next combination's task set. A failed placement returns None and keeps the combination, so the caller's
        next genotype retries it (balance holds); after 20 failures in a row the combination is skipped."""
        c = self.combo(self.calls)
        self.last = c
        inst = self._spaces[c].decode(genotype, f"{name}-{c[0]}-{c[1]}")
        if inst is None:
            self.fails += 1
            if self.fails < 20:
                return None
        self.calls += 1
        self.fails = 0
        return inst


if __name__ == "__main__":
    for t in TYPES:
        free = []
        for split, seeds in SPLITS.items():
            for s in seeds:
                write(t, s)
                free.append(int((~grid(t, s)).sum()))
        print(f"{t:16s} free cells {min(free)}-{max(free)}{'  (held out: test only)' if t in HELD_OUT else ''}")
