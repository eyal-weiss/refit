"""Task sets for large agents on a FIXED layout (decision D10): the adversary searches over tasks.

Used by the QD-MAPPER fork's task mode (bridge: ``qdmapper_ext/advevolve_bridge.py``)
and usable on its own.

Genotype: 4 reals per agent (start x, start y, goal x, goal y), reflected into
[0, 1] and scaled to the map. Each agent, largest bodies first, gets the valid
pose of its own body nearest to the encoded point that does not overlap
starts (resp. goals) already placed. Its goal must be reachable from its start
in its own configuration space. Decoding is deterministic; it returns None only
if the fleet cannot be placed at all.

Measures (footprint-aware):
  task_dist_mean   mean over agents of the configuration-space distance start -> goal, / (rows + cols)
  task_dist_std    standard deviation of the same, / (rows + cols)
  task_congestion  for each agent, one shortest path (greedy descent on its distance table) and the
                   cells its body covers along it; mean over agents of the average number of OTHER
                   agents covering those cells, / (n_agents - 1)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from ..core.cspace import UNREACHABLE, Context, CSpace
from ..core.instance import Agent, Instance, Semantics
from ..core.motion import rotates
from .feasibility import proven_stuck_pair, reach, turnable_mask
from .placement import Fleet

MEASURES = ("task_dist_mean", "task_dist_std", "task_congestion")


def reflect01(x: np.ndarray) -> np.ndarray:
    y = np.mod(x, 2.0)
    return np.where(y > 1.0, 2.0 - y, y)


class LargeAgentTaskSpace:
    """With ``well_formed=True``: for turning bodies, starts and goals
    only on poses from which the agent can turn somewhere reachable (adversary/feasibility.py), and task sets that
    ``proven_stuck_pair`` proves unsolvable are rejected (a safety net that by construction should not fire). The
    default stays False so earlier results reproduce."""
    max_start_tries = 50

    def __init__(self, grid: np.ndarray, fleet: Fleet, sem: Semantics = Semantics(), well_formed: bool = False):
        self.grid = np.asarray(grid, dtype=bool)
        self.H, self.W = self.grid.shape
        self.fleet = fleet
        self.sem = sem
        self.kinds = []
        for e in fleet.entries:
            self.kinds += [e.kind] * e.count
        self.order = sorted(range(len(self.kinds)), key=lambda i: -self.kinds[i].shape.area)
        self.spaces: Dict = {}
        self.pose_table: Dict = {}
        for k in set(self.kinds):
            sp = CSpace(self.grid, k, sem)
            hs = range(4) if rotates(k.motion) else (0,)
            pids = [sp.pid(int(x), int(y), h) for h in hs for y, x in zip(*np.nonzero(sp.valid[h]))]
            if not pids:
                raise ValueError(f"agent kind {k.name} fits nowhere on this layout")
            xy = np.array([sp.pose(p)[:2] for p in pids], dtype=float) + 0.5
            self.spaces[k] = sp
            self.pose_table[k] = (np.array(pids), xy)
        self.well_formed = bool(well_formed)
        self.allowed: Dict = {}
        if self.well_formed:
            for k in set(self.kinds):
                if rotates(k.motion):
                    self.allowed[k] = turnable_mask(self.spaces[k])
        self.rejected = 0          # task sets dropped by the safety net (expected to stay 0)

    @property
    def n_agents(self) -> int:
        return len(self.kinds)

    @property
    def genotype_size(self) -> int:
        return 4 * self.n_agents

    def _candidates(self, kind, target, taken: set, allowed: Optional[np.ndarray] = None):
        """Valid poses of this kind, nearest to target first, not overlapping `taken`."""
        pids, xy = self.pose_table[kind]
        order = np.argsort(((xy - target) ** 2).sum(axis=1), kind="stable")
        sp = self.spaces[kind]
        for j in order:
            p = int(pids[j])
            if allowed is not None and not allowed[p]:
                continue
            if not (sp.cells(p) & taken):
                yield p

    def decode(self, genotype: Sequence[float], name: str = "task-set") -> Optional[Instance]:
        g = reflect01(np.asarray(genotype, dtype=float)[: self.genotype_size]).reshape(self.n_agents, 4)
        scale = np.array([self.W, self.H, self.W, self.H], dtype=float)
        pts = g * scale
        taken_s, taken_g = set(), set()
        agents: List[Optional[Agent]] = [None] * self.n_agents
        for i in self.order:
            kind = self.kinds[i]
            sp = self.spaces[kind]
            s = t = None
            # Nearest free start first; if no free goal is reachable from it (e.g. a body that
            # cannot turn there), fall back to the next start candidate.
            ok = self.allowed.get(kind)
            for tries, cand in enumerate(self._candidates(kind, pts[i, :2], taken_s, allowed=ok)):
                if tries >= self.max_start_tries:
                    break
                reach = sp.component(cand)
                if ok is not None:
                    reach = reach & ok
                goal = next(self._candidates(kind, pts[i, 2:], taken_g | sp.cells(cand), allowed=reach), None)
                if goal is not None:
                    s, t = cand, goal
                    break
            if s is None:
                return None
            taken_s |= sp.cells(s)
            taken_g |= sp.cells(t)
            sx, sy, sh = sp.pose(s)
            tx, ty, th = sp.pose(t)
            goal_h = None if rotates(kind.motion) else sh
            agents[i] = Agent(kind, (sx, sy, sh), (tx, ty, goal_h))
        inst = Instance(self.grid.copy(), list(agents), self.sem, name,
                        {"fleet": self.fleet.describe(), "task_genotype_size": self.genotype_size})
        if self.well_formed and self.allowed:
            # Safety net: agents that cannot turn anywhere reachable are exactly those not on a turnable start; with
            # turnable starts there are none, so this costs nothing and never fires unless the masks are wrong.
            stuck = [i for i, a in enumerate(agents)
                     if a.kind in self.allowed and not self.allowed[a.kind][self.spaces[a.kind].pid(*a.start)]]
            if stuck:
                ctx = Context(inst)
                R1 = {i: R for i in stuck for R in [reach(ctx.space[i], ctx.start[i])]
                      if len({ctx.space[i].pose(p)[2] for p in R}) == 1}
                if R1 and proven_stuck_pair(ctx, R1) is not None:
                    self.rejected += 1
                    return None
        return inst

    def measures(self, inst: Instance, ctx: Optional[Context] = None) -> Dict[str, float]:
        ctx = ctx or Context(inst)
        n = ctx.n
        d = np.array([ctx.dist[i][ctx.start[i]] for i in range(n)], dtype=float)
        if np.any(d >= UNREACHABLE):
            raise ValueError("some agent cannot reach its goal")
        norm = float(self.H + self.W)
        load: Dict[int, int] = {}
        touched = []
        for i in range(n):
            sp, dist = ctx.space[i], ctx.dist[i]
            p = ctx.start[i]
            cells = set(sp.cells(p))
            while dist[p] > 0:
                p = min((q for q, _ in sp.succ(p) if q != p), key=lambda q: (dist[q], q))
                cells |= sp.cells(p)
            touched.append(cells)
            for c in cells:
                load[c] = load.get(c, 0) + 1
        share = [float(np.mean([load[c] - 1 for c in cells])) for cells in touched]
        return {"task_dist_mean": float(d.mean() / norm), "task_dist_std": float(d.std() / norm),
                "task_congestion": float(np.mean(share) / max(1, n - 1))}


class MultiMapTaskSpace:
    """Random task sets spread over several layouts, same fleet, motion and semantics: a map distribution. `decode` cycles through the layouts in call order, so a
    run's seed, held-out, probe and fresh random sets are spread evenly and deterministically over the maps."""

    def __init__(self, spaces: Sequence[LargeAgentTaskSpace]):
        self.spaces = list(spaces)
        self.genotype_size = self.spaces[0].genotype_size
        assert all(s.genotype_size == self.genotype_size for s in self.spaces), "same fleet on every map"
        self.calls = 0

    def decode(self, genotype: Sequence[float], name: str = "task-set") -> Optional[Instance]:
        sp = self.spaces[self.calls % len(self.spaces)]
        self.calls += 1
        return sp.decode(genotype, name)


# x-intervals (fractions of the map width) for starts and goals; y stays uniform. Each takes a band width b; a name
# may carry it ("stations@0.4": goals in the rightmost 40%), so the strength can be calibrated (plan, Phase 0 item 3).
STRUCTURES_B = {
    "stations": (0.2, lambda b: lambda i: ((0.0, 1.0), (1.0 - b, 1.0))),                    # every goal in a right band
    "flow": (0.33, lambda b: lambda i: ((0.0, b), (1.0 - b, 1.0))),                          # left band to right band
    "swap": (0.33, lambda b: lambda i: ((0.0, b), (1.0 - b, 1.0)) if i % 2 == 0 else ((1.0 - b, 1.0), (0.0, b))),
}
STRUCTURES = {   # the default strengths, written exactly as so earlier task sets reproduce bit for bit
    "stations": lambda i: ((0.0, 1.0), (0.8, 1.0)),
    "flow": lambda i: ((0.0, 0.33), (0.67, 1.0)),
    "swap": lambda i: ((0.0, 0.33), (0.67, 1.0)) if i % 2 == 0 else ((0.67, 1.0), (0.0, 0.33)),
}


def structure_rule(kind: str):
    """The x-interval rule of a structure name, e.g. "flow" (default strength) or "stations@0.4"."""
    base, _, band = kind.partition("@")
    return STRUCTURES_B[base][1](float(band)) if band else STRUCTURES[base]


class StructuredTaskSpace:
    """Structured task distributions on a fixed layout: the random decoder's points squeezed into regions,
    so tasks have the structure real workloads often have and uniform random tasks lack. Same decoder otherwise."""

    def __init__(self, space: LargeAgentTaskSpace, kind: str):
        self.space, self.kind = space, kind
        self.genotype_size = space.genotype_size
        self.rule = structure_rule(kind)

    def decode(self, genotype: Sequence[float], name: str = "task-set") -> Optional[Instance]:
        g = reflect01(np.asarray(genotype, dtype=float)[: self.genotype_size]).reshape(-1, 4).copy()
        for i in range(len(g)):
            (s0, s1), (t0, t1) = self.rule(i)
            g[i, 0] = s0 + (s1 - s0) * g[i, 0]
            g[i, 2] = t0 + (t1 - t0) * g[i, 2]
        return self.space.decode(g.reshape(-1), name)
