"""The QD adversary: an archive of diverse instances that defeat the current champions.

Genotype -> map (generator) -> instance (fleet placed with a seed derived from
the map) -> measures (archive cell) and objective (evaluator).

Objectives
----------
``regret`` (default): best quality of a *reference* portfolio minus the mean
quality of the champions. High only on instances that are solvable (by the
reference) yet hard for the champions, so the adversary cannot win by making
maps unsolvable. ``failure``: 1 - mean champion quality (QD-MAPPER style).
Quality here uses ``objective_metric`` (default ``success``) for champions and
references alike: references are other planners with other budgets, so effort-
or time-based scores would compare incommensurable scales.

When the champions change, :meth:`Adversary.rescore` re-evaluates the elites
(reference results come from the cache) and rebuilds the archive, since the
old objective values are stale.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.instance import Semantics
from ..eval.candidate import Candidate
from ..eval.evaluator import Evaluator
from .generators import DirectGenerator, NCAGenerator
from .measures import compute
from .placement import Fleet, random_instance


@dataclass
class AdversaryConfig:
    height: int = 24
    width: int = 24
    fleet: Fleet = field(default_factory=lambda: Fleet.parse("4x2x2,2x3x2,8x1x1"))
    semantics: Semantics = field(default_factory=Semantics)
    measures: Tuple[str, str] = ("unreachable_free", "density")
    ranges: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 0.6), (0.0, 0.45))
    resolution: Tuple[int, int] = (6, 6)
    generator: str = "direct"          # "direct" (MAP-Elites) or "nca" (CMA-ME/MAE via pyribs)
    objective: str = "regret"
    objective_metric: str = "success"   # one scale for champions and references (see module doc)
    batch: int = 12
    time_limit: float = 5.0
    seed: int = 0


@dataclass
class Elite:
    iid: str
    objective: float
    measures: np.ndarray
    genotype: np.ndarray
    detail: Dict = field(default_factory=dict)


class Adversary:
    def __init__(self, cfg: AdversaryConfig, evaluator: Evaluator, reference: Sequence[Candidate]):
        self.cfg = cfg
        self.ev = evaluator
        self.reference = list(reference)
        self.rng = random.Random(cfg.seed)
        self.np_rng = np.random.default_rng(cfg.seed)
        self.kinds = [e.kind for e in cfg.fleet.entries]
        if cfg.generator == "direct":
            self.gen = DirectGenerator(cfg.height, cfg.width)
        elif cfg.generator == "nca":
            self.gen = NCAGenerator(cfg.height, cfg.width)
        else:
            raise ValueError(cfg.generator)
        self.archive: Dict[Tuple[int, int], Elite] = {}
        self.evaluations = 0
        self._ribs = None

    # ---- genotype -> instance ---------------------------------------------
    def _grid(self, geno: np.ndarray) -> np.ndarray:
        if self.cfg.generator == "direct":
            return geno.reshape(self.cfg.height, self.cfg.width).astype(bool)
        return self.gen.generate(geno)

    def _instance(self, grid: np.ndarray):
        seed = int(hashlib.sha1(grid.tobytes()).hexdigest()[:8], 16) ^ self.cfg.seed
        return random_instance(grid, self.cfg.fleet, seed=seed, sem=self.cfg.semantics, attempts=5,
                               name=f"adv-{seed:08x}")

    def _cell(self, m: np.ndarray) -> Tuple[int, int]:
        idx = []
        for v, (lo, hi), r in zip(m, self.cfg.ranges, self.cfg.resolution):
            idx.append(int(np.clip((v - lo) / (hi - lo) * r, 0, r - 1)))
        return tuple(idx)  # type: ignore[return-value]

    # ---- evaluation -----------------------------------------------------------
    def evaluate(self, genos: Sequence[np.ndarray], champions: Sequence[Candidate]) -> List[Optional[Elite]]:
        out: List[Optional[Elite]] = []
        iids, idx = [], []
        for k, g in enumerate(genos):
            grid = self._grid(g)
            inst = self._instance(grid)
            if inst is None:
                out.append(None)
                continue
            iid = self.ev.add_instance(inst)
            m = compute(grid, self.kinds, self.cfg.measures, self.cfg.semantics)
            out.append(Elite(iid, 0.0, m, np.asarray(g)))
            iids.append(iid)
            idx.append(k)
        if iids:
            self._score(out, idx, iids, champions)
        self.evaluations += len(genos)
        return out

    def _score(self, elites, idx, iids, champions) -> None:
        scores = self.ev.scores(list(champions) + self.reference, iids, metric=self.cfg.objective_metric,
                                time_limit=self.cfg.time_limit)
        for k, iid in zip(idx, iids):
            champ = [scores[c.key][iid] for c in champions]
            ref = [scores[c.key][iid] for c in self.reference] or [1.0]
            mean_c = float(np.mean(champ)) if champ else 0.0
            if self.cfg.objective == "regret":
                obj = max(ref) - mean_c
            else:
                obj = 1.0 - mean_c
            elites[k].objective = obj
            elites[k].detail = {"champions": champ, "reference": ref}

    def _insert(self, e: Optional[Elite]) -> bool:
        if e is None:
            return False
        cell = self._cell(e.measures)
        cur = self.archive.get(cell)
        if cur is None or e.objective > cur.objective:
            self.archive[cell] = e
            return True
        return False

    # ---- search -------------------------------------------------------------
    def run(self, champions: Sequence[Candidate], iterations: int) -> Dict[str, float]:
        if self.cfg.generator == "nca":
            return self._run_ribs(champions, iterations)
        inserted = 0
        for it in range(iterations):
            if not self.archive or it == 0 and len(self.archive) < self.cfg.batch // 2:
                genos = [self.gen.random(self.rng).ravel() for _ in range(self.cfg.batch)]
            else:
                parents = self.rng.choices(list(self.archive.values()), k=self.cfg.batch)
                genos = [self.gen.mutate(self._grid(p.genotype), self.rng).ravel() for p in parents]
            for e in self.evaluate(genos, champions):
                inserted += self._insert(e)
        return self.summary(inserted)

    def _run_ribs(self, champions, iterations) -> Dict[str, float]:
        from ribs.archives import GridArchive
        from ribs.emitters import EvolutionStrategyEmitter
        from ribs.schedulers import Scheduler
        if self._ribs is None:
            arch = GridArchive(solution_dim=self.gen.dim, dims=self.cfg.resolution, ranges=self.cfg.ranges,
                               learning_rate=0.01, threshold_min=-1.0, seed=self.cfg.seed)
            ems = [EvolutionStrategyEmitter(arch, x0=self.gen.random_theta(self.np_rng), sigma0=0.2,
                                            ranker="imp", batch_size=max(2, self.cfg.batch // 2),
                                            seed=self.cfg.seed + k) for k in range(2)]
            self._ribs = Scheduler(arch, ems)
        inserted = 0
        for _ in range(iterations):
            sols = self._ribs.ask()
            res = self.evaluate(list(sols), champions)
            obj = np.array([e.objective if e else -1.0 for e in res])
            meas = np.array([e.measures if e else np.zeros(len(self.cfg.measures)) for e in res])
            self._ribs.tell(obj, meas)
            for e in res:
                inserted += self._insert(e)
        return self.summary(inserted)

    def rescore(self, champions: Sequence[Candidate]) -> None:
        """Re-evaluate all elites against new champions and rebuild the archive."""
        old = list(self.archive.values())
        self.archive = {}
        self._ribs = None   # pyribs thresholds/emitters were tuned to the old champions; restart them
        if not old:
            return
        self._score(old, list(range(len(old))), [e.iid for e in old], champions)
        for e in old:
            self._insert(e)

    def elites(self, min_objective: float = 1e-9) -> List[Elite]:
        return sorted((e for e in self.archive.values() if e.objective >= min_objective),
                      key=lambda e: -e.objective)

    def summary(self, inserted: int = 0) -> Dict[str, float]:
        objs = [e.objective for e in self.archive.values()]
        cells = int(np.prod(self.cfg.resolution))
        return {"cells_filled": len(objs), "coverage": len(objs) / cells,
                "qd_score": float(sum(max(0.0, o) for o in objs)),
                "max_objective": max(objs) if objs else 0.0, "inserted": inserted,
                "evaluations": self.evaluations}
