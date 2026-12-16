"""No adversary: each round adds fresh random task sets to the pool (the control arm for "does the adversary help?").

Same interface as :class:`advevolve.adversary.qdmapper.QDMapperTaskAdversary` (``run``, ``rescore``, ``elites``,
``summary``, plus ``heldout`` for symmetry), so :class:`advevolve.coevo.loop.CoEvolution` runs unchanged. Each
round draws ``per_round`` task sets uniformly from the same task space the QD-MAPPER fork searches (layout, fleet,
motion and semantics from the same task config), with an RNG stream of its own, and offers them as the round's
"elites". The loop adds them to the pool exactly as it adds the adversary's elites (up to ``max_new_per_round``),
so both arms train on pools of the same size; only how the new task sets are chosen differs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np

from ..adversary.tasks import LargeAgentTaskSpace
from ..eval.candidate import Candidate
from ..eval.evaluator import Evaluator


@dataclass
class RandomTask:
    iid: str
    objective: float = 1.0
    detail: Dict = field(default_factory=dict)


class RandomTaskAdversary:
    def __init__(self, evaluator: Evaluator, space: LargeAgentTaskSpace, per_round: int = 6, seed: int = 20_000):
        self.ev = evaluator
        self.space = space
        self.per_round = per_round
        self.rng = np.random.default_rng(seed)
        self.round = 0
        self.archive: List[RandomTask] = []
        self.evaluations = 0

    def _draw(self, n: int, tag: str) -> List[str]:
        out: List[str] = []
        while len(out) < n:
            inst = self.space.decode(self.rng.uniform(0, 1, self.space.genotype_size), name=f"{tag}-{len(out)}")
            if inst is not None:
                out.append(self.ev.add_instance(inst))
        return out

    def rescore(self, champions: Sequence[Candidate]) -> None:
        pass

    def run(self, champions: Sequence[Candidate], iterations: int = 1) -> Dict[str, float]:
        self.round += 1
        t0 = time.time()
        self.archive = [RandomTask(i) for i in self._draw(self.per_round, f"random-r{self.round:02d}")]
        s = self.summary()
        s["seconds"] = round(time.time() - t0, 1)
        return s

    def heldout(self, target: Candidate, n: int, evals: int, seed: int = 10_000) -> Dict[str, List[str]]:
        return {}

    def elites(self, min_objective: float = 1e-9) -> List[RandomTask]:
        return list(self.archive)

    def summary(self, inserted: int = 0) -> Dict[str, float]:
        return {"cells_filled": len(self.archive), "qd_score": 0.0, "max_objective": 1.0 if self.archive else 0.0,
                "evaluations": self.evaluations, "near_misses": 0, "round": self.round}
