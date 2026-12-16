"""A fixed bank of certified-hard task sets as the source of hard sets.

Same interface as the task adversaries, so the scheduled pool (coevo/loop.py, schedule "bank") draws its hard sets
from the bank instead of a live search: each call to `run` releases the next `per_round` unused sets (the first call
releases `first`), in a fixed shuffled order. The bank is built offline (scripts/hard_bank.py): task sets the start
program fails that some other planner solves within a long limit.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

from ..core.instance import Instance
from ..eval.evaluator import Evaluator


@dataclass
class BankTask:
    iid: str
    objective: float = 1.0
    detail: Dict = field(default_factory=dict)


class HardBankAdversary:
    def __init__(self, evaluator: Evaluator, bank_path, per_round: int = 6, first: int = 30, seed: int = 0):
        insts = json.loads(Path(bank_path).read_text())
        insts = insts["instances"] if isinstance(insts, dict) else insts
        self.iids = [evaluator.add_instance(Instance.from_dict(d)) for d in insts]
        random.Random(seed).shuffle(self.iids)
        self.per_round, self.first, self.next, self.round = per_round, first, 0, 0
        self.released: List[str] = []

    def rescore(self, champions: Sequence) -> None:
        pass

    def run(self, champions: Sequence, iterations: int = 1) -> Dict[str, float]:
        k = self.first if self.round == 0 else self.per_round
        self.released = self.iids[self.next: self.next + k]
        self.next += len(self.released)
        self.round += 1
        return self.summary()

    def elites(self, min_objective: float = 1e-9) -> List[BankTask]:
        return [BankTask(i) for i in self.released]

    def heldout(self, *a, **k) -> Dict[str, List[str]]:
        return {}

    def summary(self, inserted: int = 0) -> Dict[str, float]:
        return {"cells_filled": len(self.released), "qd_score": 0.0, "max_objective": 1.0 if self.released else 0.0,
                "evaluations": 0, "near_misses": 0, "round": self.round, "bank_left": len(self.iids) - self.next}
