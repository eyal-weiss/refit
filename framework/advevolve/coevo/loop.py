"""The co-evolution controller: designer and adversary take turns.

Round r:
  1. designer: G generations against the current pool (fitness = mean quality on the pool)
  2. champions = top-k programs
  3. adversary: re-score its archive against the new champions, then I QD iterations
  4. pool <- seeds + adversarial elites (capped; above the cap older rounds are subsampled,
     not dropped, so the designer keeps facing past adversaries — a mixture, as in PSRO)
  5. log champion quality on the pool and on held-out instances, and the archive summary

Held-out instances never enter the pool.
"""
from __future__ import annotations

import json
import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..adversary.adversary import Adversary
from ..designer.evolve import Designer
from ..eval.evaluator import Evaluator, solved_q


@dataclass
class PoolManager:
    seeds: List[str]
    cap: int = 40
    rng_seed: int = 0
    adversarial: Dict[int, List[str]] = field(default_factory=dict)   # round -> instance ids

    def add(self, round_index: int, iids: Sequence[str]) -> None:
        known = set(self.seeds) | {i for ids in self.adversarial.values() for i in ids}
        fresh = list(dict.fromkeys(i for i in iids if i not in known))
        if fresh:
            self.adversarial[round_index] = fresh

    def current(self) -> List[str]:
        """Seeds + every adversarial instance while under the cap; above it, the newest
        round in full plus a fixed random sample of older rounds (a mixture over past
        adversaries, so the designer keeps facing them)."""
        budget = max(0, self.cap - len(self.seeds))
        rounds = sorted(self.adversarial, reverse=True)
        if not rounds:
            return list(self.seeds)
        newest = list(self.adversarial[rounds[0]])[:budget]
        older = [i for r in rounds[1:] for i in self.adversarial[r]]
        room = budget - len(newest)
        if len(older) > room:
            older = random.Random(self.rng_seed).sample(older, max(0, room))
        return list(dict.fromkeys(list(self.seeds) + newest + older))


SCHEDULES = ("random", "early", "ramp", "switch", "adaptive", "bank")


@dataclass
class Schedule:
    """Share of hard (adversarial) task sets in the training pool, per round (docs/plan_next_experiments.md, E1).

    random:   0
    early:    0.5 from round 1 on (hard sets from the start)
    ramp:     r / (rounds - 1): smoothly from 0 to 1
    switch:   0 until the champion's probe score converges (no gain of `delta` over the best of the previous
              `patience` rounds, checked from round `patience` on), then 0.5; at round `latest` at the latest
    adaptive: clip((s - 0.5) / 0.45, 0, 1), s = share of probe task sets the last champion solves
    bank:     0.5 from round 0 on, hard sets from a fixed bank of certified-hard task sets (run_coevo --hard-bank)
    Round 0 trains on random sets only in every other arm (no adversary has run yet).
    """
    name: str
    rounds: int
    switch_share: float = 0.5
    patience: int = 3
    delta: float = 0.01
    latest: int = 8
    switched_at: Optional[int] = None

    def share(self, r: int, probe: Sequence[float], solved: Sequence[float]) -> float:
        """Hard share for the pool of round r, given the probe scores and solve rates of rounds 0 .. r-1."""
        if self.name == "bank":
            return 0.5
        if r == 0 or self.name == "random":
            return 0.0
        if self.name == "early":
            return 0.5
        if self.name == "ramp":
            return min(1.0, r / max(1, self.rounds - 1))
        if self.name == "adaptive":
            return min(1.0, max(0.0, (solved[-1] - 0.5) / 0.45))
        if self.name == "switch":
            if self.switched_at is None:
                k = len(probe) - 1                      # last round with a probe score
                converged = k >= self.patience and probe[k] < max(probe[k - self.patience:k]) + self.delta
                if converged or r >= self.latest:
                    self.switched_at = r
            return self.switch_share if self.switched_at is not None else 0.0
        raise ValueError(self.name)


@dataclass
class ScheduledPool:
    """Training pool of fixed size `cap`: a share h of hard task sets, the rest random. Random sets come from the
    seeds plus fresh random sets added every round (all arms alike); hard sets from the adversary. Within each kind,
    the newest round is taken in full and the rest is a seeded sample of older rounds."""
    seeds: List[str]
    cap: int = 60
    rng_seed: int = 0
    random_rounds: Dict[int, List[str]] = field(default_factory=dict)
    hard_rounds: Dict[int, List[str]] = field(default_factory=dict)
    n_hard: int = 0

    def known(self) -> set:
        return set(self.seeds) | {i for d in (self.random_rounds, self.hard_rounds) for ids in d.values() for i in ids}

    def hard_count(self) -> int:
        return sum(len(v) for v in self.hard_rounds.values())

    def add(self, kind: str, round_index: int, iids: Sequence[str]) -> List[str]:
        known = self.known()
        fresh = list(dict.fromkeys(i for i in iids if i not in known))
        if fresh:
            (self.hard_rounds if kind == "hard" else self.random_rounds)[round_index] = fresh
        return fresh

    def _pick(self, rounds: Dict[int, List[str]], base: List[str], n: int, rng: random.Random) -> List[str]:
        order = sorted(rounds, reverse=True)
        newest = list(rounds[order[0]])[:n] if order else []
        rest = [i for r in order[1:] for i in rounds[r]] + list(base)
        room = n - len(newest)
        return newest + (rng.sample(rest, room) if len(rest) > room else rest)

    def compose(self, share: float, round_index: int) -> None:
        self.n_hard = min(round(share * self.cap), self.hard_count())
        self._round = round_index

    def current(self) -> List[str]:
        rng = random.Random(self.rng_seed * 1000 + getattr(self, "_round", 0))
        hard = self._pick(self.hard_rounds, [], self.n_hard, rng) if self.n_hard else []
        rand = self._pick(self.random_rounds, self.seeds, self.cap - len(hard), rng)
        return list(dict.fromkeys(hard + rand))


@dataclass
class CoevoConfig:
    rounds: int = 3
    generations_per_round: int = 2
    children_per_generation: int = 4
    adversary_iterations: int = 2
    max_new_per_round: int = 6
    min_objective: float = 0.05
    champions: int = 1
    # Extension rule (recipe v1, D9): with min_rounds > 0, the scheduled loop stops after min_rounds unless the
    # champion's in-run held-out score improved within the last `patience` rounds, and keeps checking each round up
    # to `rounds`. 0 = always run `rounds`.
    min_rounds: int = 0
    patience: int = 3


class CoEvolution:
    def __init__(self, cfg: CoevoConfig, evaluator: Evaluator, designer: Designer, adversary: Adversary,
                 seed_iids: Sequence[str], heldout_iids: Sequence[str], run_dir, pool_cap: int = 40,
                 extra_heldout: Optional[Dict[str, Sequence[str]]] = None, schedule: Optional[Schedule] = None,
                 random_source=None, probe_iids: Sequence[str] = ()):
        self.cfg = cfg
        self.ev = evaluator
        self.designer = designer
        self.adversary = adversary
        # With a schedule, the pool mixes random and hard task sets in a scheduled share (_run_scheduled).
        self.schedule = schedule
        self.random_source = random_source
        self.probe = list(probe_iids)
        self.pool = (ScheduledPool(list(seed_iids), cap=pool_cap) if schedule else PoolManager(list(seed_iids), cap=pool_cap))
        self.heldout = list(heldout_iids)
        # Named held-out sets logged separately (e.g. "hard": task sets an independent search found hard
        # for the seed program); like the main held-out set, they never enter the pool.
        self.extra_heldout = {k: list(v) for k, v in (extra_heldout or {}).items()}
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.history: List[dict] = []

    def _heldout_quality(self, cands, iids: Optional[Sequence[str]] = None) -> float:
        iids = self.heldout if iids is None else iids
        if not iids:
            return float("nan")
        sc = self.ev.scores(cands, iids)
        return statistics.fmean(statistics.fmean(sc[c.key].values()) for c in cands)

    def _probe(self, cand):
        sc = self.ev.scores([cand], self.probe)[cand.key]
        return statistics.fmean(sc.values()), statistics.fmean(solved_q(v) for v in sc.values())

    def _run_scheduled(self) -> List[dict]:
        sched, pool = self.schedule, self.pool
        share0 = sched.share(0, [], [])
        if share0 > 0:                           # a fixed bank has hard sets before any champion exists
            self.adversary.run([], self.cfg.adversary_iterations)
            pool.add("hard", -1, [e.iid for e in self.adversary.elites(self.cfg.min_objective)][: round(share0 * pool.cap)])
        pool.compose(share0, 0)
        self.designer.set_pool(pool.current())
        baseline = self.designer.best(1)
        base_heldout = self._heldout_quality(baseline)
        probe, solved = [], []
        for r in range(self.cfg.rounds):
            t0 = time.time()
            for _ in range(self.cfg.generations_per_round):
                self.designer.generation(self.cfg.children_per_generation)
            champs = self.designer.best(self.cfg.champions)
            p, s = self._probe(champs[0])
            probe.append(p)
            solved.append(s)
            share = sched.share(r + 1, probe, solved) if r + 1 < self.cfg.rounds else 0.0
            target = min(round(share * pool.cap), pool.cap)
            adv, new_hard = {}, []
            if share > 0:                       # the adversary runs only when the next pool needs hard sets
                self.adversary.rescore(champs)
                adv = self.adversary.run(champs, self.cfg.adversary_iterations)
                want = max(self.cfg.max_new_per_round, target - pool.hard_count())
                known = pool.known()
                new_hard = pool.add("hard", r, [e.iid for e in self.adversary.elites(self.cfg.min_objective)
                                                if e.iid not in known][:want])
            new_rand = pool.add("random", r, self.random_source._draw(self.cfg.max_new_per_round, f"pool-random-r{r:02d}"))
            pool.compose(share, r + 1)
            self.designer.set_pool(pool.current())
            best = self.designer.ranked()[0]
            entry = {
                "round": r, "seconds": round(time.time() - t0, 1),
                "champion": best.key, "champion_idea": best.idea[:300],
                "champion_pool_fitness": best.fitness,
                "seed_program_pool_fitness": self.designer.programs[next(iter(self.designer.programs))].fitness,
                "champion_heldout": self._heldout_quality(self.designer.best(1)),
                "baseline_heldout": base_heldout,
                "probe": p, "probe_solved": round(s, 4), "schedule": sched.name,
                "next_hard_share": round(share, 3), "switched_at": sched.switched_at,
                "pool_size": len(pool.current()), "pool_hard": pool.n_hard, "hard_available": pool.hard_count(),
                "new_adversarial": len(new_hard), "new_random": len(new_rand), "adversary_ran": share > 0,
                "adversary": {k: round(v, 3) for k, v in adv.items()},
                "programs": len(self.designer.programs), "llm_calls": self.designer.llm_calls,
                "evaluations_run": self.ev.jobs_run,
            }
            self.history.append(entry)
            (self.run_dir / "coevo.json").write_text(json.dumps(
                {"config": asdict(self.cfg), "schedule": asdict(sched), "history": self.history, "pool": pool.current(),
                 "heldout": self.heldout, "probe": self.probe, "heldout_sets": self.extra_heldout}, indent=1))
            print(json.dumps(entry), flush=True)
            if self._stop_early():
                print(f"extension rule: no held-out improvement in the last {self.cfg.patience} rounds; stopping after "
                      f"round {r}", flush=True)
                break
        return self.history

    def _stop_early(self) -> bool:
        """D9: after min_rounds rounds, stop unless the champion's held-out score rose within the last `patience`."""
        k, h = self.cfg.patience, [e["champion_heldout"] for e in self.history]
        if not self.cfg.min_rounds or len(h) < self.cfg.min_rounds or len(h) <= k:
            return False
        return max(h[-k:]) <= h[-k - 1]

    def run(self) -> List[dict]:
        if self.schedule is not None:
            return self._run_scheduled()
        self.designer.set_pool(self.pool.current())
        baseline = self.designer.best(1)
        base_heldout = self._heldout_quality(baseline)
        base_extra = {k: self._heldout_quality(baseline, ids) for k, ids in self.extra_heldout.items()}
        for r in range(self.cfg.rounds):
            t0 = time.time()
            for _ in range(self.cfg.generations_per_round):
                self.designer.generation(self.cfg.children_per_generation)
            champs = self.designer.best(self.cfg.champions)
            self.adversary.rescore(champs)
            adv = self.adversary.run(champs, self.cfg.adversary_iterations)
            known = set(self.pool.seeds) | {i for ids in self.pool.adversarial.values() for i in ids}
            new = [e.iid for e in self.adversary.elites(self.cfg.min_objective)
                   if e.iid not in known][: self.cfg.max_new_per_round]
            self.pool.add(r, new)
            self.designer.set_pool(self.pool.current())
            best = self.designer.ranked()[0]
            entry = {
                "round": r, "seconds": round(time.time() - t0, 1),
                "champion": best.key, "champion_idea": best.idea[:300],
                "champion_pool_fitness": best.fitness,
                "seed_program_pool_fitness": self.designer.programs[next(iter(self.designer.programs))].fitness,
                "champion_heldout": self._heldout_quality(self.designer.best(1)),
                "baseline_heldout": base_heldout,
                **{f"{who}_heldout_{k}": round(q, 4) for k in self.extra_heldout
                   for who, q in (("champion", self._heldout_quality(self.designer.best(1), self.extra_heldout[k])),
                                  ("baseline", base_extra[k]))},
                "pool_size": len(self.pool.current()), "new_adversarial": len(new),
                "adversary": {k: round(v, 3) for k, v in adv.items()},
                "programs": len(self.designer.programs), "llm_calls": self.designer.llm_calls,
                "evaluations_run": self.ev.jobs_run,
            }
            self.history.append(entry)
            (self.run_dir / "coevo.json").write_text(json.dumps(
                {"config": asdict(self.cfg), "history": self.history, "pool": self.pool.current(),
                 "heldout": self.heldout, "heldout_sets": self.extra_heldout}, indent=1))
            print(json.dumps(entry), flush=True)
        return self.history
