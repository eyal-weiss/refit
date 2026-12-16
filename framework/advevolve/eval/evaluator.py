"""The evaluation service used by both loops, and the scores built on it."""
from __future__ import annotations

import statistics
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..core.instance import Instance
from .candidate import Candidate
from .pool import WorkerPool
from .runner import Job
from .store import InstanceStore, ResultStore


METRICS = ("soc", "soc3", "soc3p", "success", "success_time", "success_effort")
# soc3p's credit for an unsolved run: PARTIAL * share of agents at goal. A solved set scores at least about 1e-6 even at
# SoC/LB = 100, and a pool of 60 unsolved sets sums to at most 6e-8, so partial progress only breaks ties between
# programs that solve the same sets (decision D9, plan_table_v1.md).
PARTIAL = 1e-9


def solved_q(v: float) -> bool:
    """Is a score (one run's quality, or a mean over seeds) that of a solved run? Above the largest partial credit."""
    return v > PARTIAL
TRANSIENT = frozenset({"killed", "died", "memory", "crash"})


def quality(rec: Optional[dict], metric: str = "soc") -> float:
    """Per-run score in [0, 1]; 0 if unsolved.

    soc           lower bound / sum of costs (solution quality; for LNS-type planners)
    soc3          (lower bound / sum of costs) cubed: weighs cost more against coverage. At SoC = 1.5 x LB,
                  a 50% costlier solution loses 70% of its score instead of 33% (protocol §4)
    soc3p         soc3, plus a tie-breaking credit for partial progress on unsolved runs (PARTIAL x share of agents
                  at goal; recipe v1, D9). Planners that report no agents-at-goal count (LaCAM, PP) get none
    success       1 if solved (feasibility; for LaCAM/PIBT-type planners)
    success_time  1 - 0.5 * runtime / time limit if solved (feasibility, faster is better; noisy under load)
    success_effort 1 - 0.5 * max(effort used / effort budget, runtime / time limit) if solved
                  (mostly deterministic analogue of success_time for hosts with an effort budget:
                  LaCAM max_generator_calls, PP max_attempts; the wall-time term only bites for slow
                  slot code)
    One-shot MAPF. A lifelong setting would use throughput instead.
    """
    if not rec or rec.get("status") != "solved" or not rec.get("valid"):
        if metric == "soc3p" and rec:
            at_goal = rec.get("at_goal", (rec.get("stats") or {}).get("at_goal"))
            n = rec.get("n_agents")
            if at_goal is not None and n:
                return PARTIAL * float(at_goal) / float(n)
        return 0.0
    if metric == "success":
        return 1.0
    if metric == "success_effort":
        st = rec.get("stats") or {}
        used, limit = st.get("generator_calls", 0), st.get("call_limit")
        if st.get("effort_limit"):          # hosts with another deterministic budget (e.g. PP's max_attempts)
            used, limit = st.get("effort", 0), st["effort_limit"]
        if limit:
            # Effort = the larger of the deterministic budget fraction and the wall-time fraction,
            # so slot code cannot trade unbounded computation for less budgeted effort.
            tl = rec.get("time_limit") or 1.0
            effort = max(used / limit, (rec.get("runtime") or 0.0) / tl)
            return max(0.5, 1.0 - 0.5 * min(1.0, effort))
        metric = "success_time"
    if metric == "success_time":
        tl = rec.get("time_limit") or 1.0
        return max(0.5, 1.0 - 0.5 * (rec.get("runtime") or 0.0) / tl)
    soc, lb = rec.get("soc") or 0, rec.get("lb") or 0
    if soc <= 0:
        return 1.0
    q = max(0.0, min(1.0, lb / soc))
    return q ** 3 if metric in ("soc3", "soc3p") else q


class Evaluator:
    """Evaluates candidates on instances, computing only what is not cached."""

    def __init__(self, root, n_workers: Optional[int] = None, time_limit: float = 10.0,
                 seeds: Sequence[int] = (0,), metric: str = "soc", pool=None):
        """``pool``: anything with ``map(jobs)`` and ``close()`` — a local :class:`WorkerPool`
        (default) or a :class:`advevolve.eval.remote.RemotePool` for the lab servers."""
        self.root = Path(root)
        self.instances = InstanceStore(self.root / "instances")
        self.results = ResultStore(self.root / "results.sqlite")
        self.pool = pool if pool is not None else WorkerPool(n_workers)
        self.time_limit = time_limit
        self.seeds = tuple(seeds)
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}")
        self.metric = metric
        self.jobs_run = 0

    def add_instance(self, inst: Instance) -> str:
        return self.instances.put(inst)

    def jobs(self, cands: Iterable[Candidate], iids: Iterable[str], time_limit: Optional[float] = None,
             seeds: Optional[Sequence[int]] = None) -> List[Job]:
        tl = time_limit or self.time_limit
        out = []
        for c in cands:
            for iid in iids:
                for s in (seeds or self.seeds):
                    out.append(Job(c, iid, str(self.instances.path(iid)), s, tl))
        return out

    def evaluate(self, cands: Sequence[Candidate], iids: Sequence[str], time_limit: Optional[float] = None,
                 seeds: Optional[Sequence[int]] = None) -> Dict[Tuple[str, str], List[dict]]:
        """Records per (candidate key, instance id), one per seed."""
        for c in cands:
            self.results.put_program(c.key, c.family, c.to_dict())
        jobs = self.jobs(cands, iids, time_limit, seeds)
        cached = self.results.get_many(j.key for j in jobs)
        todo = [j for j in jobs if j.key not in cached]
        if todo:
            new = self.pool.map(todo)
            # Outcomes caused by the machine (load, memory), not the program, are not cached.
            self.results.put_many([r for r in new if r.get("status") not in TRANSIENT])
            self.jobs_run += len(new)
            for r in new:
                cached[r["key"]] = r
        out: Dict[Tuple[str, str], List[dict]] = {}
        for j in jobs:
            out.setdefault((j.candidate.key, j.instance_id), []).append(cached[j.key])
        return out

    def scores(self, cands: Sequence[Candidate], iids: Sequence[str], metric: Optional[str] = None,
               **kw) -> Dict[str, Dict[str, float]]:
        """Mean quality per (candidate key -> instance id), under ``metric`` (default: the evaluator's)."""
        m = metric or self.metric
        recs = self.evaluate(cands, iids, **kw)
        out: Dict[str, Dict[str, float]] = {c.key: {} for c in cands}
        for (ck, iid), rs in recs.items():
            out[ck][iid] = statistics.fmean(quality(r, m) for r in rs)
        return out

    def close(self) -> None:
        self.pool.close()


def fitness(per_instance: Dict[str, float], weights: Optional[Dict[str, float]] = None) -> float:
    """Designer fitness: (weighted) mean quality over the current pool."""
    if not per_instance:
        return 0.0
    if weights is None:
        return statistics.fmean(per_instance.values())
    tot = sum(weights.get(k, 0.0) for k in per_instance)
    return sum(v * weights.get(k, 0.0) for k, v in per_instance.items()) / tot if tot else 0.0
