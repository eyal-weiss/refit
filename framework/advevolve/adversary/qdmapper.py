"""The QD-MAPPER fork as the co-evolution adversary (task mode, AdvEvolve backend).

Same interface as :class:`advevolve.adversary.adversary.Adversary` (``run``,
``rescore``, ``elites``, ``summary``), so :class:`advevolve.coevo.loop.CoEvolution`
can use either. Each ``run`` is one fork run that targets the current champion,
including its LLM-written slot programs (passed as a JSON file). ``heldout``
runs one independent search against a fixed program (e.g. the seed program) to
build an adversarial held-out set that never enters the pool.

Each fork run:

1. write a gin config: the base task config + the champion (family, params,
   sources file) + this round's evaluation budget and seed;
2. run ``scripts/run_local_native.sh`` in the fork (its own Python 3.12 env),
   with the log directory under this run's directory;
3. export the archive's elites as JSON with ``scripts/analyze_task_archive.py
   --export`` (no pyribs-0.4 pickles cross into this process), and add their
   instances to this evaluator's store.

Every fork round is a fresh search against the new champion, so ``rescore``
has nothing to do: stale objectives never carry over between rounds.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..core.instance import Instance
from ..eval.candidate import Candidate
from ..eval.evaluator import Evaluator, solved_q


@dataclass
class TaskElite:
    iid: str
    objective: float
    measures: np.ndarray
    detail: Dict = field(default_factory=dict)


class QDMapperTaskAdversary:
    def __init__(self, evaluator: Evaluator, fork_dir, base_config: str, run_dir, evals_per_round: int = 60,
                 seed: int = 0, dask_workers: int = 1, timeout: float = 3600.0, remote: str = "",
                 near_miss_factor: float = 4.0, near_miss_checks: int = 24):
        self.ev = evaluator
        self.fork = Path(fork_dir).resolve()
        self.base = (self.fork / base_config).read_text()
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.evals_per_round = evals_per_round
        self.seed = seed
        self.dask_workers = dask_workers
        self.timeout = timeout
        self.remote = remote
        self.near_miss_factor = near_miss_factor
        self.near_miss_checks = near_miss_checks
        self.round = 0
        self.archive: List[TaskElite] = []
        self.evaluations = 0
        venv = self.fork / ".venv-py312"
        self.env = {**os.environ, "QDMAPPER_VENV": str(venv),
                    "PYTHONPATH": f"{self.fork / 'py312-build/cmake'}:{self.fork / 'py312-build/lib'}",
                    "ADVEVOLVE_FRAMEWORK": str(Path(__file__).resolve().parents[2])}
        self.python = str(venv / "bin" / "python")

    def rescore(self, champions: Sequence[Candidate]) -> None:
        """Nothing to do: each round is a fresh search against the given champion."""

    def _config(self, champ: Candidate, rnd_dir: Path, evals: int) -> Path:
        sources = rnd_dir / "champion_sources.json"
        sources.write_text(json.dumps(champ.sources_dict(), indent=1))
        params = champ.params_dict()
        overrides = [
            f"Manager.max_evals = {evals}",
            f"WarehouseManager.task_planner = '{champ.family}'",
            f"WarehouseManager.task_planner_params = {params!r}",
            f"WarehouseManager.task_planner_sources_file = '{sources}'",
            # Score tasks exactly as the co-evolution evaluator does, so both sides agree on "hard".
            f"WarehouseManager.task_metric = '{self.ev.metric}'",
            f"WarehouseManager.task_time_limit = {float(self.ev.time_limit)}",
        ]
        if self.remote:
            overrides.append(f"WarehouseManager.task_remote = '{self.remote}'")
        lines = [ln for ln in self.base.splitlines()
                 if not any(ln.startswith(o.split(" = ")[0] + " ") or ln.startswith(o.split(" = ")[0] + "=")
                            for o in overrides)]
        cfg = rnd_dir / "round.gin"
        cfg.write_text("\n".join(lines + ["", "# AdvEvolve co-evolution round overrides"] + overrides) + "\n")
        return cfg

    def _search(self, champ: Candidate, rnd_dir: Path, seed: int, evals: int) -> List[TaskElite]:
        """One fork run against ``champ``; returns its archive's elites (instances added to the store)."""
        rnd_dir.mkdir(parents=True, exist_ok=True)
        cfg = self._config(champ, rnd_dir, evals)
        logs = rnd_dir / "qdmapper_logs"
        with open(rnd_dir / "qdmapper.log", "w") as log:
            r = subprocess.run(["bash", "scripts/run_local_native.sh", str(cfg), str(seed), str(self.dask_workers)],
                               cwd=self.fork, env={**self.env, "QDMAPPER_LOGDIR_ROOT": str(logs)},
                               stdout=log, stderr=subprocess.STDOUT, timeout=self.timeout)
        runs = sorted(logs.glob("*"), key=lambda p: p.stat().st_mtime) if logs.exists() else []
        if r.returncode != 0 or not runs:
            raise RuntimeError(f"QD-MAPPER run failed (exit {r.returncode}); see {rnd_dir / 'qdmapper.log'}")
        export = rnd_dir / "elites.json"
        e = subprocess.run([self.python, "scripts/analyze_task_archive.py", str(runs[-1]), "--export", str(export)],
                           cwd=self.fork, env={**self.env, "PYTHONPATH": str(self.fork)}, capture_output=True, text=True)
        if e.returncode != 0:
            raise RuntimeError(f"elite export failed: {e.stderr[-500:]}")
        out = []
        for el in json.loads(export.read_text())["elites"]:
            iid = self.ev.add_instance(Instance.load(el["instance_path"]))
            out.append(TaskElite(iid, el["objective"], np.array(el["measures"]),
                                 {"target_quality": el["target_quality"],
                                  "reference_quality": el["reference_quality"]}))
        return out

    def _scaled(self, cand: Candidate) -> Candidate:
        params = cand.params_dict()
        for budget in ("max_generator_calls", "max_attempts"):
            if params.get(budget):
                params[budget] = int(params[budget] * self.near_miss_factor)
        return Candidate.make(cand.family, cand.sources_dict(), params, label=f"{cand.label}x{self.near_miss_factor:g}")

    def _mark_near_misses(self, cand: Candidate, elites: Sequence[TaskElite], limit: Optional[int] = None,
                          positive_only: bool = True) -> None:
        """Flag elites that ``cand`` fails within its budget but solves within ``near_miss_factor`` times
        that budget (calls and time): hard, but within reach of a better program of the same family.
        ``positive_only``: check only elites with positive objective (the ones that can enter the pool)."""
        failed = [e for e in sorted(elites, key=lambda e: -e.objective)
                  if (e.objective > 0 or not positive_only) and not solved_q(e.detail["target_quality"])]
        failed = failed[: limit or self.near_miss_checks]
        if not failed:
            return
        big = self._scaled(cand)
        sc = self.ev.scores([big], [e.iid for e in failed], time_limit=self.ev.time_limit * self.near_miss_factor)
        for e in failed:
            e.detail["near_miss"] = solved_q(sc[big.key][e.iid])

    def run(self, champions: Sequence[Candidate], iterations: int = 1) -> Dict[str, float]:
        self.round += 1
        t0 = time.time()
        self.archive = self._search(champions[0], self.run_dir / f"round_{self.round:02d}", self.seed + self.round,
                                    self.evals_per_round)
        self._mark_near_misses(champions[0], self.archive)
        self.evaluations += self.evals_per_round
        s = self.summary()
        s["seconds"] = round(time.time() - t0, 1)
        return s

    def heldout(self, target: Candidate, n: int, evals: int, seed: int = 10_000) -> Dict[str, List[str]]:
        """Hard held-out task sets from an independent search against ``target`` (e.g. the seed program),
        with a seed no co-evolution round uses. Returns two sets, best first:

        - "near_miss": ``target`` fails, but solves within ``near_miss_factor`` times its budget;
        - "hard_solved": ``target`` solves, but with more than half its effort budget (quality < 0.75).

        Regret does not matter here (in dense settings most task sets defeat the references too); elites
        that stay unsolved at the larger budget are left out: no program of the family is likely to solve
        them, so they cannot show a difference."""
        found = self._search(target, self.run_dir / "heldout_search", seed, evals)
        self._mark_near_misses(target, found, limit=3 * n, positive_only=False)
        ranked = sorted(found, key=lambda e: -e.objective)
        return {"near_miss": [e.iid for e in ranked if e.detail.get("near_miss")][:n],
                "hard_solved": [e.iid for e in ranked if solved_q(e.detail["target_quality"]) and e.detail["target_quality"] < 0.75][:n]}

    def elites(self, min_objective: float = 1e-9) -> List[TaskElite]:
        """Elites at or above ``min_objective``; near misses first (see ``_mark_near_misses``), then by objective."""
        return sorted((e for e in self.archive if e.objective >= min_objective),
                      key=lambda e: (not e.detail.get("near_miss", False), -e.objective))

    def summary(self, inserted: int = 0) -> Dict[str, float]:
        objs = [e.objective for e in self.archive]
        return {"cells_filled": len(objs), "qd_score": float(sum(max(0.0, o) for o in objs)),
                "max_objective": max(objs) if objs else 0.0, "evaluations": self.evaluations,
                "near_misses": sum(bool(e.detail.get("near_miss")) for e in self.archive), "round": self.round}
