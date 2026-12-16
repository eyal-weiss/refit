"""Plans, the independent validator, and solution metrics.

The validator is the single source of truth for whether a plan is a solution.
It recomputes everything from the instance geometry and never trusts planner
or slot code. Every evaluation in the framework runs it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .collision import make_transition, static_ok, step_conflicts
from .geometry import cells_at, sweep_cells_at
from .instance import Instance
from .motion import Pose, action_between


@dataclass
class Plan:
    paths: List[List[Pose]]   # paths[i][t] = pose of agent i at time t; agents stay put after their path ends

    @property
    def makespan(self) -> int:
        return max((len(p) - 1 for p in self.paths), default=0)

    def pose(self, i: int, t: int) -> Pose:
        p = self.paths[i]
        return p[min(t, len(p) - 1)]

    def to_dict(self) -> dict:
        return {"paths": [[list(q) for q in p] for p in self.paths]}

    @staticmethod
    def from_dict(d: dict) -> "Plan":
        return Plan([[tuple(int(v) for v in q) for q in p] for p in d["paths"]])

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()))

    @staticmethod
    def from_configs(configs: List[List[Pose]]) -> "Plan":
        """Build from a sequence of joint configurations (LaCAM-style output)."""
        n = len(configs[0])
        return Plan([[tuple(c[i]) for c in configs] for i in range(n)]).trimmed()

    def trimmed(self) -> "Plan":
        """Drop trailing repeated poses (agents waiting at their final pose)."""
        out = []
        for p in self.paths:
            k = len(p)
            while k > 1 and p[k - 1] == p[k - 2]:
                k -= 1
            out.append(list(p[:k]))
        return Plan(out)


@dataclass
class Report:
    valid: bool
    errors: List[str] = field(default_factory=list)
    soc: Optional[int] = None          # sum over agents of the time each agent stops moving for good
    makespan: Optional[int] = None
    n_turns: int = 0
    n_moves: int = 0
    sum_of_distances: Optional[int] = None  # filled by callers that know lower bounds

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def agent_costs(plan: Plan) -> List[int]:
    """Time at which each agent last changes pose."""
    costs = []
    for p in plan.paths:
        k = len(p) - 1
        while k > 0 and p[k - 1] == p[-1]:
            k -= 1
        costs.append(k)
    return costs


def validate(inst: Instance, plan: Plan, max_errors: int = 10) -> Report:
    errs: List[str] = []

    def err(msg: str) -> bool:
        errs.append(msg)
        return len(errs) >= max_errors

    if len(plan.paths) != inst.n_agents:
        return Report(False, [f"plan has {len(plan.paths)} paths for {inst.n_agents} agents"])
    sem = inst.semantics
    n_turns = n_moves = 0
    for i, (agent, path) in enumerate(zip(inst.agents, plan.paths)):
        if not path:
            return Report(False, [f"agent {i}: empty path"])
        if tuple(path[0]) != tuple(agent.start):
            if err(f"agent {i}: path starts at {path[0]}, start is {agent.start}"):
                return Report(False, errs)
        if not agent.goal_matches(path[-1]):
            if err(f"agent {i}: path ends at {path[-1]}, goal is {agent.goal}"):
                return Report(False, errs)
        for t, q in enumerate(path):
            if not static_ok(inst.grid, cells_at(agent.kind.shape, *q)):
                if err(f"agent {i}: pose {q} at t={t} hits an obstacle or the border"):
                    return Report(False, errs)
        for t in range(len(path) - 1):
            act = action_between(agent.kind.motion, path[t], path[t + 1])
            if act is None:
                if err(f"agent {i}: illegal step {path[t]} -> {path[t + 1]} at t={t}"):
                    return Report(False, errs)
                continue
            if act.turn:
                n_turns += 1
                if sem.rotation_sweep and not static_ok(
                        inst.grid, sweep_cells_at(agent.kind.shape, *path[t], act.turn)):
                    if err(f"agent {i}: turn at t={t} from {path[t]} sweeps an obstacle"):
                        return Report(False, errs)
            elif not act.is_wait:
                n_moves += 1
    if errs:
        return Report(False, errs)

    T = plan.makespan
    # t = 0: starts must not overlap.
    first = [make_transition(a.kind, plan.pose(i, 0), plan.pose(i, 0), sem)
             for i, a in enumerate(inst.agents)]
    for i, j, _ in step_conflicts(first, sem):
        if first[i].start & first[j].start:
            if err(f"agents {i},{j}: overlapping starts"):
                return Report(False, errs)
    for t in range(T):
        trs = [make_transition(a.kind, plan.pose(i, t), plan.pose(i, t + 1), sem)
               for i, a in enumerate(inst.agents)]
        for i, j, kind in step_conflicts(trs, sem):
            if err(f"{kind} conflict between agents {i} and {j} in step {t}->{t + 1}"):
                return Report(False, errs)
    if errs:
        return Report(False, errs)
    costs = agent_costs(plan)
    return Report(True, [], soc=sum(costs), makespan=max(costs, default=0),
                  n_turns=n_turns, n_moves=n_moves)
