"""PIBT for large agents, as a planner and as a configuration generator.

Large agents break PIBT's chain structure: the next footprint of one agent can
cover several agents, so priority inheritance becomes a tree. This generator
pushes every blocker recursively and undoes the whole branch if any blocker
fails (a simple form of multi-dependency inheritance; MD-PIBT, Jiang et al.
2026, searches over these dependencies more cleverly).

Slots (shared signature, separate identities per host family):
  <host>.agent_priority  — scores agents each step; higher plans earlier.
  <host>.rank_moves      — orders an agent's candidate next poses.
  <host>.generator       — the whole step (planners/generator_slot.py; for the hosts lacam and pibt).
Guarantee of the standalone PIBT host: none for large agents (the point-agent
reachability theorem does not carry over). Inside LaCAM the same slots keep
LaCAM's completeness.
"""
from __future__ import annotations

import numbers
from typing import Dict, List, Optional, Sequence, Tuple

from ..core.cspace import Context
from ..core.plan import Plan
from ..slots.api import WORLD_API_DOC, World
from ..slots.runtime import SlotRuntime
from ..slots.spec import SlotSpec, register
from .base import Planner, Result, register_family
from .common import Budget, JointStep, step_valid

PRIORITY_DEFAULT = '''\
def agent_priority(agent, state, view):
    # PIBT: the longer an agent has gone without reaching its goal, the higher its priority.
    # Ties: agents farther from their goal first.
    return state["elapsed"] + state["dist"] / (1.0 + view.width * view.height)
'''

RANK_DEFAULT = '''\
def rank_moves(agent, options, state, view):
    # Closer to the goal first; among equals, fewer agents in the way, then waiting over moving.
    return sorted(range(len(options)),
                  key=lambda k: (options[k]["dist"], options[k]["blockers"], not options[k]["wait"]))
'''

PRIORITY_CONTRACT = (
    "Called once per agent per timestep. `state` is a dict: pose (x, y, h), dist (steps to goal "
    "alone), at_goal (bool), elapsed (steps since the agent was last at its goal), time (current "
    "step). Return a finite float; agents with higher values choose their moves first and may "
    "push lower-priority agents out of the way."
)
RANK_CONTRACT = (
    "Called when an agent chooses its next pose. `options` is a list of dicts, one per legal "
    "next pose on the static map: pose (x, y, h), dist (steps to goal from there), wait (bool), "
    "turn (bool), blockers (number of other agents currently covering cells the body would enter), "
    "blocker_ids (their ids). `state` is as for agent_priority. Return a list of distinct indices "
    "into `options`, best first; options left out are never tried. The host tries them in order and "
    "takes the first one that is conflict-free after pushing blockers."
)


def make_pibt_slots(host: str) -> Tuple[SlotSpec, SlotSpec]:
    guarantee = ("LaCAM stays complete for any code in this slot." if host == "lacam"
                 else "None for large agents; plans are always valid.")
    pri = register(SlotSpec(f"{host}.agent_priority", host, "agent_priority",
                            "def agent_priority(agent, state, view) -> float",
                            PRIORITY_CONTRACT, PRIORITY_DEFAULT, guarantee, WORLD_API_DOC))
    rank = register(SlotSpec(f"{host}.rank_moves", host, "rank_moves",
                             "def rank_moves(agent, options, state, view) -> list[int]",
                             RANK_CONTRACT, RANK_DEFAULT, guarantee, WORLD_API_DOC))
    return pri, rank


def _valid_ranking(out, n_opts: int) -> bool:
    if not isinstance(out, (list, tuple)):
        return False
    seen = set()
    for k in out:
        if not isinstance(k, numbers.Integral) or isinstance(k, bool) or not 0 <= k < n_opts or k in seen:
            return False
        seen.add(k)
    return True


def _copy_options(opts: List[Dict]) -> List[Dict]:
    """Fresh copies for slot code, so in-place edits cannot change what the host tries."""
    return [dict(o, blocker_ids=list(o["blocker_ids"])) for o in opts]


def _finite(x) -> bool:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return False
    return f == f and abs(f) != float("inf")


class PIBTGenerator:
    """One joint step from Q (optionally with some agents' next poses fixed)."""

    def __init__(self, ctx: Context, world: World, priority: SlotRuntime, rank: SlotRuntime,
                 max_checks_per_agent: int = 60):
        self.ctx = ctx
        self.world = world
        self.priority = priority
        self.rank = rank
        self.max_checks = max_checks_per_agent * max(ctx.n, 1)
        self.time = 0

    def _state(self, i: int, pid: int, elapsed: int) -> Dict:
        sp = self.ctx.space[i]
        return {"pose": sp.pose(pid), "dist": self.ctx.h(i, pid), "at_goal": self.ctx.at_goal(i, pid),
                "elapsed": elapsed, "time": self.time}

    def order(self, Q: Sequence[int], elapsed: Sequence[int]) -> List[int]:
        scores = []
        for i in range(self.ctx.n):
            s = self.priority.call(i, self._state(i, Q[i], elapsed[i]), self.world, check=_finite)
            scores.append(float(s))
        return sorted(range(self.ctx.n), key=lambda i: (-scores[i], i))

    def step(self, Q: Sequence[int], order: Sequence[int], elapsed: Sequence[int],
             constraints: Sequence[Tuple[int, int]] = ()) -> Optional[List[int]]:
        js = JointStep(self.ctx, Q)
        self._elapsed = elapsed
        for i, b in constraints:
            ok, _ = js.check(i, b)
            if not ok:
                return None
            js.do_assign(i, b)
        for i, b in constraints:
            for j in self._blockers(js, i):
                if js.assign[j] is None and not self._pibt(js, j, 1):
                    return None
        for i in order:
            if js.assign[i] is not None:
                continue
            if not self._pibt(js, i, 0):
                ok, blockers = js.check(i, Q[i])
                if not ok or blockers:
                    return None
                js.do_assign(i, Q[i])
        return js.result()

    def _blockers(self, js: JointStep, i: int) -> List[int]:
        out = []
        for c in js.prof[i].end:
            j = js.cur.get(c)
            if j is not None and j != i and js.assign[j] is None and j not in out:
                out.append(j)
        return out

    def _options(self, js: JointStep, i: int) -> Tuple[List[int], List[Dict]]:
        ctx, sp = self.ctx, self.ctx.space[i]
        a = js.Q[i]
        pids, opts = [], []
        for q, turn in sp.succ(a):
            ids = sorted({js.cur[c] for c in sp.cells(q) if c in js.cur and js.cur[c] != i})
            pids.append(q)
            opts.append({"pose": sp.pose(q), "dist": ctx.h(i, q), "wait": q == a, "turn": bool(turn),
                         "blockers": len(ids), "blocker_ids": ids})
        return pids, opts

    def _pibt(self, js: JointStep, i: int, depth: int) -> bool:
        if js.checks > self.max_checks and depth > 0:
            return False
        pids, opts = self._options(js, i)
        state = self._state(i, js.Q[i], self._elapsed[i])
        ranking = self.rank.call(i, _copy_options(opts), state, self.world,
                                 check=lambda o: _valid_ranking(o, len(opts)))
        here = js.Q[i]
        wait_dist = self.ctx.h(i, here)
        for k in ranking:
            b = pids[k]
            if depth > 0 and b == here:
                continue
            sweepers: List[int] = []
            ok, blockers = js.check(i, b, sweepers if depth == 0 else None)
            if not ok:
                # A turn blocked only by agents standing in its sweep: wait this step,
                # keep the sweep area clear, and push those agents out of it.
                if sweepers and depth == 0 and self.ctx.h(i, b) < wait_dist and self._clear(js, i, b, sweepers):
                    return True
                continue
            m = js.mark()
            js.do_assign(i, b)
            if self._push_all(js, blockers, depth):
                return True
            js.undo(m)
        return False

    def _push_all(self, js: JointStep, agents: List[int], depth: int) -> bool:
        for j in agents:
            if js.assign[j] is not None:
                continue
            if not self._pibt(js, j, depth + 1):
                return False
        return True

    def _clear(self, js: JointStep, i: int, b: int, sweepers: List[int]) -> bool:
        here = js.Q[i]
        ok, blockers = js.check(i, here)
        if not ok or blockers:
            return False
        _, _, sw, _ = self.ctx.space[i].profile(here, b)
        m = js.mark()
        js.do_assign(i, here, reserve=frozenset(sw) - self.ctx.space[i].cells(here))
        if self._push_all(js, sweepers, 0):
            return True
        js.undo(m)
        return False


@register_family
class PIBT(Planner):
    family = "pibt"
    slot_specs = list(make_pibt_slots("pibt"))
    default_params = {"max_steps": 0}   # 0 = 8 * (H + W) * sqrt(n)-ish default

    def _solve(self, ctx: Context, world: World, budget: Budget) -> Result:
        gen = PIBTGenerator(ctx, world, self.slots["pibt.agent_priority"], self.slots["pibt.rank_moves"])
        slot = self.slots.get("pibt.generator")       # registered by generator_slot (import order)
        if slot is not None and not slot.is_default:
            from .generator_slot import SlotGenerator
            gen = SlotGenerator(gen, slot)
        n = ctx.n
        Q = list(ctx.start)
        elapsed = [0] * n
        configs = [Q]
        max_steps = self.params["max_steps"] or 8 * (ctx.H + ctx.W) + 4 * n
        for t in range(max_steps):
            if all(ctx.at_goal(i, Q[i]) for i in range(n)):
                return Result("solved", Plan.from_configs([ctx.poses_all(c) for c in configs]),
                              stats={"steps": t})
            if budget.expired():
                return Result("timeout", stats={"steps": t, "at_goal": sum(ctx.at_goal(i, Q[i]) for i in range(n))})
            gen.time = t
            order = gen.order(Q, elapsed)
            Qn = gen.step(Q, order, elapsed)
            if Qn is None or not step_valid(ctx, Q, Qn):
                return Result("failed", stats={"steps": t, "reason": "generator produced no valid step"})
            Q = Qn
            elapsed = [0 if ctx.at_goal(i, Q[i]) else elapsed[i] + 1 for i in range(n)]
            configs.append(Q)
        if all(ctx.at_goal(i, Q[i]) for i in range(n)):
            return Result("solved", Plan.from_configs([ctx.poses_all(c) for c in configs]),
                          stats={"steps": max_steps})
        return Result("failed", stats={"steps": max_steps, "reason": "step limit",
                                       "at_goal": sum(ctx.at_goal(i, Q[i]) for i in range(n))})
