"""MAPF-LNS2 (Li, Chen, Harabor, Stuckey and Koenig, AAAI 2022) for large agents: a hand-adapted baseline, no slot.

Port of the authors' `InitLNS` (vendored at external/LayeredMAPF/third_party/MAPF-LNS2, `src/InitLNS.cpp`):

* Initial solution: prioritised planning in a random order where an agent that cannot avoid the agents planned before
  it gets the path with the fewest collisions with them (soft constraints) instead of failing.
* Repair loop, until no two agents collide or time runs out: choose a neighbourhood of ``neighborhood_size`` agents
  (adaptively among the target-based, collision-based and random rules, roulette wheel with decay and reaction 0.05),
  remove their paths, replan them one at a time in a random order with the same soft search, and keep the new paths
  if the number of colliding pairs does not increase (the reference's PP replanning; it stops early once it is
  exceeded).
* It returns as soon as the plan is collision-free (``InitLNS``; the reference's later cost-improving LNS is not run).

Deviations from the reference, for large agents (stated in docs/plan_after_v1.md and the report):

* Collisions follow this framework's semantics (bodies, the cells swept by turns, following, parked agents), through
  :class:`SoftReservations`, which mirrors :class:`planners.common.Reservations` but records every agent a step
  collides with instead of refusing the step.
* The single-agent search is a space-time A* minimising (collisions, path length), the objective of SIPPS, without
  SIPPS's safe intervals. To keep it tractable it treats every time after the last moving agent parks as one time
  step (only parked agents remain, so the space is static), and it stops after ``max_expansions``; then the agent
  takes its shortest path alone, with its collisions counted (the reference's SIPPS always returns a path). It has no
  path-length horizon, as SIPPS has none (the runs stopped at T + 4 * (distance + 10), which could
  return a colliding path when only a long detour avoids collisions).
* The target-based rule takes the agents whose goal cells lie on the agent's shortest path alone, instead of the
  reference's search for the path through the fewest goals.

The returned plan is checked by the validator like every other planner's.
"""
from __future__ import annotations

import heapq
from collections import defaultdict
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from ..core.cspace import UNREACHABLE, Context
from ..core.plan import Plan
from ..slots.api import World
from .base import Planner, Result, register_family
from .common import Budget

_EMPTY: FrozenSet[int] = frozenset()


class SoftReservations:
    """Paths of the agents planned so far, with several agents allowed per cell and time.

    The collision rules are those of :class:`planners.common.Reservations` (``step_ok``, ``can_park``); here they
    return the set of agents a step or a parking collides with. Paths can be removed again.
    """

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.following = ctx.sem.following
        self.occ: List[Dict[int, Set[int]]] = []          # occ[t][cell] = agents there at time t
        self.sweep: List[Dict[int, Set[int]]] = []        # sweep[t][cell] = agents turning through it in t -> t+1
        self.touch: List[Dict[int, Set[int]]] = []        # touch[t][cell] = agents touching it in t -> t+1
        self.moves: List[Dict[int, FrozenSet[int]]] = []  # moves[t][agent] = end cells, for moving agents
        self.parked: Dict[int, Dict[int, int]] = defaultdict(dict)     # cell -> {agent: from time}, forever
        self.last_use: Dict[int, Dict[int, int]] = defaultdict(dict)   # cell -> {agent: last time it uses the cell}
        self.paths: Dict[int, List[int]] = {}

    def _grow(self, t: int) -> None:
        while len(self.occ) <= t:
            self.occ.append({})
            self.sweep.append({})
            self.touch.append({})
            self.moves.append({})

    def static_from(self) -> int:
        """The time from which only parked agents remain (the longest stored path's end)."""
        return max((len(p) - 1 for p in self.paths.values()), default=0)

    def _entries(self, i: int, path: Sequence[int]):
        """(kind, t, cell) of every record of agent i's path; kinds: occ, sweep, touch, use."""
        sp = self.ctx.space[i]
        for t, p in enumerate(path):
            for c in sp.cells(p):
                yield "occ", t, c
        for t in range(len(path) - 1):
            start, end, sw, moving = sp.profile(path[t], path[t + 1])
            if sw:
                for c in sw:
                    yield "sweep", t, c
            for c in (start | end | (sw or _EMPTY)):
                yield "touch", t, c

    def add_path(self, i: int, path: Sequence[int]) -> None:
        sp = self.ctx.space[i]
        self._grow(len(path))
        lu = self.last_use
        for kind, t, c in self._entries(i, path):
            if kind == "occ":
                self.occ[t].setdefault(c, set()).add(i)
            elif kind == "sweep":
                self.sweep[t].setdefault(c, set()).add(i)
            else:
                self.touch[t].setdefault(c, set()).add(i)
                continue
            if t > lu[c].get(i, -1):
                lu[c][i] = t
        for t in range(len(path) - 1):
            start, end, sw, moving = sp.profile(path[t], path[t + 1])
            if moving:
                self.moves[t][i] = end
        tf = len(path) - 1
        for c in sp.cells(path[-1]):
            self.parked[c][i] = tf
        self.paths[i] = list(path)

    def remove_path(self, i: int) -> None:
        path = self.paths.pop(i)
        sp = self.ctx.space[i]
        for kind, t, c in self._entries(i, path):
            table = self.occ if kind == "occ" else self.sweep if kind == "sweep" else self.touch
            s = table[t].get(c)
            if s is not None:
                s.discard(i)
                if not s:
                    del table[t][c]
            self.last_use[c].pop(i, None)
        for t in range(len(path) - 1):
            self.moves[t].pop(i, None)
        for c in sp.cells(path[-1]):
            self.parked[c].pop(i, None)

    # ---- who is where ----------------------------------------------------
    def _occupants(self, t: int, c: int) -> Set[int]:
        out = set(self.occ[t].get(c, _EMPTY)) if t < len(self.occ) else set()
        for j, tf in self.parked.get(c, {}).items():
            if t >= tf:
                out.add(j)
        return out

    def _touchers(self, t: int, c: int) -> Set[int]:
        out = set(self.touch[t].get(c, _EMPTY)) if t < len(self.touch) else set()
        for j, tf in self.parked.get(c, {}).items():
            if t >= tf:
                out.add(j)
        return out

    def step_conflicts(self, i: int, a: int, b: int, t: int) -> Set[int]:
        """The agents that agent i's step a -> b during t -> t+1 collides with (Reservations.step_ok's rules)."""
        start, end, sw, moving = self.ctx.space[i].profile(a, b)
        out: Set[int] = set()
        if not self.following:
            for c in (start | end | (sw or _EMPTY)):
                out |= self._touchers(t, c)
            out.discard(i)
            return out
        for c in end:
            out |= self._occupants(t + 1, c)
        in_range = t < len(self.occ)
        if moving and in_range:
            for c in end:
                for j in self.occ[t].get(c, _EMPTY):
                    e = self.moves[t].get(j)
                    if e is not None and e & start:
                        out.add(j)
        if sw:
            for c in sw:
                out |= self._occupants(t, c)
                out |= self._occupants(t + 1, c)
                if in_range:
                    out |= self.sweep[t].get(c, _EMPTY)
        if in_range and self.sweep[t]:
            sweep_t = self.sweep[t]
            for c in (start | end):
                out |= sweep_t.get(c, _EMPTY)
        out.discard(i)
        return out

    def park_conflicts(self, i: int, p: int, t: int) -> Set[int]:
        """The agents that agent i stopping at pose p from time t onward collides with (Reservations.can_park)."""
        out: Set[int] = set()
        for c in self.ctx.space[i].cells(p):
            for j in self.parked.get(c, {}):
                out.add(j)
            for j, lt in self.last_use.get(c, {}).items():
                if lt >= t:
                    out.add(j)
        out.discard(i)
        return out

    def path_conflicts(self, i: int, path: Sequence[int]) -> Set[int]:
        """Every agent agent i's path collides with (the path need not be stored)."""
        out: Set[int] = set()
        for t in range(len(path) - 1):
            out |= self.step_conflicts(i, path[t], path[t + 1], t)
        out |= self.park_conflicts(i, path[-1], len(path) - 1)
        return out

    # ---- queries of the neighbourhood rules (same in NativeSoftReservations) ----
    def occupants(self, t: int, c: int) -> List[int]:
        return sorted(self._occupants(t, c))

    def parked_on(self, c: int) -> List[int]:
        return sorted(self.parked.get(c, {}))

    def occ_history(self, cells) -> List[Tuple[int, int]]:
        """(time, agent) of every stored agent on any of the cells, sorted."""
        return sorted({(t, j) for t, occ_t in enumerate(self.occ) for c in cells for j in occ_t.get(c, _EMPTY)})


class NativeSoftReservations:
    """The C++ port of SoftReservations (native/stcore/stcore.cpp); same interface. tests/test_lns2.py compares them."""

    native = True

    def __init__(self, ctx: Context):
        from . import native
        self.ctx = ctx
        self._r = native.module().SoftReservations([native._table(ctx.space[i]) for i in range(ctx.n)],
                                                   bool(ctx.sem.following), ctx.H * ctx.W)
        self._goals = native._goal_masks(ctx)

    def add_path(self, i: int, path) -> None:
        self._r.add_path(i, [int(p) for p in path])

    def remove_path(self, i: int) -> None:
        self._r.remove_path(i)

    def static_from(self) -> int:
        return self._r.static_from()

    def step_conflicts(self, i: int, a: int, b: int, t: int) -> Set[int]:
        return set(self._r.step_conflicts(i, int(a), int(b), int(t)))

    def park_conflicts(self, i: int, p: int, t: int) -> Set[int]:
        return set(self._r.park_conflicts(i, int(p), int(t)))

    def path_conflicts(self, i: int, path) -> Set[int]:
        return set(self._r.path_conflicts(i, [int(p) for p in path]))

    def occupants(self, t: int, c: int) -> List[int]:
        return list(self._r.occupants(int(t), int(c)))

    def parked_on(self, c: int) -> List[int]:
        return list(self._r.parked_on(int(c)))

    def occ_history(self, cells) -> List[Tuple[int, int]]:
        return [tuple(e) for e in self._r.occ_history(sorted(int(c) for c in cells))]


def new_soft_reservations(ctx: Context):
    """The native soft table when the native core is built (and not disabled), else the Python reference."""
    from . import native
    return NativeSoftReservations(ctx) if native.available() else SoftReservations(ctx)


def shortest_alone(ctx: Context, i: int) -> List[int]:
    """Agent i's shortest path ignoring everyone (the first successor that gets closer, in succ order)."""
    sp, dist = ctx.space[i], ctx.dist[i]
    p = ctx.start[i]
    path = [p]
    while p not in ctx.goal_sets[i]:
        p = next(q for q, _ in sp.succ(p) if dist[q] == dist[p] - 1)
        path.append(p)
    return path


def soft_astar(ctx: Context, i: int, res: SoftReservations, budget: Budget, max_expansions: int,
               extra_horizon: Optional[int] = None) -> Tuple[Optional[List[int]], int]:
    """A path for agent i that minimises collisions with the stored paths, then length (SIPPS's objective).

    Returns (path, expansions); the path is None when the expansion cap or the time limit is reached first.
    """
    if getattr(res, "native", False):
        from . import native
        path, exp = native.module().soft_astar(res._r, i, int(ctx.start[i]), ctx.dist[i], res._goals[i],
                                               int(max_expansions), -1 if extra_horizon is None else int(extra_horizon),
                                               float(budget.remaining()))
        return (list(path) if path is not None else None), int(exp)
    sp, dist = ctx.space[i], ctx.dist[i]
    s = ctx.start[i]
    if dist[s] >= UNREACHABLE:
        return None, 0
    T = res.static_from()                 # after T nothing moves: times > T are one state
    # No path-length horizon by default: the state space is finite without one (times > T are one state), and a
    # horizon would hand an agent a colliding path when only a long detour avoids collisions (the first runs used
    # T + 4 * (distance + 10)).
    t_max = None if extra_horizon is None else T + extra_horizon
    tie = 0
    h0 = int(dist[s])
    # (collisions, f, h, tie, pose, t, final, parent state); a state's parent is fixed when the state is closed, since
    # (unlike the hard search) routes to the same state differ in collisions
    heap: list = [(0, h0, h0, tie, s, 0, False, None)]
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    closed = set()
    expansions = 0
    while heap:
        coll, f, h, _, p, t, final, par = heapq.heappop(heap)
        if final:
            path = [p]
            key = (p, t)
            while key in parent:
                key = parent[key]
                path.append(key[0])
            return path[::-1], expansions
        key = (p, min(t, T + 1))
        if key in closed:
            continue
        closed.add(key)
        if par is not None:
            parent[(p, t)] = par
        expansions += 1
        if expansions > max_expansions or (expansions & 1023 == 0 and budget.expired()):
            return None, expansions
        if p in ctx.goal_sets[i]:
            k = len(res.park_conflicts(i, p, t))
            tie += 1
            heapq.heappush(heap, (coll + k, t, 0, tie, p, t, True, None))
        if t_max is not None and t >= t_max:
            continue
        for q, _ in sp.succ(p):
            dq = dist[q]
            if dq >= UNREACHABLE or (q, min(t + 1, T + 1)) in closed:
                continue
            c = coll + len(res.step_conflicts(i, p, q, t))
            tie += 1
            heapq.heappush(heap, (c, t + 1 + int(dq), int(dq), tie, q, t + 1, False, (p, t)))
    return None, expansions


@register_family
class LNS2(Planner):
    family = "lns2"
    slot_specs = []
    default_params = {"neighborhood_size": 8, "destroy": "adaptive", "max_expansions": 2_000_000,
                      "decay": 0.05, "reaction": 0.05}

    RULES = ("target", "collision", "random")

    def _solve(self, ctx: Context, world: World, budget: Budget) -> Result:
        n, rng, P = ctx.n, self.rng, self.params
        res = new_soft_reservations(ctx)
        self.stats = {"expansions": 0, "fallbacks": 0, "iterations": 0, "accepted": 0}
        paths: Dict[int, List[int]] = {}
        graph: Dict[int, Set[int]] = {i: set() for i in range(n)}

        # initial solution: soft PP in a random order
        order = list(range(n))
        rng.shuffle(order)
        for i in order:
            if budget.expired():
                return self._result("timeout", ctx, paths, graph, initial=True)
            path = self._plan_one(ctx, i, res, budget)
            for j in res.path_conflicts(i, path):
                graph[i].add(j)
                graph[j].add(i)
            res.add_path(i, path)
            paths[i] = path
        self.stats["initial_pairs"] = self._pairs(graph)

        weights = [1.0, 1.0, 1.0]
        size = min(int(P["neighborhood_size"]), n)
        while self._pairs(graph) > 0 and not budget.expired():
            self.stats["iterations"] += 1
            rule = self._choose_rule(weights) if P["destroy"] == "adaptive" else self.RULES.index(P["destroy"])
            nb = self._neighbourhood(self.RULES[rule], ctx, res, paths, graph, size)
            old = {(min(a, j), max(a, j)) for a in nb for j in graph[a]}
            if not old:
                weights[rule] *= 1 - P["decay"]
                continue
            old_paths = {a: paths[a] for a in nb}
            for a in nb:
                res.remove_path(a)
            new_pairs: Set[Tuple[int, int]] = set()
            new_paths: Dict[int, List[int]] = {}
            shuffled = list(nb)
            rng.shuffle(shuffled)
            ok = True
            for a in shuffled:
                if budget.expired():
                    ok = False
                    break
                path = self._plan_one(ctx, a, res, budget)
                for j in res.path_conflicts(a, path):
                    new_pairs.add((min(a, j), max(a, j)))
                new_paths[a] = path
                res.add_path(a, path)
                if len(new_pairs) > len(old):
                    ok = False
                    break
            if ok and len(new_pairs) <= len(old):
                self.stats["accepted"] += 1
                for a, j in old:
                    graph[a].discard(j)
                    graph[j].discard(a)
                for a, j in new_pairs:
                    graph[a].add(j)
                    graph[j].add(a)
                paths.update(new_paths)
            else:
                for a in new_paths:
                    res.remove_path(a)
                for a, path in old_paths.items():
                    res.add_path(a, path)
            if len(new_pairs) < len(old) and ok:
                weights[rule] = P["reaction"] * (len(old) - len(new_pairs)) + (1 - P["reaction"]) * weights[rule]
            else:
                weights[rule] *= 1 - P["decay"]
        return self._result("solved" if self._pairs(graph) == 0 else "timeout", ctx, paths, graph)

    # ---- pieces ------------------------------------------------------------
    def _plan_one(self, ctx: Context, i: int, res: SoftReservations, budget: Budget) -> List[int]:
        path, exp = soft_astar(ctx, i, res, budget, int(self.params["max_expansions"]))
        self.stats["expansions"] += exp
        if path is None:
            self.stats["fallbacks"] += 1
            path = shortest_alone(ctx, i)
        return path

    @staticmethod
    def _pairs(graph: Dict[int, Set[int]]) -> int:
        return sum(len(s) for s in graph.values()) // 2

    def _result(self, status: str, ctx: Context, paths, graph, initial: bool = False) -> Result:
        stats = dict(self.stats, colliding_pairs=self._pairs(graph), initial_incomplete=initial)
        if status != "solved":
            return Result(status, stats=stats)
        return Result("solved", Plan([ctx.poses(i, paths[i]) for i in range(ctx.n)]), stats=stats)

    def _choose_rule(self, weights: List[float]) -> int:
        r = self.rng.random() * sum(weights)
        acc = 0.0
        for k, w in enumerate(weights):
            acc += w
            if r <= acc:
                return k
        return len(weights) - 1

    def _neighbourhood(self, rule: str, ctx: Context, res: SoftReservations, paths, graph, size: int) -> List[int]:
        rng = self.rng
        colliding = [a for a in range(ctx.n) if graph[a]]
        if rule == "collision":
            v = rng.choice(colliding)
            comp, stack = {v}, [v]                      # v's connected component of the collision graph
            while stack:
                a = stack.pop()
                for j in graph[a]:
                    if j not in comp:
                        comp.add(j)
                        stack.append(j)
            if len(comp) <= size:
                nb, fails = set(comp), 0
                while len(nb) < size and fails < 10:
                    a2 = self._random_walk(rng.choice(sorted(nb)), ctx, res, paths)
                    if a2 is None:
                        fails += 1
                    else:
                        nb.add(a2)
                return sorted(nb)
            a = rng.choice(sorted(comp))
            nb = {a}
            while len(nb) < size:
                a = rng.choice(sorted(graph[a]))
                nb.add(a)
            return sorted(nb)
        if rule == "target":
            weights = [len(graph[a]) for a in range(ctx.n)]
            a = rng.choices(range(ctx.n), weights=weights)[0]
            start_cells = ctx.space[a].cells(ctx.start[a])
            a_start = [(t, j) for t, j in res.occ_history(start_cells) if j != a]   # agents on a's start cells
            on_path = set()
            for p in shortest_alone(ctx, a):
                on_path |= ctx.space[a].cells(p)
            a_target = sorted({j for c in on_path for j in res.parked_on(c) if j != a})
            nb = {a}
            if len(a_start) + len(a_target) >= size - 1:
                if not a_start:
                    nb.update(rng.sample(a_target, size - 1))
                elif len(a_target) >= size:
                    nb.update(rng.sample(a_target, size - 2))
                    nb.add(a_start[0][1])
                else:
                    nb.update(a_target)
                    for _, j in a_start:
                        if len(nb) >= size:
                            break
                        nb.add(j)
            elif a_start or a_target:
                nb.update(a_target)
                nb.update(j for _, j in a_start)
                tabu = set()
                while len(nb) < size:
                    b = rng.choice(sorted(nb))
                    tabu.add(b)
                    if len(tabu) == len(nb):
                        break
                    targets = [j for p in paths[b] for c in ctx.space[b].cells(p) for j in res.parked_on(c)
                               if j != b]
                    if targets:
                        nb.add(rng.choice(targets))
            return sorted(nb)
        # random: agents weighted by (degree in the collision graph + 1)
        if size >= ctx.n:
            return list(range(ctx.n))
        weights = [len(graph[a]) + 1 for a in range(ctx.n)]
        nb = set()
        while len(nb) < size:
            nb.update(rng.choices(range(ctx.n), weights=weights, k=size - len(nb)))
        return sorted(nb)

    def _random_walk(self, a: int, ctx: Context, res: SoftReservations, paths) -> Optional[int]:
        """From a random point of agent a's path, walk randomly until a cell is occupied by another agent; return it."""
        path = paths[a]
        rng = self.rng
        t = rng.randrange(len(path))
        p = path[t]
        sp = ctx.space[a]
        horizon = res.static_from()
        while t <= horizon:
            others = set()
            for c in sp.cells(p):
                others.update(res.occupants(t, c))
            others.discard(a)
            if others:
                return rng.choice(sorted(others))
            p = rng.choice([q for q, _ in sp.succ(p)])
            t += 1
        return None
