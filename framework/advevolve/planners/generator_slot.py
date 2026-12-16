"""The full configuration-generator slot for LaCAM (``lacam.generator``).

``rank_moves`` and ``agent_priority`` only tune the built-in large-agent PIBT
step. This slot lets evolved code write the whole step: which agents move
first, whom to push, when to wait and clear a turn's sweep area, how deep to
search. The code works through :class:`StepAPI`, a facade over the host's
incremental joint-step builder, so it never has to re-implement collision
checking, and it cannot corrupt host state.

The host applies LaCAM's constraints before calling the slot, completes any
agent the slot left unassigned with a wait (if that is legal), and LaCAM
validates the result with ``step_valid``. A crash resets the builder and the
default program runs instead. So LaCAM's completeness holds for any code here
(docs/guarantees.md §3).

The default program below is a line-by-line re-implementation of the built-in
generator in :mod:`planners.pibt`; ``tests/test_generator_slot.py`` checks that
both produce the same steps.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from ..core.cspace import Context
from ..slots.api import WORLD_API_DOC, World
from ..slots.runtime import SlotRuntime
from ..slots.spec import SlotSpec, register
from .common import JointStep
from .pibt import PIBT as _PIBT, PIBTGenerator, _copy_options, _valid_ranking

STEP_API_DOC = """\
`step` (one joint step from the current configuration; poses are (x, y, h)):
  step.n_agents
  step.pose(i)            current pose of agent i
  step.assigned(i)        next pose already chosen for agent i, or None
  step.constrained()      agents whose next pose LaCAM fixed before your code runs
  step.options(i)         list of dicts, one per legal next pose on the static map:
                          pose, dist (steps to goal), wait (bool), turn (bool),
                          blockers (count), blocker_ids (agents now covering cells it would enter)
  step.rank(i, options)   indices of options in the baseline preference order
  step.check(i, pose)     -> (ok, blockers): ok if compatible with everything assigned so far;
                          blockers = unassigned agents that must move away (push them)
  step.sweepers(i, pose)  for a turn blocked only by unassigned agents standing in its sweep:
                          their ids; otherwise None
  step.assign(i, pose)    commit agent i's next pose (only after check(i, pose) was ok)
  step.clear(i, pose)     agent i waits this step and reserves the sweep of the turn to `pose`
                          (only if sweepers(i, pose) is not None); returns the agents to push out
  step.blockers_of(i)     unassigned agents covering cells that assigned agent i will enter
  step.mark() -> m        and step.undo(m): roll back every assignment made after mark()
  step.exhausted()        True once the per-step work budget is used up (stop pushing)
  step.time               the current timestep: steps since the start in PIBT; in LaCAM the depth of the
                          configuration being expanded (the search backtracks, so it can go down as well as up)
  step.state(i)           dict: pose, dist, at_goal, elapsed (steps since last at goal), time
Agents left unassigned when your function returns wait, if that is legal; otherwise the
step fails and LaCAM tries another successor.
"""

GENERATOR_DEFAULT = '''\
def generate(order, step, view):
    # Large-agent PIBT: in priority order, each agent takes its best compatible move and
    # recursively pushes every agent in the way; a failed push undoes the whole branch.
    # A turn blocked only by agents standing in its sweep makes the agent wait and push
    # them out of the sweep area, so it can turn next step.
    def push(i, depth):
        if depth > 0 and step.exhausted():
            return False
        opts = step.options(i)
        here_dist = step.state(i)["dist"]
        for k in step.rank(i, opts):
            o = opts[k]
            if depth > 0 and o["wait"]:
                continue
            ok, blockers = step.check(i, o["pose"])
            if not ok:
                if depth == 0 and o["dist"] < here_dist and step.sweepers(i, o["pose"]):
                    m = step.mark()
                    out = step.clear(i, o["pose"])
                    if out is not None and push_all(out, 0):
                        return True
                    step.undo(m)
                continue
            m = step.mark()
            step.assign(i, o["pose"])
            if push_all(blockers, depth):
                return True
            step.undo(m)
        return False

    def push_all(agents, depth):
        for j in agents:
            if step.assigned(j) is None and not push(j, depth + 1):
                return False
        return True

    for i in step.constrained():
        if not push_all(step.blockers_of(i), 0):
            return
    for i in order:
        if step.assigned(i) is None and not push(i, 0):
            here = step.pose(i)
            ok, blockers = step.check(i, here)
            if not ok or blockers:
                return
            step.assign(i, here)
'''

GENERATOR = register(SlotSpec(
    name="lacam.generator",
    family="lacam",
    function="generate",
    signature="def generate(order, step, view) -> None",
    contract=(
        "Assign a next pose to agents for one joint step of LaCAM, using the `step` API below. `order` lists "
        "the agents not yet assigned, highest priority first. Use step.check before step.assign, and push "
        "blockers recursively; roll back failed branches with step.mark/step.undo. Return nothing."
    ),
    default_source=GENERATOR_DEFAULT,
    guarantee="LaCAM stays complete for any code in this slot (the host validates every step).",
    api_doc=WORLD_API_DOC + "\n" + STEP_API_DOC,
))

# The same slot for the standalone PIBT host (one step per timestep, no search around it).
PIBT_GENERATOR = register(SlotSpec(
    name="pibt.generator",
    family="pibt",
    function="generate",
    signature="def generate(order, step, view) -> None",
    contract=(
        "Assign a next pose to agents for one timestep of PIBT, using the `step` API below. `order` lists "
        "the agents, highest priority first. Use step.check before step.assign, and push blockers "
        "recursively; roll back failed branches with step.mark/step.undo. Agents left unassigned wait if "
        "that is legal. Return nothing. There is no search around this step: a step that leaves agents "
        "stuck repeats, so avoiding deadlocks and livelocks across timesteps is up to this function."
    ),
    default_source=GENERATOR_DEFAULT,
    guarantee="None for large agents (standalone PIBT is incomplete); the host validates every step, so "
              "plans are always valid.",
    api_doc=WORLD_API_DOC + "\n" + STEP_API_DOC,
))
_PIBT.slot_specs = _PIBT.slot_specs + [PIBT_GENERATOR]


class StepAPI:
    """Facade given to generator code. Public methods only; host state stays private."""

    def __init__(self, gen: PIBTGenerator, js: JointStep, elapsed: Sequence[int], constrained: List[int]):
        self._gen = gen
        self._js = js
        self._ctx = gen.ctx
        self._elapsed = elapsed
        self._constrained = list(constrained)
        self._base = js.mark()
        self.n_agents = gen.ctx.n

    @property
    def time(self) -> int:
        return int(self._gen.time)

    def _pid(self, i: int, pose) -> int:
        sp = self._ctx.space[i]
        x, y, h = pose
        p = sp.pid(int(x), int(y), int(h))
        if p not in {q for q, _ in sp.succ(self._js.Q[i])}:
            raise ValueError(f"{pose} is not a legal next pose of agent {i}")
        return p

    def pose(self, i: int):
        return self._ctx.space[i].pose(self._js.Q[i])

    def assigned(self, i: int):
        a = self._js.assign[i]
        return None if a is None else self._ctx.space[i].pose(a)

    def constrained(self) -> List[int]:
        return list(self._constrained)

    def options(self, i: int) -> List[Dict]:
        _, opts = self._gen._options(self._js, i)
        return _copy_options(opts)

    def rank(self, i: int, options: List[Dict]) -> List[int]:
        state = self._gen._state(i, self._js.Q[i], self._elapsed[i])
        return list(self._gen.rank.call(i, _copy_options(options), state, self._gen.world,
                                        check=lambda o: _valid_ranking(o, len(options))))

    def check(self, i: int, pose) -> Tuple[bool, List[int]]:
        ok, blockers = self._js.check(i, self._pid(i, pose))
        return ok, list(blockers)

    def _check_free(self, i: int, b: int, out: List[int]):
        """A re-check that does not count against the work budget."""
        r = self._js.check(i, b, out)
        self._js.checks -= 1
        return r

    def sweepers(self, i: int, pose) -> Optional[List[int]]:
        out: List[int] = []
        ok, _ = self._check_free(i, self._pid(i, pose), out)
        return list(out) if (not ok and out) else None

    def assign(self, i: int, pose) -> None:
        b = self._pid(i, pose)
        if self._js.assign[i] is not None:
            raise ValueError(f"agent {i} is already assigned")
        ok, _ = self._js.check(i, b)
        if not ok:
            raise ValueError(f"agent {i}: {pose} conflicts with assigned agents")
        self._js.do_assign(i, b)

    def clear(self, i: int, pose) -> Optional[List[int]]:
        b = self._pid(i, pose)
        out: List[int] = []
        ok, _ = self._check_free(i, b, out)
        if ok or not out:
            return None
        here = self._js.Q[i]
        ok, blockers = self._js.check(i, here)
        if not ok or blockers or self._js.assign[i] is not None:
            return None
        _, _, sw, _ = self._ctx.space[i].profile(here, b)
        self._js.do_assign(i, here, reserve=frozenset(sw) - self._ctx.space[i].cells(here))
        return out

    def blockers_of(self, i: int) -> List[int]:
        if self._js.prof[i] is None:
            return []
        return self._gen._blockers(self._js, i)

    def mark(self) -> int:
        return self._js.mark()

    def undo(self, m: int) -> None:
        self._js.undo(max(int(m), self._base))

    def exhausted(self) -> bool:
        return self._js.checks > self._gen.max_checks

    def state(self, i: int) -> Dict:
        return self._gen._state(i, self._js.Q[i], self._elapsed[i])


class SlotGenerator:
    """Runs the ``lacam.generator`` slot as LaCAM's successor generator."""

    def __init__(self, base: PIBTGenerator, slot: SlotRuntime):
        self.base = base
        self.slot = slot

    @property
    def time(self) -> int:
        return self.base.time

    @time.setter
    def time(self, t: int) -> None:
        self.base.time = t

    def order(self, Q: Sequence[int], elapsed: Sequence[int]) -> List[int]:
        return self.base.order(Q, elapsed)

    def step(self, Q: Sequence[int], order: Sequence[int], elapsed: Sequence[int],
             constraints: Sequence[Tuple[int, int]] = ()) -> Optional[List[int]]:
        js = JointStep(self.base.ctx, Q)
        self.base._elapsed = elapsed
        for i, b in constraints:
            ok, _ = js.check(i, b)
            if not ok:
                return None
            js.do_assign(i, b)
        base_mark = js.mark()
        api = StepAPI(self.base, js, elapsed, [i for i, _ in constraints])
        rest = [i for i in order if js.assign[i] is None]
        self.slot.calls += 1
        try:
            self.slot.fn(rest, api, self.base.world)
        except Exception as e:  # noqa: BLE001 - evolved code may raise anything
            self.slot.exceptions += 1
            if self.slot.first_error is None:
                self.slot.first_error = f"{type(e).__name__}: {e}"
            js.undo(base_mark)
            self.slot.default_fn(rest, api, self.base.world)
        for i in order:
            if js.assign[i] is None:
                ok, blockers = js.check(i, Q[i])
                if not ok or blockers:
                    return None
                js.do_assign(i, Q[i])
        return js.result()
