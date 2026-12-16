"""Differential test: the four implementations of the collision rules must agree.

For random small maps, fleets, configurations and candidate joint steps:
  validator (core/plan.py)  ==  step_valid (LaCAM host check)
                            ==  JointStep accepts, in any assignment order
                            ==  Reservations.step_ok accepts, in any insertion order
"""
import random

import numpy as np
import pytest

from advevolve.core.cspace import Context, CSpace
from advevolve.core.geometry import BodyShape
from advevolve.core.instance import Agent, AgentKind, Instance, Semantics
from advevolve.core.plan import Plan, validate
from advevolve.planners.common import JointStep, Reservations, step_valid

SHAPES = [(1, 1), (2, 1), (1, 2), (2, 2), (3, 2)]


def random_case(rng: random.Random, motion: str, sem: Semantics):
    H = W = 7
    grid = np.zeros((H, W), dtype=bool)
    for _ in range(rng.randint(0, 5)):
        grid[rng.randrange(H), rng.randrange(W)] = True
    n = rng.randint(2, 4)
    kinds = [AgentKind(BodyShape(*rng.choice(SHAPES)), motion) for _ in range(n)]
    spaces = {k: CSpace(grid, k, sem) for k in set(kinds)}
    taken = set()
    Q = []
    for k in kinds:
        sp = spaces[k]
        hs = range(4) if motion != "translate4" else (0,)
        cands = [sp.pid(x, y, h) for h in hs for y in range(H) for x in range(W) if sp.valid[h, y, x]]
        rng.shuffle(cands)
        for p in cands:
            if not (sp.cells(p) & taken):
                taken |= sp.cells(p)
                Q.append(p)
                break
        else:
            return None
    Qn = [rng.choice(spaces[k].succ(p))[0] for k, p in zip(kinds, Q)]
    agents = [Agent(k, spaces[k].pose(p), spaces[k].pose(q)) for k, p, q in zip(kinds, Q, Qn)]
    inst = Instance(grid, agents, sem)
    return inst, Q, Qn


def joint_step_accepts(ctx, Q, Qn, order) -> bool:
    js = JointStep(ctx, Q)
    for i in order:
        ok, _ = js.check(i, Qn[i])
        if not ok:
            return False
        js.do_assign(i, Qn[i])
    return True


def reservations_accept(ctx, Q, Qn, order) -> bool:
    res = Reservations(ctx)
    for i in order:
        if not res.step_ok(i, Q[i], Qn[i], 0):
            return False
        res.add_path(i, [Q[i], Qn[i]])
    return True


@pytest.mark.parametrize("motion", ["translate4", "forward_backward_rotate", "omni_rotate"])
@pytest.mark.parametrize("following", [True, False])
def test_four_implementations_agree(motion, following):
    rng = random.Random(hash((motion, following)) & 0xFFFF)
    sem = Semantics(following=following, rotation_sweep=True)
    checked = disagreements = 0
    n_valid = 0
    for _ in range(600):
        case = random_case(rng, motion, sem)
        if case is None:
            continue
        inst, Q, Qn = case
        ctx = Context(inst)
        plan = Plan([[inst.agents[i].start, inst.agents[i].goal] for i in range(len(Q))])
        truth = validate(inst, plan).valid
        n_valid += truth
        verdicts = {"step_valid": step_valid(ctx, Q, Qn)}
        for k in range(3):
            order = list(range(len(Q)))
            rng.shuffle(order)
            verdicts[f"jointstep{k}"] = joint_step_accepts(ctx, Q, Qn, order)
            verdicts[f"reservations{k}"] = reservations_accept(ctx, Q, Qn, order)
        bad = {k: v for k, v in verdicts.items() if v != truth}
        checked += 1
        assert not bad, (f"validator={truth} but {bad}; motion={motion} following={following} "
                         f"agents={[(a.kind.shape.name, a.start, a.goal) for a in inst.agents]}")
    assert checked > 300 and 0 < n_valid < checked  # both outcomes exercised
