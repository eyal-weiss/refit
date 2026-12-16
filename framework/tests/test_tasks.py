import numpy as np
import pytest

from advevolve.adversary import maps
from advevolve.adversary.placement import Fleet
from advevolve.adversary.tasks import LargeAgentTaskSpace, reflect01
from advevolve.core.cspace import Context
from advevolve.core.geometry import cells_at
from advevolve.core.instance import Semantics


@pytest.mark.parametrize("motion", ["translate4", "forward_backward_rotate"])
def test_decoded_task_sets_are_valid_and_deterministic(motion):
    grid = maps.warehouse(32, 32, shelf_len=6, shelf_depth=2, aisle=3, cross_aisle=3, margin=2)
    ts = LargeAgentTaskSpace(grid, Fleet.parse("4x2x2,2x3x2,8x1x1", motion), Semantics(True))
    rng = np.random.default_rng(0)
    for _ in range(5):
        g = rng.normal(0.5, 1.0, ts.genotype_size + 1)
        inst = ts.decode(g)
        assert inst is not None and inst.n_agents == 14
        starts = [cells_at(a.kind.shape, *a.start) for a in inst.agents]
        goals = [cells_at(a.kind.shape, a.goal[0], a.goal[1], a.goal[2] if a.goal[2] is not None else a.start[2])
                 for a in inst.agents]
        for group in (starts, goals):
            union = set()
            for c in group:
                assert not (c & union)
                union |= c
        ctx = Context(inst)
        assert not ctx.solvable_individually()          # every goal reachable alone
        assert ts.decode(g).to_dict() == inst.to_dict()  # deterministic
        m = ts.measures(inst, ctx)
        assert 0 <= m["task_congestion"] <= 1 and m["task_dist_mean"] > 0


def test_reflection():
    x = np.linspace(-3, 3, 601)
    y = reflect01(x)
    assert y.min() >= 0 and y.max() <= 1
