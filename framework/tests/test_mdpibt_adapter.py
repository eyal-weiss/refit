import random

import pytest

from advevolve.adversary import maps
from advevolve.adversary.placement import Fleet, random_instance
from advevolve.core.cspace import Context
from advevolve.core.instance import Semantics
from advevolve.core.plan import validate
from advevolve.planners import make_planner
from advevolve.planners.mdpibt import _DEFAULT

pytestmark = pytest.mark.skipif(not _DEFAULT.exists(), reason="external MD-PIBT checkout not present")


def test_mdpibt_plans_pass_our_validator():
    solved = 0
    for s in range(4):
        inst = random_instance(maps.FAMILIES["empty"](16, 16, random.Random(s)), Fleet.parse("2x2x2,1x3x3,4x1x1"),
                               seed=s, sem=Semantics(following=True))
        res = make_planner("mdpibt", seed=s).solve(Context(inst), time_limit=5.0)
        if res.plan is not None:
            rep = validate(inst, res.plan)
            assert rep.valid, rep.errors
            solved += 1
    assert solved >= 3


def test_mdpibt_rejects_unsupported_settings():
    inst = random_instance(maps.empty(12, 12), Fleet.parse("2x2x1,2x1x1"), seed=0)   # 2x1 rectangles
    res = make_planner("mdpibt").solve(Context(inst), time_limit=2.0)
    assert res.status == "failed" and "square" in res.stats["reason"]
