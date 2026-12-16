import random

from advevolve.adversary import maps
from advevolve.adversary.placement import Fleet, random_instance
from advevolve.adversary.shrink import shrink, solves
from advevolve.core.instance import Semantics
from advevolve.eval.candidate import Candidate


def test_shrink_keeps_the_failure_and_gets_smaller():
    pibt, lacam = Candidate.make("pibt"), Candidate.make("lacam")
    for s in range(10):
        inst = random_instance(maps.FAMILIES["random"](20, 20, random.Random(s)), Fleet.parse("4x2x2,2x3x2,8x1x1"),
                               seed=s, sem=Semantics(True))
        if inst and not solves(pibt, inst, 2.0) and solves(lacam, inst, 2.0):
            break
    small = shrink(inst, pibt, lacam, time_limit=2.0)
    assert small.n_agents < inst.n_agents
    assert small.width * small.height <= inst.width * inst.height
    assert not solves(pibt, small, 2.0) and solves(lacam, small, 2.0)
