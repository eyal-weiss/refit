"""Memory in slots (protocol §7): allowed per planner run by default, forbidden with slot_memory=False."""
import random

import pytest

from advevolve.adversary import maps
from advevolve.adversary.placement import Fleet, random_instance
from advevolve.core.cspace import Context
from advevolve.core.instance import Semantics
from advevolve.designer import prompts
from advevolve.eval.candidate import Candidate
from advevolve.planners import make_planner
from advevolve.slots.loader import SlotCompileError, static_check
from advevolve.slots.spec import REGISTRY, get_spec

STATEFUL_ORDER = '''\
MEM = {"calls": 0}


def priority_order(view):
    MEM["calls"] += 1
    order = list(range(view.n_agents))
    return order if MEM["calls"] == 1 else order[::-1]
'''


@pytest.mark.parametrize("src", [
    "MEM = {}\ndef f(x):\n    MEM[x] = 1\n    return x\n",
    "SEEN = []\ndef f(x):\n    return x\n",
    "import functools\n@functools.lru_cache(None)\ndef f(x):\n    return x\n",
    "def f(x, cache={}):\n    return x\n",
    "class S:\n    d = {}\ndef f(x):\n    return x\n",
    "import random\nRNG = random.Random(0)\ndef f(x):\n    return x\n",
    "def make():\n    c = {}\n    def g(x):\n        return x\n    return g\nf = make()\n",
    "for k in range(3):\n    pass\ndef f(x):\n    return x\n",
])
def test_no_memory_rejects_module_level_state(src):
    assert static_check(src, memory=False)


def test_no_memory_accepts_constants_and_functions():
    src = ('"""doc"""\nimport math\nimport heapq\nfrom collections import deque\n'
           'DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))\nINF = math.inf\nBIG = 10 ** 9\nNEG = -BIG\n'
           'KINDS = frozenset({"a", "b"})\nIDX = tuple(range(4))\n'
           'def helper(x, k=3, name="n", d=DIRS):\n    seen = {}\n    def inner():\n        nonlocal k\n'
           '        k += 1\n        return k\n    return inner() + x\n'
           'def f(x):\n    return helper(x)\n')
    assert static_check(src, memory=False) == []


def test_memory_mode_allows_module_level_dict_but_not_global():
    assert static_check("MEM = {}\ndef f(x):\n    MEM[x] = 1\n    return x\n", memory=True) == []
    assert static_check("N = 0\ndef f(x):\n    global N\n    N += 1\n    return x\n", memory=True)


def test_every_default_program_is_stateless():
    for name, spec in REGISTRY.items():
        assert static_check(spec.default_source, memory=False) == [], name


def _instance(seed=0):
    return random_instance(maps.FAMILIES["empty"](12, 12, random.Random(seed)),
                           Fleet.parse("2x2x2,4x1x1", "translate4"), seed=seed, sem=Semantics(True))


def test_memory_lives_for_one_planner_run_only():
    inst = _instance()
    a = make_planner("pp", {"pp.priority_order": STATEFUL_ORDER}).solve(Context(inst), 10.0)
    b = make_planner("pp", {"pp.priority_order": STATEFUL_ORDER}).solve(Context(inst), 10.0)
    assert a.status == b.status == "solved"
    assert a.plan.paths == b.plan.paths            # each planner run compiles the program afresh
    same = make_planner("pp", {"pp.priority_order": STATEFUL_ORDER})
    first, second = same.solve(Context(inst), 10.0), same.solve(Context(inst), 10.0)
    assert first.plan.paths != second.plan.paths   # the test can see state (reused planner object)


def test_slot_memory_false_rejects_stateful_program_at_load():
    with pytest.raises(SlotCompileError):
        make_planner("pp", {"pp.priority_order": STATEFUL_ORDER}, {"slot_memory": False})
    p = make_planner("pp", params={"slot_memory": False})          # defaults load in strict mode
    assert p.solve(Context(_instance()), 10.0).status == "solved"


def test_candidate_key_and_prompt_follow_the_switch():
    assert Candidate.make("pp", params={"slot_memory": True}).key == Candidate.make("pp").key
    assert Candidate.make("pp", params={"slot_memory": False}).key != Candidate.make("pp").key
    spec = get_spec("lacam.generator")
    assert "may keep state" in prompts.system_prompt(spec, True) and "backtracks" in prompts.system_prompt(spec, True)
    assert "Keep no state" in prompts.system_prompt(spec, False)
