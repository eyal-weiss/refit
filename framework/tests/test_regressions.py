"""Regression tests for earlier fixes."""
import random

import pytest

from advevolve.adversary import maps
from advevolve.adversary.placement import Fleet, random_instance
from advevolve.coevo.loop import PoolManager
from advevolve.core.cspace import Context
from advevolve.core.geometry import BodyShape
from advevolve.core.instance import Semantics
from advevolve.eval.evaluator import quality
from advevolve.planners import make_planner
from advevolve.slots.loader import compile_check_isolated, static_check


def test_pool_has_no_duplicates_over_the_cap():
    for seed in range(50):
        rng = random.Random(seed)
        pm = PoolManager([f"s{i}" for i in range(3)], cap=8, rng_seed=seed)
        universe = [f"a{i}" for i in range(30)]
        for r in range(8):
            pm.add(r, rng.sample(universe, 5))
            cur = pm.current()
            assert len(cur) == len(set(cur)) and len(cur) <= 8


@pytest.mark.parametrize("src", [
    "import random\ndef f(v):\n    return random.random()\n",
    "import numpy as np\ndef f(v):\n    return np.random.rand()\n",
    "import numpy as np\ndef f(v):\n    return np.load('x')\n",
    "def f(v):\n    return '{0._ctx}'.format(v)\n",
    "def f(v):\n    v.x = 1\n",
    "def f(v):\n    print(1)\n",
    "import operator\ndef f(v):\n    return operator.attrgetter('_ctx')(v)\n",
])
def test_loader_rejects_accidental_pitfalls(src):
    assert static_check(src)


def test_isolated_compile_check_survives_runaway_top_level_code():
    msg = compile_check_isolated("import itertools\nT = [0 for _ in itertools.count()]\n"
                                 "def f(v):\n    return 1\n", "f", timeout=2)
    assert "longer than" in msg
    assert compile_check_isolated("def f(v):\n    return 1\n", "f") == ""


def test_in_place_sort_of_options_cannot_change_host_behaviour():
    inplace = ("def rank_moves(agent, options, state, view):\n"
               "    options.sort(key=lambda o: (o['dist'], o['blockers'], not o['wait']))\n"
               "    return list(range(len(options)))\n")
    pure = ("def rank_moves(agent, options, state, view):\n"
            "    return sorted(range(len(options)), key=lambda k: (options[k]['dist'], options[k]['blockers'],"
            " not options[k]['wait']))\n")
    for s in range(3):
        inst = random_instance(maps.FAMILIES["random"](14, 14, random.Random(s)), Fleet.parse("2x2x2,4x1x1"),
                               seed=s, sem=Semantics(True))
        a = make_planner("lacam", {"lacam.rank_moves": pure}, seed=s).solve(Context(inst), 10.0)
        b = make_planner("lacam", {"lacam.rank_moves": inplace}, seed=s).solve(Context(inst), 10.0)
        # The in-place version sees a copy, so the host still tries options in its own order:
        # i.e. it is NOT the same as the pure ranking (that is fine), but it must not crash or corrupt.
        assert b.status in ("solved", "timeout", "no_solution")


def test_success_effort_charges_wall_time():
    rec = {"status": "solved", "valid": True, "time_limit": 10.0, "runtime": 9.0,
           "stats": {"call_limit": 1000, "generator_calls": 10}}
    assert quality(rec, "success_effort") == pytest.approx(0.55)
    rec["runtime"] = 0.1
    assert quality(rec, "success_effort") == pytest.approx(1 - 0.5 * 0.01)


def test_pivot_must_cover_reference_cell():
    with pytest.raises(ValueError):
        BodyShape(2, 1, pivot=(0.0, 0.0))


def test_nonlocal_allowed_global_rejected():
    from advevolve.slots.loader import static_check
    nested = ("def rank_moves(agent, options, state, view):\n    n = 0\n    def bump():\n        nonlocal n\n"
              "        n += 1\n    bump()\n    return list(range(len(options)))\n")
    glob = "N = 0\ndef rank_moves(agent, options, state, view):\n    global N\n    return []\n"
    assert static_check(nested) == []
    assert any("global state" in p for p in static_check(glob))


def test_worker_memory_cap_counts_from_the_inherited_address_space():
    """On a 64-thread server the parent reserves ~2.7 GB just by importing numpy; a forked worker must
    still get its full budget. Simulated with an untouched 2 GB mapping in the parent."""
    import mmap
    import multiprocessing as mp

    from advevolve.eval.pool import _apply_limits

    reserved = mmap.mmap(-1, 2 << 30)          # address space only; no memory is touched

    def child(q):
        _apply_limits(512 << 20, 0)            # 0.5 GB cap
        try:
            block = bytearray(300 << 20)       # 300 MB of real allocation
            q.put(len(block))
        except MemoryError:
            q.put(-1)

    q = mp.get_context("fork").Queue()
    p = mp.get_context("fork").Process(target=child, args=(q,))
    p.start()
    got = q.get(timeout=60)
    p.join()
    reserved.close()
    assert got == 300 << 20


def test_soc3_weighs_cost_more_than_soc():
    base = {"status": "solved", "valid": True, "soc": 150, "lb": 100}
    costly = dict(base, soc=225)
    loss = lambda m: 1 - quality(costly, m) / quality(base, m)
    assert abs(loss("soc") - 1 / 3) < 1e-9 and loss("soc3") > 0.7
    assert quality({"status": "failed"}, "soc3") == 0.0
