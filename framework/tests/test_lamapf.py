import random

import pytest

from advevolve.adversary import maps
from advevolve.adversary.placement import Fleet, random_instance
from advevolve.core.cspace import Context
from advevolve.core.geometry import footprint, rotation_sweep
from advevolve.core.instance import Semantics
from advevolve.core.plan import validate
from advevolve.planners import make_planner
from advevolve.planners.lamapf import _DEFAULT, _table, goal_headings

needs_driver = pytest.mark.skipif(not _DEFAULT.exists(), reason="LA-MAPF driver not built (scripts/build_lamapf.sh)")


def test_turn_tables_carry_our_exact_sweep():
    kind = Fleet.parse("1x1x1", "forward_rotate").entries[0].kind
    text = _table(kind, sweep=True)
    steps = {tuple(map(int, ln.split()[1:5])): ln.split()[5:] for ln in text.splitlines() if ln.startswith("step ")}
    for h in range(4):
        for turn in (1, -1):
            cells = steps[(h, 0, 0, (h + turn) % 4)]
            got = {(int(cells[1 + 2 * k]), int(cells[2 + 2 * k])) for k in range(int(cells[0]))}
            assert got == set(rotation_sweep(kind.shape, h, turn)) | set(footprint(kind.shape, h))
            assert {(1, 0), (-1, 0), (0, 1), (0, -1)} <= got   # what upstream's own block sweep misses
    assert not any(k[1:3] == (-1, 0) or k[1:3] == (1, 0) for k in steps if k[0] == 1)  # forward only


@needs_driver
@pytest.mark.parametrize("motion", ["translate4", "forward_rotate", "forward_backward_rotate"])
@pytest.mark.parametrize("solver", ["lacam", "cbs"])
def test_lamapf_plans_pass_our_validator(motion, solver):
    solved = 0
    for s in range(3):
        for following in (False, True):
            inst = random_instance(maps.empty(12, 12), Fleet.parse("1x2x2,1x3x1,3x1x1", motion), seed=s,
                                   sem=Semantics(following=following))
            if inst is None:
                continue
            res = make_planner("lamapf", params={"solver": solver}, seed=s).solve(Context(inst), time_limit=5.0)
            if res.plan is not None:
                rep = validate(inst, res.plan)
                assert rep.valid, rep.errors
                solved += 1
    # LA-LaCAM is weak with forward-only motion (upstream behaviour: identical with upstream's own block
    # agents where the models coincide), so this test is about validity, not coverage.
    assert solved >= (4 if solver == "cbs" else 1)


def test_goal_headings_are_reachable_and_disjoint():
    inst = random_instance(maps.FAMILIES["empty"](12, 12, random.Random(0)), Fleet.parse("3x3x1,2x1x1", "forward_rotate"),
                           seed=0, sem=Semantics(following=False))
    ctx = Context(inst)
    hs = goal_headings(ctx)
    cells = set()
    for a, h in zip(inst.agents, hs):
        assert a.goal[2] is None or a.goal[2] == h
        c = {(a.goal[0] + dx, a.goal[1] + dy) for dx, dy in footprint(a.kind.shape, h)}
        assert not c & cells
        cells |= c


@needs_driver
def test_table_agents_match_upstream_block_agents_where_models_coincide():
    """1x1 agents, forward_rotate, no rotation sweep, no following: our tables and upstream's own
    BlockAgent_2D describe the same moves, so the solvers must return the same plans."""
    import subprocess
    import tempfile
    from pathlib import Path

    from advevolve.core.plan import Plan
    from advevolve.planners.lamapf import _binary

    o = [0, 2, 1, 3]   # our heading <-> upstream orient
    for solver in ("lacam", "cbs"):
        for s in range(3):
            inst = random_instance(maps.empty(10, 10), Fleet.parse("6x1x1", "forward_rotate"), seed=s,
                                   sem=Semantics(following=False, rotation_sweep=False))
            goals = goal_headings(Context(inst))
            head = ["advevolve-lamapf 1", f"grid {inst.width} {inst.height}",
                    *["".join("@" if c else "." for c in row) for row in inst.grid],
                    f"solver {solver}", "time_limit 5", "seed 0", "threads 1", "kinds 1"]
            table = head + ["kind 0", _table(inst.agents[0].kind, False), f"agents {inst.n_agents}"] + [
                f"0 {a.start[0]} {a.start[1]} {a.start[2]} {a.goal[0]} {a.goal[1]} {g}"
                for a, g in zip(inst.agents, goals)]
            native = head + ["kind 0 block -0.4 -0.4 0.4 0.4", f"agents {inst.n_agents}"] + [
                f"0 {a.start[0]} {a.start[1]} {o[a.start[2]]} {a.goal[0]} {a.goal[1]} {o[g]}"
                for a, g in zip(inst.agents, goals)]
            plans = []
            with tempfile.TemporaryDirectory() as d:
                for text, remap in ((table, False), (native, True)):
                    f = Path(d) / "i.txt"
                    f.write_text("\n".join(text) + "\n")
                    out = subprocess.run([str(_binary()), str(f)], capture_output=True, text=True, timeout=60).stdout
                    paths = []
                    for ln in out.splitlines():
                        if ln.startswith("path "):
                            v = [int(x) for x in ln.split()[1:]]
                            paths.append([(v[2 + 3 * k], v[3 + 3 * k], o[v[4 + 3 * k]] if remap else v[4 + 3 * k])
                                          for k in range(v[1])])
                    plans.append(Plan(paths).trimmed().paths if paths else None)
            assert plans[0] == plans[1]
            if plans[0] is not None:
                assert validate(inst, Plan(plans[0])).valid


def test_goal_headings_backtrack_when_greedy_would_overlap():
    # Greedy (nearest heading per agent, in order) puts the 3x1 agent's vertical goal over a 1x1 goal.
    inst = random_instance(maps.empty(12, 12), Fleet.parse("2x2x2,1x3x1,3x1x1", "forward_backward_rotate"), seed=3,
                           sem=Semantics(following=False))
    hs = goal_headings(Context(inst))
    cells = set()
    for a, h in zip(inst.agents, hs):
        c = {(a.goal[0] + dx, a.goal[1] + dy) for dx, dy in footprint(a.kind.shape, h)}
        assert not c & cells
        cells |= c
