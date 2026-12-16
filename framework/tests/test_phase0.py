"""Phase 0 of recipe v1 (plan_table_v1.md): turnable masks, the well-formed generator, pivots in the fleet syntax, the
setting registry, the map suite, the pivot in the agent view and the generated setting text in the prompt."""
import random

import numpy as np
import pytest

from advevolve.adversary import map_suite, maps
from advevolve.adversary.feasibility import one_heading_reach, proven_stuck_pair, reach, turnable_mask
from advevolve.adversary.placement import Fleet
from advevolve.adversary.tasks import LargeAgentTaskSpace
from advevolve.core.cspace import Context, CSpace
from advevolve.core.instance import Semantics
from advevolve.designer import prompts
from advevolve.settings import SETTINGS
from advevolve.slots.api import World

WAREHOUSE = maps.warehouse(20, 20, aisle=3)


@pytest.mark.parametrize("motion", ["forward_backward_rotate", "forward_rotate"])
def test_turnable_mask_matches_brute_force(motion):
    rng = random.Random(0)
    for e in Fleet.parse("1x2x2,1x3x2,1x1x1", motion).entries:
        sp = CSpace(WAREHOUSE, e.kind, Semantics(True))
        m = turnable_mask(sp)
        valid = [int(p) for p in np.flatnonzero(sp.valid.reshape(-1))]
        for p in rng.sample(valid, 60):
            assert m[p] == (len({sp.pose(q)[2] for q in reach(sp, p)}) == 4)


@pytest.mark.parametrize("motion", ["forward_backward_rotate", "forward_rotate"])
def test_well_formed_sets_have_no_rail_bound_agent(motion):
    sp = LargeAgentTaskSpace(WAREHOUSE, Fleet.parse("4x2x2,2x3x2,8x1x1", motion), Semantics(True), well_formed=True)
    rng = np.random.default_rng(3)
    placed = 0
    for _ in range(40):
        inst = sp.decode(rng.uniform(0, 1, sp.genotype_size))
        if inst is None:
            continue
        placed += 1
        ctx = Context(inst)
        R1 = one_heading_reach(ctx)
        assert not R1 and proven_stuck_pair(ctx, R1) is None
    assert placed == 40 and sp.rejected == 0


def test_default_decoder_unchanged():
    """well_formed defaults to False, so old specs decode exactly as before."""
    fleet = Fleet.parse("4x2x2,2x3x2,8x1x1", "forward_backward_rotate")
    a = LargeAgentTaskSpace(WAREHOUSE, fleet, Semantics(True))
    b = LargeAgentTaskSpace(WAREHOUSE, fleet, Semantics(True), well_formed=False)
    g = np.random.default_rng(5).uniform(0, 1, a.genotype_size)
    assert a.decode(g).to_dict() == b.decode(g).to_dict()


def test_fleet_pivot_syntax():
    f = Fleet.parse("2x2x2@rear,1x3x2@1:1,3x1x1@rear", "forward_backward_rotate")
    assert f.entries[0].kind.shape._pivot == (0.5, 0.5)
    assert f.entries[1].kind.shape._pivot == (1.0, 1.0)
    assert f.entries[2].kind.shape.pivot is None             # a 1x1 body turns about its centre
    assert Fleet.parse("2x2x2", "translate4").entries[0].pivot is None


def test_settings_registry():
    for s in SETTINGS.values():
        f = Fleet.parse(s.fleet(40), s.motion)
        assert f.n_agents == 40
        assert "Motion" in s.description()
    assert SETTINGS["H"].held_out and "@rear" in SETTINGS["H"].fleet(14)
    assert all(not s.held_out for k, s in SETTINGS.items() if k != "H")
    inst = SETTINGS["S2"].task_space(WAREHOUSE, 14).decode(np.random.default_rng(0).uniform(0, 1, 56))
    assert inst is not None and inst.n_agents == 14


def test_map_suite_is_deterministic_and_holds_out_types():
    assert np.array_equal(map_suite.grid("rooms", 1), map_suite.grid("rooms", 1))
    assert not np.array_equal(map_suite.grid("blocks", 1), map_suite.grid("blocks", 2))
    for s in SETTINGS.values():
        for t in s.held_out_maps:
            assert t not in map_suite.types_for("train", s.held_out_maps) and t in map_suite.types_for("test", s.held_out_maps)
    assert "rooms" in SETTINGS["S2"].held_out_maps and "warehouse-tight" not in SETTINGS["S2"].held_out_maps
    assert "warehouse-tight" in SETTINGS["S1"].held_out_maps


def test_view_exposes_pivot():
    inst = SETTINGS["H"].task_space(WAREHOUSE, 14).decode(np.random.default_rng(1).uniform(0, 1, 56))
    w = World(Context(inst))
    pivots = {(a["length"], a["width"]): a["pivot"] for a in w.agents}
    assert pivots[(2, 2)] == (0.5, 0.5) and pivots[(1, 1)] == (0.5, 0.5)


def test_prompt_uses_generated_setting_text():
    text = SETTINGS["S3"].description()
    assert text in prompts.problem_text(text)
    assert prompts.problem_text("") == prompts.PROBLEM


def test_soc3p_partial_credit_only_breaks_ties():
    from advevolve.eval.evaluator import PARTIAL, quality, solved_q
    unsolved = {"status": "failed", "valid": False, "n_agents": 100, "stats": {"at_goal": 90}}
    solved_bad = {"status": "solved", "valid": True, "soc": 100 * 50, "lb": 50}      # SoC/LB = 100
    assert quality(unsolved, "soc3") == 0.0
    assert 0 < quality(unsolved, "soc3p") <= PARTIAL and not solved_q(quality(unsolved, "soc3p"))
    assert solved_q(quality(solved_bad, "soc3p"))
    assert 60 * quality(unsolved, "soc3p") < quality(solved_bad, "soc3p")         # a pool of partial credit < one solve
    assert quality(solved_bad, "soc3p") == quality(solved_bad, "soc3")


def test_extension_rule_stops_only_without_recent_improvement():
    from advevolve.coevo.loop import CoEvolution, CoevoConfig
    co = CoEvolution.__new__(CoEvolution)
    co.cfg = CoevoConfig(rounds=20, min_rounds=10, patience=3)
    rise = [0.1 * k for k in range(10)]
    co.history = [{"champion_heldout": v} for v in rise]
    assert not co._stop_early()                                  # still rising at round 10: extend
    co.history = [{"champion_heldout": v} for v in rise[:6] + [0.5] * 4]
    assert co._stop_early()                                      # flat for the last 3 rounds: stop
    co.history = co.history[:9]
    assert not co._stop_early()                                  # before min_rounds: never stop
    co.cfg = CoevoConfig(rounds=20)
    co.history = [{"champion_heldout": 0.5}] * 12
    assert not co._stop_early()                                  # rule off by default


def test_suite_task_space_is_balanced():
    import collections
    from advevolve.adversary.map_suite import SuiteTaskSpace
    sp = SuiteTaskSpace(SETTINGS["S1"], 20, "train", types=["warehouse", "rooms", "empty"])
    rng = np.random.default_rng(0)
    seen = collections.Counter()
    while sum(seen.values()) < 18:
        if sp.decode(rng.uniform(0, 1, sp.genotype_size)) is not None:
            seen[sp.last[:2]] += 1
    assert len(seen) == 9 and set(seen.values()) == {2}          # 3 types x 3 structures, twice each


def test_coverage_density_sizes_fleets_per_map():
    from advevolve.adversary.map_suite import SuiteTaskSpace, grid
    st = SETTINGS["S1"]
    sp = SuiteTaskSpace(st, 0, "train", ["warehouse", "empty"], ["random"], coverage=0.3)
    for (t, s), n in sp.agents.items():
        assert n == st.agents_for(0.3, int((~grid(t, s)).sum()))
    assert sp.agents["empty", 1] > sp.agents["warehouse", 1]
    assert sp.genotype_size == 4 * max(sp.agents.values())
