"""The `pp_pibt.replan` slot (plan_table_v1.md, 3c): the default reproduces the planner as it was, partial replans
(keep=True) give valid plans, and bad outputs fall back to the default."""
import numpy as np

from advevolve.adversary import map_suite
from advevolve.core.cspace import Context
from advevolve.core.plan import validate
from advevolve.planners import make_planner
from advevolve.planners.pp_pibt import REPLAN
from advevolve.settings import SETTINGS

# The default's decision, written differently so the slot runs as compiled slot code rather than as the default.
SAME_AS_DEFAULT = '''
def replan(view, state):
    t = state["time"]
    due = state["unplanned"] and t - state["last_plan"] >= state["retry"]
    return {"order": list(state["order"]), "keep": False} if (t == 0 or state["off_plan"] or due) else None
'''
PARTIAL = '''
def replan(view, state):
    t = state["time"]
    if t == 0:
        return {"order": list(state["order"]), "keep": False}
    todo = list(state["off_plan"]) + [i for i in state["unplanned"] if t - state["last_plan"] >= state["retry"]]
    return {"order": todo, "keep": True} if todo else None
'''
BAD = '''
def replan(view, state):
    return {"order": [0, 0], "keep": True}
'''

def instances(setting, map_type, n, k=3):
    sp = SETTINGS[setting].task_space(map_suite.grid(map_type, 1), n)
    rng = np.random.default_rng(4)
    out = []
    while len(out) < k:
        inst = sp.decode(rng.uniform(0, 1, sp.genotype_size))
        if inst is not None:
            out.append(inst)
    return out

def run(inst, src=None, limit=60.0):
    pl = make_planner("pp_pibt", sources={"pp_pibt.replan": src} if src else None, params={"first_share": 0.0}, seed=0)
    return pl, pl.solve(Context(inst), limit)

def test_slot_code_with_the_default_rule_gives_identical_plans():
    for inst in instances("S2", "warehouse", 20) + instances("S1", "rooms", 60):
        _, a = run(inst)
        pl, b = run(inst, SAME_AS_DEFAULT)
        assert not pl.slots["pp_pibt.replan"].is_default
        assert a.status == b.status and a.stats.get("replans") == b.stats.get("replans")
        assert (a.plan is None and b.plan is None) or a.plan.paths == b.plan.paths

def test_partial_replans_give_valid_plans():
    for inst in instances("S2", "warehouse", 26):
        pl, r = run(inst, PARTIAL)
        rt = pl.slots["pp_pibt.replan"]
        assert rt.exceptions == 0 and rt.violations == 0
        if r.plan is not None:
            assert validate(inst, r.plan).valid

def test_bad_output_falls_back_to_the_default():
    inst = instances("S2", "warehouse", 14, k=1)[0]
    _, a = run(inst)
    pl, b = run(inst, BAD)
    assert pl.slots["pp_pibt.replan"].violations > 0
    assert a.status == b.status and ((a.plan is None and b.plan is None) or a.plan.paths == b.plan.paths)

def test_spec_is_registered():
    assert REPLAN.family == "pp_pibt" and "keep" in REPLAN.contract
