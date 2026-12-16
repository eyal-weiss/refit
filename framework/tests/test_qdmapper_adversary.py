import json

from advevolve.adversary.qdmapper import QDMapperTaskAdversary
from advevolve.eval.candidate import Candidate
from advevolve.eval.evaluator import Evaluator


def test_round_config_targets_the_champion(tmp_path):
    fork = tmp_path / "fork"
    (fork / "config").mkdir(parents=True)
    (fork / "config" / "base.gin").write_text("Manager.max_evals = 1000\nWarehouseManager.task_planner = 'pp'\n"
                                              "WarehouseManager.task_metric = 'soc'\nWarehouseManager.task_workers = 6\n")
    ev = Evaluator(tmp_path / "store", n_workers=1, time_limit=2.5, metric="success_effort")
    adv = QDMapperTaskAdversary(ev, fork, "config/base.gin", tmp_path / "run", evals_per_round=40,
                                remote="host_a:32")
    src = {"lacam.rank_moves": "def rank_moves(agent, options, state, view):\n    return list(range(len(options)))\n"}
    champ = Candidate.make("lacam", sources=src, params={"max_generator_calls": 500})
    rnd = tmp_path / "run" / "round_01"
    rnd.mkdir(parents=True)
    lines = adv._config(champ, rnd, 40).read_text().splitlines()
    assert "Manager.max_evals = 40" in lines and "Manager.max_evals = 1000" not in lines
    assert "WarehouseManager.task_planner = 'lacam'" in lines and "WarehouseManager.task_planner = 'pp'" not in lines
    assert "WarehouseManager.task_metric = 'success_effort'" in lines
    assert "WarehouseManager.task_time_limit = 2.5" in lines
    assert "WarehouseManager.task_remote = 'host_a:32'" in lines
    assert "WarehouseManager.task_workers = 6" in lines                 # untouched settings stay
    assert json.loads((rnd / "champion_sources.json").read_text()) == src
    ev.close()


class _StubEvaluator:
    metric, time_limit = "success_effort", 10.0

    def __init__(self, solved_at_scale):
        self.solved = solved_at_scale
        self.calls = []

    def scores(self, cands, iids, time_limit=None):
        self.calls.append((cands[0], list(iids), time_limit))
        return {cands[0].key: {i: (0.6 if i in self.solved else 0.0) for i in iids}}


def test_near_misses_rank_first_and_hopeless_tasks_stay_out_of_heldout(tmp_path):
    import numpy as np

    from advevolve.adversary.qdmapper import TaskElite

    fork = tmp_path / "fork"
    (fork / "config").mkdir(parents=True)
    (fork / "config" / "base.gin").write_text("Manager.max_evals = 10\n")
    ev = _StubEvaluator(solved_at_scale={"miss"})
    adv = QDMapperTaskAdversary(ev, fork, "config/base.gin", tmp_path / "run", near_miss_factor=4.0)
    found = [TaskElite("hopeless", 0.9, np.zeros(2), {"target_quality": 0.0}),
             TaskElite("miss", 0.5, np.zeros(2), {"target_quality": 0.0}),
             TaskElite("slow", 0.2, np.zeros(2), {"target_quality": 0.6}),
             TaskElite("easy", -0.1, np.zeros(2), {"target_quality": 1.0}),
             TaskElite("all_fail", 0.0, np.zeros(2), {"target_quality": 0.0})]
    adv._search = lambda *a, **k: found
    target = Candidate.make("lacam", params={"max_generator_calls": 500})
    ev.solved.add("all_fail")
    sets = adv.heldout(target, n=5, evals=10)
    assert sets == {"near_miss": ["miss", "all_fail"], "hard_solved": ["slow"]}
    big, checked, tl = ev.calls[0]
    assert big.params_dict()["max_generator_calls"] == 2000 and tl == 40.0
    assert checked == ["hopeless", "miss", "all_fail"]   # held-out: every failure, regret or not
    for e in found:
        e.detail.pop("near_miss", None)
    adv._mark_near_misses(target, found)                 # pool: only failures with positive regret
    assert ev.calls[-1][1] == ["hopeless", "miss"]
    adv.archive = found
    assert [e.iid for e in adv.elites(0.05)] == ["miss", "hopeless", "slow"]
