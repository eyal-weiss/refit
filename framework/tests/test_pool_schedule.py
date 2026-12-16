"""Pool schedules (docs/plan_next_experiments.md, E1): the hard share per round and the pool's composition."""
import pytest

from advevolve.coevo.loop import Schedule, ScheduledPool


def shares(name, probe, solved, rounds=12):
    s = Schedule(name, rounds=rounds)
    return [s.share(r, probe[:r], solved[:r]) for r in range(rounds)], s


def test_fixed_schedules():
    flat = [0.5] * 12
    assert shares("random", flat, flat)[0] == [0.0] * 12
    assert shares("early", flat, flat)[0] == [0.0] + [0.5] * 11
    assert shares("ramp", flat, flat)[0] == pytest.approx([r / 11 for r in range(12)])


def test_switch_waits_for_convergence_then_stays():
    rising = [0.1 * k for k in range(12)]
    h, s = shares("switch", rising, rising)
    assert h[:8] == [0.0] * 8 and h[8:] == [0.5] * 4 and s.switched_at == 8         # no plateau: switch at round 8
    plateau = [0.10, 0.20, 0.30, 0.305, 0.31, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50]
    h, s = shares("switch", plateau, plateau)
    # round 3's probe (0.305) does not beat max(rounds 0-2) + 0.01 = 0.31: converged after round 3, hard from round 4
    assert s.switched_at == 4 and h[:4] == [0.0] * 4 and h[4:] == [0.5] * 8


def test_adaptive_follows_the_probe_solve_rate():
    solved = [0.2, 0.5, 0.725, 0.95, 1.0, 0.6] + [0.6] * 6
    h, _ = shares("adaptive", solved, solved)
    assert h[:7] == pytest.approx([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 0.2222], abs=1e-3)


def test_pool_composition():
    pool = ScheduledPool([f"s{i}" for i in range(60)], cap=60)
    pool.compose(0.0, 0)
    assert sorted(pool.current()) == sorted(pool.seeds)
    pool.add("random", 0, [f"r0-{i}" for i in range(6)])
    pool.add("hard", 0, [f"h0-{i}" for i in range(30)])
    pool.compose(0.5, 1)
    cur = pool.current()
    assert len(cur) == 60 and sum(i.startswith("h") for i in cur) == 30
    assert all(f"r0-{i}" in cur for i in range(6))                                 # newest random round in full
    pool.compose(1.0, 2)                                                            # limited by supply: 30 hard
    assert pool.n_hard == 30 and len(pool.current()) == 60
    pool.add("hard", 1, [f"h1-{i}" for i in range(40)] + ["h0-0", "s1"])            # known ids are dropped
    assert pool.hard_count() == 70
    pool.compose(1.0, 3)
    cur = pool.current()
    assert len(cur) == 60 and all(i.startswith("h") for i in cur) and all(f"h1-{i}" in cur for i in range(40))
    assert pool.current() == cur                                                    # deterministic within a round


def test_bank_schedule_and_source(tmp_path):
    import json
    from advevolve.adversary import maps
    from advevolve.adversary.bank import HardBankAdversary
    from advevolve.adversary.placement import Fleet, random_instance
    from advevolve.core.instance import Semantics
    from advevolve.eval.evaluator import Evaluator
    s = Schedule("bank", rounds=10)
    assert [s.share(r, [], []) for r in range(3)] == [0.5, 0.5, 0.5]                # hard from round 0
    grid = maps.warehouse(16, 16, aisle=3)
    insts = [random_instance(grid, Fleet.parse("2x2x2,3x1x1", "translate4"), seed=k, sem=Semantics(True)).to_dict()
             for k in range(10)]
    (tmp_path / "bank.json").write_text(json.dumps(insts))
    ev = Evaluator(tmp_path / "store", n_workers=1)
    adv = HardBankAdversary(ev, tmp_path / "bank.json", per_round=2, first=4, seed=1)
    adv.run([]); a = [e.iid for e in adv.elites()]
    adv.run([]); b = [e.iid for e in adv.elites()]
    assert len(a) == 4 and len(b) == 2 and not set(a) & set(b) and adv.summary()["bank_left"] == 4
    ev.close()
