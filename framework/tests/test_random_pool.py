"""The random-pool control arm (--adversary random): same interface and pool additions as the task adversary."""
from advevolve.adversary import maps
from advevolve.adversary.placement import Fleet
from advevolve.adversary.random_tasks import RandomTaskAdversary
from advevolve.adversary.tasks import LargeAgentTaskSpace
from advevolve.coevo.loop import CoevoConfig
from advevolve.core.instance import Semantics
from advevolve.eval.evaluator import Evaluator


def space():
    grid = maps.warehouse(32, 32, shelf_len=6, shelf_depth=2, aisle=3, cross_aisle=3, margin=2)
    return LargeAgentTaskSpace(grid, Fleet.parse("4x2x2,2x3x2,8x1x1", "forward_backward_rotate"), Semantics(True))


def rounds(tmp_path, seed, n_rounds=3):
    ev = Evaluator(tmp_path / f"store-{seed}", n_workers=1)
    adv = RandomTaskAdversary(ev, space(), per_round=CoevoConfig().max_new_per_round, seed=seed)
    out = []
    for _ in range(n_rounds):
        adv.rescore([])
        s = adv.run([], 2)
        assert s["cells_filled"] == CoevoConfig().max_new_per_round
        ids = [e.iid for e in adv.elites(CoevoConfig().min_objective)]   # all pass the loop's threshold
        assert len(ids) == len(set(ids)) == CoevoConfig().max_new_per_round
        assert all(ev.instances.get(i).n_agents == 14 for i in ids)
        out.append(ids)
    ev.close()
    return out


def test_fresh_sets_every_round_and_replicates_differ(tmp_path):
    a = rounds(tmp_path, 20_001)
    assert len({i for r in a for i in r}) == sum(map(len, a))           # nothing repeats across rounds
    assert rounds(tmp_path, 20_001) == a                                # deterministic per seed
    b = rounds(tmp_path, 20_002)
    assert not {i for r in a for i in r} & {i for r in b for i in r}    # replicates draw different sets
