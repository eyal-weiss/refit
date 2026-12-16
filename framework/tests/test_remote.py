"""RemotePool over the "local" transport: same protocol as SSH, server as a subprocess."""
import random

from advevolve.adversary import maps
from advevolve.adversary.placement import Fleet, random_instance
from advevolve.core.instance import Semantics
from advevolve.eval.candidate import Candidate
from advevolve.eval.evaluator import Evaluator
import pytest

from advevolve.eval.remote import RemoteError, RemoteHost, RemotePool


def _instances(ev, n=4):
    ids = []
    for s in range(n):
        inst = random_instance(maps.FAMILIES["random"](14, 14, random.Random(s)), Fleet.parse("2x2x2,3x1x1"),
                               seed=s, sem=Semantics(True))
        ids.append(ev.add_instance(inst))
    return ids


def test_remote_pool_matches_local_pool(tmp_path):
    cands = [Candidate.make("pp"), Candidate.make("lacam", params={"max_generator_calls": 2000})]
    local = Evaluator(tmp_path / "a", n_workers=2, time_limit=5.0)
    ids = _instances(local)
    a = local.evaluate(cands, ids)
    local.close()
    pool = RemotePool([RemoteHost("local", workers=2)], log_dir=tmp_path / "logs")
    remote = Evaluator(tmp_path / "b", time_limit=5.0, pool=pool)
    for i in ids:
        remote.instances.put(local.instances.get(i))
    b = remote.evaluate(cands, ids)
    remote.close()
    for k in a:
        ra, rb = a[k][0], b[k][0]
        assert ra["key"] == rb["key"] and ra["status"] == rb["status"] and ra.get("soc") == rb.get("soc")


def test_remote_pool_moves_jobs_off_a_dead_host(tmp_path):
    ev = Evaluator(tmp_path / "s", n_workers=1, time_limit=5.0)
    ids = _instances(ev, 4)
    ev.pool.close()
    pool = RemotePool([RemoteHost("local#1", workers=1), RemoteHost("local#2", workers=1)], log_dir=tmp_path / "l")
    pool.start()
    assert len(pool.conns) == 2
    pool.conns["local#1"].proc.kill()      # one host dies before the batch is sent
    ev.pool = pool
    recs = ev.evaluate([Candidate.make("pp")], ids)
    assert all(rs[0]["status"] in ("solved", "timeout", "failed") for rs in recs.values())
    assert list(pool.conns) == ["local#2"]  # the dead host was dropped, its jobs ran on the other
    ev.close()


def test_remote_pool_reconnects_after_every_host_drops(tmp_path):
    ev = Evaluator(tmp_path / "s", n_workers=1, time_limit=5.0)
    ids = _instances(ev, 4)
    ev.pool.close()
    pool = RemotePool([RemoteHost("local", workers=1)], log_dir=tmp_path / "l", reconnect_wait=60, reconnect_delay=0.1)
    pool.start()
    pool.conns["local"].proc.kill()         # the only host drops, as when this machine sleeps
    ev.pool = pool
    recs = ev.evaluate([Candidate.make("pp")], ids)
    assert all(rs[0]["status"] in ("solved", "timeout", "failed") for rs in recs.values())
    assert list(pool.conns) == ["local"]    # a fresh server took over the unfinished jobs
    ev.close()


def test_remote_pool_retries_until_a_host_answers(tmp_path, monkeypatch):
    pool = RemotePool([RemoteHost("local", workers=1)], log_dir=tmp_path / "l", reconnect_wait=30, reconnect_delay=0.05)
    real, tries = pool.start, []

    def flaky():
        tries.append(1)
        if len(tries) < 3:
            raise RemoteError("unreachable")
        return real()

    monkeypatch.setattr(pool, "start", flaky)
    pool._start_or_wait()
    assert len(tries) == 3 and list(pool.conns) == ["local"]
    pool.close()


def test_remote_pool_gives_up_after_the_reconnect_window(tmp_path, monkeypatch):
    pool = RemotePool([RemoteHost("local", workers=1)], log_dir=tmp_path / "l", reconnect_wait=0.5, reconnect_delay=0.1)
    tries = []

    def down():
        tries.append(1)
        raise RemoteError("down")

    monkeypatch.setattr(pool, "start", down)
    with pytest.raises(RemoteError):
        pool._start_or_wait()
    assert len(tries) >= 3
