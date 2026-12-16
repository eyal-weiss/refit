"""The worker pool runs every job in a fresh process (found <date>: in the LaCAM S2 test, memory held over from
earlier jobs in a long-lived worker made later jobs fail with "memory" under the cap, depending on job order)."""
from dataclasses import dataclass

import pytest

from advevolve.eval import pool as P

HELD = []          # memory a job leaves behind in its process (as a cache or the allocator would)

@dataclass(frozen=True)
class FakeJob:
    mb: int
    time_limit: float = 30.0

def _hog(job):
    try:
        HELD.append(bytearray(job.mb << 20))
        return {"status": "ok"}
    except MemoryError:
        return {"status": "memory"}

@pytest.fixture
def hog(monkeypatch):
    monkeypatch.setattr(P, "run_job", _hog)     # the forked workers inherit the patch

def test_memory_does_not_carry_over_between_jobs(hog):
    # One worker, a 1 GB cap, three jobs of 600 MB each: together they exceed the cap, one at a time they do not.
    with P.WorkerPool(n_workers=1, mem_limit_gb=1.0, niceness=0) as pool:
        recs = pool.map([FakeJob(600), FakeJob(600), FakeJob(600)])
    assert [r["status"] for r in recs] == ["ok", "ok", "ok"]

def test_a_single_job_over_the_cap_still_fails(hog):
    with P.WorkerPool(n_workers=1, mem_limit_gb=0.5, niceness=0) as pool:
        recs = pool.map([FakeJob(900), FakeJob(100)])
    assert [r["status"] for r in recs] == ["memory", "ok"]
