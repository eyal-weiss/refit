"""A worker pool that can kill a single runaway job.

``concurrent.futures`` cannot stop one job, and LLM-written code can loop
forever or swallow exceptions. Each worker here is a process with a pipe; the
master watches deadlines (time limit + grace) and replaces a worker that runs
over, recording the job as ``killed``. Workers set a memory limit on start.

Every job runs in a fresh worker: the master replaces a worker after each job.
A long-lived worker's address space only grows (cached contexts, slot code's
caches, allocator fragmentation), so under the memory limit a job could fail
with ``memory`` because of what ran before it in the same process (found
<date> in the LaCAM S2 test). Forking costs about 2 ms; the job then
rebuilds its task context, before the planner's clock starts.

Shared-server etiquette (the lab servers have no scheduler): by default at most
``DEFAULT_MAX_WORKERS`` workers (never more than the CPU count minus 2), each
at ``nice`` 10 with a 3 GB memory limit on top of what the forked worker inherits.
Override with the environment variables ADVEVOLVE_WORKERS, ADVEVOLVE_NICE and
ADVEVOLVE_MEM_GB.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from multiprocessing.connection import wait
from typing import Callable, List, Optional

from .runner import Job, base_record, run_job

DEFAULT_MAX_WORKERS = 32


def default_workers() -> int:
    env = os.environ.get("ADVEVOLVE_WORKERS")
    if env:
        return max(1, int(env))
    return max(1, min((os.cpu_count() or 2) - 2, DEFAULT_MAX_WORKERS))


def _address_space_bytes() -> int:
    """This process's current virtual size (0 if unknown)."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError):
        return 0


def _apply_limits(mem_limit_bytes: int, niceness: int) -> None:
    try:
        import resource
        if mem_limit_bytes > 0:
            # The cap counts from what the fork inherited: a parent that imported numpy with many
            # threads (see advevolve/__init__.py) must not eat the worker's own budget.
            limit = _address_space_bytes() + mem_limit_bytes
            # Soft limit only: the hard limit stays where it was, so a native solver's wrapper can lift the cap for
            # its own child and cap resident memory instead.
            _, hard = resource.getrlimit(resource.RLIMIT_AS)
            resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    except Exception:  # noqa: BLE001 - not available everywhere
        pass
    try:
        if niceness > 0:
            os.nice(niceness)
    except OSError:
        pass


def _worker_main(conn, mem_limit_bytes: int, niceness: int) -> None:
    _apply_limits(mem_limit_bytes, niceness)
    while True:
        try:
            job = conn.recv()
        except EOFError:
            return
        if job is None:
            return
        conn.send(run_job(job))


class _Worker:
    def __init__(self, ctx, mem_limit_bytes: int, niceness: int):
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker_main, args=(child, mem_limit_bytes, niceness), daemon=True)
        self.proc.start()
        child.close()
        self.job: Optional[Job] = None
        self.index = -1
        self.deadline = 0.0


class WorkerPool:
    def __init__(self, n_workers: Optional[int] = None, grace: float = 5.0, mem_limit_gb: Optional[float] = None,
                 niceness: Optional[int] = None):
        self.n = n_workers or default_workers()
        self.grace = grace
        mem_gb = mem_limit_gb if mem_limit_gb is not None else float(os.environ.get("ADVEVOLVE_MEM_GB", "3"))
        self.mem = int(mem_gb * (1 << 30))
        self.niceness = niceness if niceness is not None else int(os.environ.get("ADVEVOLVE_NICE", "10"))
        self._ctx = mp.get_context("fork")
        self._workers: List[_Worker] = []

    def _spawn(self) -> _Worker:
        return _Worker(self._ctx, self.mem, self.niceness)

    def map(self, jobs: List[Job], on_result: Optional[Callable[[int, dict], None]] = None) -> List[dict]:
        if not jobs:
            return []
        while len(self._workers) < min(self.n, len(jobs)):
            self._workers.append(self._spawn())
        results: List[Optional[dict]] = [None] * len(jobs)
        nxt = 0
        done = 0

        def dispatch(w: _Worker) -> None:
            nonlocal nxt
            if nxt < len(jobs):
                w.job, w.index = jobs[nxt], nxt
                w.deadline = time.time() + jobs[nxt].time_limit + self.grace
                w.conn.send(jobs[nxt])
                nxt += 1

        for w in self._workers:
            dispatch(w)
        while done < len(jobs):
            busy = [w for w in self._workers if w.job is not None]
            ready = wait([w.conn for w in busy], timeout=0.5)
            for w in busy:
                if w.conn in ready:
                    try:
                        rec = w.conn.recv()
                    except EOFError:  # worker died (e.g. hard memory limit)
                        rec = {**base_record(w.job), "status": "died", "valid": False}
                    self._replace(w)     # a fresh process for the next job (module docstring)
                    results[w.index] = rec
                    done += 1
                    if on_result:
                        on_result(w.index, rec)
                    w.job = None
                    dispatch(w)
                elif time.time() > w.deadline:
                    rec = {**base_record(w.job), "status": "killed", "valid": False,
                           "runtime": w.job.time_limit + self.grace}
                    results[w.index] = rec
                    done += 1
                    if on_result:
                        on_result(w.index, rec)
                    self._replace(w)
                    dispatch(w)
        return results  # type: ignore[return-value]

    def _replace(self, w: _Worker) -> None:
        try:
            w.proc.kill()
            w.proc.join(timeout=1)
        except Exception:  # noqa: BLE001
            pass
        fresh = self._spawn()
        w.conn, w.proc, w.job = fresh.conn, fresh.proc, None

    def close(self) -> None:
        for w in self._workers:
            try:
                w.conn.send(None)
            except Exception:  # noqa: BLE001
                pass
        for w in self._workers:
            w.proc.join(timeout=1)
            if w.proc.is_alive():
                w.proc.kill()
        self._workers = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
