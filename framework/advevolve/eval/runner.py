"""Running one job: (candidate, instance, seed, time limit) -> a result record.

Runs inside a worker process. The record says what happened, never trusting
the planner: a returned plan counts only if the independent validator accepts
it. A "solved" status with an invalid plan is reported as ``host_bug`` (it
means a host planner, not slot code, broke its contract).
"""
from __future__ import annotations

import signal
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

from ..core.cspace import Context
from ..core.instance import Instance
from ..core.plan import validate
from ..planners import make_planner
from ..slots.loader import SlotCompileError
from .candidate import Candidate

_CTX_CACHE: "OrderedDict[str, Context]" = OrderedDict()
_CTX_CACHE_SIZE = 64


class JobTimeout(BaseException):
    """Raised by the alarm when slot code ignores the planner's time budget.

    Derives from BaseException so that ``except Exception`` in slot code does
    not swallow it (a bare ``except:`` still can; the pool's hard kill is the
    backstop).
    """


def _on_alarm(signum, frame):
    raise JobTimeout()


@dataclass(frozen=True)
class Job:
    candidate: Candidate
    instance_id: str
    instance_path: str
    seed: int
    time_limit: float

    @property
    def key(self) -> str:
        return f"{self.candidate.key}:{self.instance_id}:{self.seed}:{self.time_limit:g}"


def _context(iid: str, path: str) -> Context:
    ctx = _CTX_CACHE.get(iid)
    if ctx is None:
        ctx = Context(Instance.load(path))
        _CTX_CACHE[iid] = ctx
        if len(_CTX_CACHE) > _CTX_CACHE_SIZE:
            _CTX_CACHE.popitem(last=False)
    else:
        _CTX_CACHE.move_to_end(iid)
    return ctx


def base_record(job: Job) -> dict:
    c = job.candidate
    return {"key": job.key, "program": c.key, "family": c.family, "label": c.label,
            "instance": job.instance_id, "seed": job.seed, "time_limit": job.time_limit}


def run_job(job: Job) -> dict:
    rec = base_record(job)
    try:
        ctx = _context(job.instance_id, job.instance_path)
        rec["lb"] = ctx.lower_bound_soc()
        rec["n_agents"] = ctx.n
        try:
            planner = make_planner(job.candidate.family, job.candidate.sources_dict(),
                                   job.candidate.params_dict(), seed=job.seed)
        except SlotCompileError as e:
            rec.update(status="compile_error", valid=False, error=str(e)[:500])
            return rec
        use_alarm = hasattr(signal, "setitimer")
        if use_alarm:
            signal.signal(signal.SIGALRM, _on_alarm)
            signal.setitimer(signal.ITIMER_REAL, job.time_limit + 1.0)
        cpu0 = time.process_time()
        try:
            res = planner.solve(ctx, job.time_limit)
        except JobTimeout:
            rec.update(status="timeout", valid=False, runtime=job.time_limit + 1.0,
                       cpu_time=round(time.process_time() - cpu0, 4), error="slot code overran the time limit")
            return rec
        finally:
            if use_alarm:
                signal.setitimer(signal.ITIMER_REAL, 0)
        rec["runtime"] = round(res.runtime, 4)
        rec["cpu_time"] = round(time.process_time() - cpu0, 4)   # less sensitive to load on shared servers
        rec["slot_stats"] = res.stats.pop("slots", [])
        rec["stats"] = {k: v for k, v in res.stats.items() if k != "soc_trace"}
        if "soc_trace" in res.stats:
            rec["soc_trace"] = res.stats["soc_trace"][:200]
        if res.plan is not None:
            rep = validate(ctx.inst, res.plan)
            rec["valid"] = rep.valid
            if rep.valid:
                rec.update(status="solved", soc=rep.soc, makespan=rep.makespan, n_turns=rep.n_turns)
            else:
                rec.update(status="host_bug", error="; ".join(rep.errors[:3]))
        else:
            rec.update(status=res.status, valid=False)
    except MemoryError:
        rec.update(status="memory", valid=False)
    except Exception as e:  # noqa: BLE001 - record any crash
        rec.update(status="crash", valid=False, error=f"{type(e).__name__}: {e}",
                   trace=traceback.format_exc()[-2000:])
    return rec
