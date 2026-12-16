"""Evaluation server: runs on a lab server, driven over SSH by :class:`advevolve.eval.remote.RemotePool`.

Protocol: one JSON object per line.
  server -> client  {"type": "hello", code_hash, code_version, host, cpus, workers, load, mem_gb, python}
  client -> server  {"type": "jobs", "batch": b, "instances": {iid: <instance JSON>}, "jobs": [...]}
  server -> client  {"type": "result", "batch": b, "index": i, "record": {...}}   (as each job finishes)
  server -> client  {"type": "done", "batch": b}
  client -> server  {"type": "bye"}
The server keeps no results: the client stores them. Instances are cached on
disk by content hash, so each is sent once per host. Anything else written to
stdout (by planners or slot code, in this process or in forked workers) is
redirected to stderr, so it cannot corrupt the protocol.

    python -m advevolve.eval.remote_server --workers 32
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import uuid
from pathlib import Path

from .candidate import CODE_HASH, CODE_VERSION, Candidate
from .pool import WorkerPool, default_workers
from .runner import Job
from .store import check_instance_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=0, help="0 = the pool default (capped for shared servers)")
    ap.add_argument("--cache", default="~/.cache/advevolve/instances")
    args = ap.parse_args()

    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def send(obj) -> None:
        proto.write(json.dumps(obj) + "\n")
        proto.flush()

    cache = Path(os.path.expanduser(args.cache))
    cache.mkdir(parents=True, exist_ok=True)
    n = args.workers or default_workers()
    try:
        mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1 << 30)
    except (ValueError, OSError):
        mem_gb = None
    send({"type": "hello", "code_hash": CODE_HASH, "code_version": CODE_VERSION, "host": socket.gethostname(),
          "cpus": os.cpu_count(), "workers": n, "load": list(os.getloadavg()), "mem_gb": mem_gb,
          "python": sys.version.split()[0]})
    pool = WorkerPool(n)
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            msg = json.loads(line)
            if msg.get("type") == "bye":
                break
            if msg.get("type") != "jobs":
                send({"type": "error", "error": f"unknown message type {msg.get('type')!r}"})
                continue
            batch = msg["batch"]
            for iid, inst in msg.get("instances", {}).items():
                p = cache / f"{check_instance_id(iid)}.json"
                if not p.exists():
                    # Unique per process: several runs' servers on one host write the same instances at once
                    # (shared seed and probe sets); a shared tmp name let one rename the other's file away.
                    tmp = p.with_name(f"{p.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
                    tmp.write_text(json.dumps(inst))
                    os.replace(tmp, p)
            jobs = []
            for j in msg["jobs"]:
                cand = Candidate.from_dict(j["candidate"])
                if j["candidate"].get("key") and cand.key != j["candidate"]["key"]:
                    send({"type": "error", "batch": batch,
                          "error": "candidate key mismatch: client and server run different code"})
                    break
                jobs.append(Job(cand, j["instance_id"], str(cache / f"{check_instance_id(j['instance_id'])}.json"),
                                int(j["seed"]), float(j["time_limit"])))
            else:
                pool.map(jobs, lambda i, rec: send({"type": "result", "batch": batch, "index": i, "record": rec}))
                send({"type": "done", "batch": batch})
    except BrokenPipeError:
        pass
    finally:
        pool.close()


if __name__ == "__main__":
    main()
