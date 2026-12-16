#!/usr/bin/env python3
"""Run the LA-MAPF driver with the memory cap on resident memory instead of address space. scripts/run_spec.py sets ADVEVOLVE_LAMAPF to this script, so advevolve/planners/lamapf.py calls it
in place of the driver with the same arguments.

Why: the worker pool caps each job's address space (3 GB, RLIMIT_AS). The multithreaded C++ driver reserves far more
address space than it uses, so under that cap it crashed within 0.4 s at 63 MB resident ("Resource temporarily
unavailable" or bad_alloc) whatever it needed. Here the driver gets an unlimited address space and is stopped when its
resident memory exceeds the same cap (ADVEVOLVE_MEM_GB, default 3); it reports "memory: ..." on stderr and exits 137,
which the planner records as a failed run with that reason. The driver dies with this wrapper (PR_SET_PDEATHSIG), so the
planner's timeout, which kills the wrapper, also stops the driver.
"""
import ctypes
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

REAL = os.environ.get("ADVEVOLVE_LAMAPF_REAL") or str(Path(__file__).resolve().parents[1] / "native/lamapf/build/lamapf_driver")
CAP = float(os.environ.get("ADVEVOLVE_MEM_GB", "3")) * (1 << 30)


def _child() -> None:
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (hard, hard))          # lift the address-space cap for the driver only
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)             # PR_SET_PDEATHSIG: die when this wrapper dies


def rss_bytes(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def main() -> int:
    p = subprocess.Popen([REAL, *sys.argv[1:]], preexec_fn=_child)    # stdout and stderr pass through
    while p.poll() is None:
        if rss_bytes(p.pid) > CAP:
            p.kill()
            p.wait()
            sys.stderr.write(f"memory: resident memory over {CAP / (1 << 30):g} GB; driver stopped\n")
            return 137
        time.sleep(0.05)
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
