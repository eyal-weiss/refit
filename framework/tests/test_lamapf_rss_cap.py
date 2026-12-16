"""The LA-MAPF resident-memory cap wrapper, with a fake driver."""
import os
import resource
import subprocess
import sys
from pathlib import Path

WRAPPER = Path(__file__).resolve().parents[1] / "scripts" / "lamapf_rss_cap.py"

FAKE = """import mmap, sys, time
mode = sys.argv[1]
if mode == "ok":
    print("status solved"); sys.exit(0)
if mode == "reserve":                     # reserve 4 GB of address space, touch none of it
    m = mmap.mmap(-1, 4 << 30); print("status solved"); sys.exit(0)
if mode == "grow":                        # resident memory grows until stopped
    keep = []
    while True:
        keep.append(bytearray(50 << 20)); time.sleep(0.02)
"""


def _run(tmp_path, mode, mem_gb="3", as_cap_gb=None):
    fake = tmp_path / "driver.py"
    fake.write_text(FAKE)
    driver = tmp_path / "driver.sh"
    driver.write_text(f"#!/bin/sh\nexec {sys.executable} {fake} \"$@\"\n")
    driver.chmod(0o755)
    env = {**os.environ, "ADVEVOLVE_LAMAPF_REAL": str(driver), "ADVEVOLVE_MEM_GB": mem_gb}

    def cap():                            # as the worker pool does: a soft address-space cap, hard limit unchanged
        if as_cap_gb:
            _, hard = resource.getrlimit(resource.RLIMIT_AS)
            resource.setrlimit(resource.RLIMIT_AS, (int(as_cap_gb * (1 << 30)), hard))

    return subprocess.run([sys.executable, str(WRAPPER), mode], capture_output=True, text=True, env=env,
                          preexec_fn=cap, timeout=60)


def test_passes_output_and_exit_code_through(tmp_path):
    r = _run(tmp_path, "ok")
    assert r.returncode == 0 and r.stdout.strip() == "status solved"


def test_reserved_but_unused_address_space_is_allowed_under_the_pool_cap(tmp_path):
    r = _run(tmp_path, "reserve", as_cap_gb=1.0)
    assert r.returncode == 0 and "status solved" in r.stdout


def test_resident_memory_over_the_cap_stops_the_driver(tmp_path):
    r = _run(tmp_path, "grow", mem_gb="0.3")
    assert r.returncode == 137 and r.stderr.startswith("memory:")
