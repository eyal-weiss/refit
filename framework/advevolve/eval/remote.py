"""Run evaluation jobs on remote servers over SSH (the LLM designer stays on this machine).

``RemotePool`` has the same ``map(jobs)`` / ``close()`` interface as
:class:`advevolve.eval.pool.WorkerPool`, so ``Evaluator(..., pool=RemotePool(...))``
is the only change a script needs. On start, for each host it

1. copies this machine's ``framework/`` to the host with rsync (no credentials
   or git checkout needed on the shared server; code always matches);
2. starts ``python -m advevolve.eval.remote_server`` there over SSH;
3. checks the server's code hash against this machine's, so results computed by
   different code are never mixed.

Jobs are split across hosts in proportion to their worker counts, and records
stream back as jobs finish. If a host's connection drops, its unfinished jobs
move to the remaining hosts. If every host is gone (this machine slept or
changed networks), the pool retries every minute for up to ``reconnect_wait``
seconds (default 6 h, ``ADVEVOLVE_RECONNECT_S``), then goes on with the
unfinished jobs; jobs cut off mid-run are run again. SSH runs with ``BatchMode=yes``: it never waits
for a password or passphrase, so a missing key fails fast with a clear message
instead of hanging. Load the key once per login (``ssh-add``, or the desktop
keyring) and runs need no intervention.

Host spec strings: ``"host_a:32,host_b:32"`` (ssh name : workers). The name
``local`` (or ``local#1``, ``local#2``, ...) runs the server as a subprocess on this
machine (used by the tests).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .candidate import CODE_HASH
from .runner import Job

FRAMEWORK_DIR = Path(__file__).resolve().parents[2]
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=4"]
# Native builds are per host (scripts/build_*.sh); excluded files are also kept on the receiver.
RSYNC_EXCLUDES = [".venv", "runs", "__pycache__", ".pytest_cache", "*.pyc", "native/*/build"]


class RemoteError(RuntimeError):
    pass


@dataclass
class RemoteHost:
    name: str                                    # ssh host name from ~/.ssh/config, or "local"
    workers: int = 32
    remote_dir: str = "~/AdvEvolve"
    python: str = "~/miniforge3/envs/advevolve/bin/python"
    sync: bool = True

    @property
    def is_local(self) -> bool:
        return self.name == "local" or self.name.startswith("local#")

    @staticmethod
    def parse(spec: str) -> List["RemoteHost"]:
        hosts = []
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            name, _, w = part.partition(":")
            hosts.append(RemoteHost(name, int(w) if w else 32))
        return hosts

    def ssh(self, command: str) -> List[str]:
        return ["ssh", *SSH_OPTS, self.name, command]


def _hint(host: RemoteHost, stderr: str) -> str:
    tips = []
    s = stderr.lower()
    if "permission denied" in s or "publickey" in s:
        tips.append("the SSH key is not loaded or not installed: run `ssh-add` with your key once "
                    "per login, and check that the administrator installed the public key")
    if "host key verification failed" in s or "remote host identification has changed" in s:
        tips.append("the host key is not confirmed yet: run `ssh " + host.name + "` once interactively and "
                    "check the fingerprint (if it changed, ask the administrator before accepting it)")
    if "could not resolve" in s or "timed out" in s or "no route" in s:
        tips.append("the host is unreachable from this network")
    if "no such file" in s and "python" in s:
        tips.append("the server environment is missing on " + host.name + ": install Python and the dependencies there "
                    "(README.md, 'Running Refit')")
    return ("; ".join(tips) or "see the SSH error above") + "."


def sync_code(host: RemoteHost, framework_dir: Path = FRAMEWORK_DIR) -> None:
    """Copy this framework checkout to the host (rsync, deleting stale files)."""
    if host.is_local or not host.sync:
        return
    r = subprocess.run(host.ssh(f"mkdir -p {host.remote_dir}/framework"), capture_output=True, text=True,
                       timeout=60)
    if r.returncode != 0:
        raise RemoteError(f"{host.name}: cannot connect ({r.stderr.strip()[-300:]}); {_hint(host, r.stderr)}")
    cmd = ["rsync", "-az", "--delete", *sum((["--exclude", e] for e in RSYNC_EXCLUDES), []),
           "-e", "ssh " + " ".join(SSH_OPTS), f"{framework_dir}/", f"{host.name}:{host.remote_dir}/framework/"]
    # Runs started together from this machine sync one at a time per host: concurrent rsyncs into the same remote
    # directory clashed over temporary files.
    import fcntl
    lock_path = Path(tempfile.gettempdir()) / f"advevolve-sync-{host.name}.lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RemoteError(f"{host.name}: rsync failed ({r.stderr.strip()[-300:]})")


class _Conn:
    """One running evaluation server."""

    def __init__(self, host: RemoteHost, log_dir: Optional[Path], framework_dir: Path):
        self.host = host
        self.sent_instances = set()
        self.lock = threading.Lock()
        self.err_path = (log_dir / f"remote-{host.name}.log") if log_dir else None
        err = open(self.err_path, "a") if self.err_path else subprocess.DEVNULL
        if host.is_local:
            cmd = [sys.executable, "-m", "advevolve.eval.remote_server", "--workers", str(host.workers)]
            env = {**os.environ, "PYTHONPATH": str(framework_dir)}
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                         text=True, bufsize=1, cwd=framework_dir, env=env)
        else:
            remote = (f"cd {host.remote_dir}/framework && exec {host.python} -m advevolve.eval.remote_server "
                      f"--workers {host.workers}")
            self.proc = subprocess.Popen(host.ssh(remote), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=err, text=True, bufsize=1)
        line = self.proc.stdout.readline()
        if not line:
            tail = self.err_path.read_text()[-500:] if self.err_path and self.err_path.exists() else ""
            raise RemoteError(f"{host.name}: evaluation server did not start ({tail.strip()}); {_hint(host, tail)}")
        self.hello = json.loads(line)
        if self.hello.get("code_hash") != CODE_HASH:
            self.close()
            raise RemoteError(f"{host.name}: server code {self.hello.get('code_hash')} differs from local "
                              f"{CODE_HASH}; sync the code (RemoteHost.sync=True) or redeploy")

    def send(self, obj) -> None:
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def run_batch(self, batch: int, jobs: List[Job], indices: List[int], results: List[Optional[dict]],
                  on_result: Optional[Callable[[int, dict], None]]) -> None:
        instances = {}
        for j in jobs:
            if j.instance_id not in self.sent_instances:
                instances[j.instance_id] = json.loads(Path(j.instance_path).read_text())
        self.send({"type": "jobs", "batch": batch, "instances": instances,
                   "jobs": [{"candidate": j.candidate.to_dict(), "instance_id": j.instance_id, "seed": j.seed,
                             "time_limit": j.time_limit} for j in jobs]})
        self.sent_instances.update(instances)
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RemoteError(f"{self.host.name}: connection closed during a batch")
            msg = json.loads(line)
            if msg.get("type") == "result" and msg.get("batch") == batch:
                gi = indices[msg["index"]]
                results[gi] = msg["record"]
                if on_result:
                    on_result(gi, msg["record"])
            elif msg.get("type") == "done" and msg.get("batch") == batch:
                return
            elif msg.get("type") == "error":
                raise RemoteError(f"{self.host.name}: {msg.get('error')}")

    def close(self) -> None:
        try:
            self.send({"type": "bye"})
            self.proc.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


class RemotePool:
    def __init__(self, hosts: List[RemoteHost], log_dir=None, framework_dir: Path = FRAMEWORK_DIR,
                 reconnect_wait: Optional[float] = None, reconnect_delay: float = 60.0):
        if not hosts:
            raise ValueError("RemotePool needs at least one host")
        self.hosts = hosts
        self.log_dir = Path(log_dir) if log_dir else None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self.framework_dir = framework_dir
        self.conns: Dict[str, _Conn] = {}
        self._batch = 0
        self.reconnect_wait = (float(os.environ.get("ADVEVOLVE_RECONNECT_S", "21600")) if reconnect_wait is None
                               else reconnect_wait)
        self.reconnect_delay = reconnect_delay

    @property
    def n(self) -> int:
        return sum(c.hello.get("workers", c.host.workers) for c in self.conns.values()) or \
            sum(h.workers for h in self.hosts)

    def start(self) -> Dict[str, dict]:
        """Sync code and start servers on every host not yet connected. Returns each host's hello."""
        errors = []
        for h in self.hosts:
            if h.name in self.conns:
                continue
            try:
                sync_code(h, self.framework_dir)
                self.conns[h.name] = _Conn(h, self.log_dir, self.framework_dir)
            except (RemoteError, OSError, subprocess.TimeoutExpired) as e:
                errors.append(str(e))
        if not self.conns:
            raise RemoteError("no evaluation host is available: " + " | ".join(errors))
        for e in errors:
            print(f"[remote] warning: {e}", file=sys.stderr)
        return {name: c.hello for name, c in self.conns.items()}

    def _start_or_wait(self) -> None:
        """start(), retrying while no host is reachable, for up to reconnect_wait seconds (: a 45-min
        laptop suspend dropped every connection and six training runs failed with all hosts gone)."""
        deadline = time.time() + self.reconnect_wait
        while True:
            try:
                self.start()
                return
            except RemoteError as e:
                if time.time() + self.reconnect_delay > deadline:
                    raise
                print(f"[remote] no evaluation host reachable ({e}); retrying in {self.reconnect_delay:.0f} s",
                      file=sys.stderr)
                time.sleep(self.reconnect_delay)

    def _split(self, idx: List[int], conns: List[_Conn]) -> Dict[str, List[int]]:
        weights = [max(1, c.hello.get("workers", c.host.workers)) for c in conns]
        total = sum(weights)
        out, k = {}, 0
        for c, w in zip(conns, weights):
            take = round(len(idx) * w / total) if c is not conns[-1] else len(idx) - k
            out[c.host.name] = idx[k:k + take]
            k += take
        return out

    def map(self, jobs: List[Job], on_result: Optional[Callable[[int, dict], None]] = None) -> List[dict]:
        if not jobs:
            return []
        self._start_or_wait()
        results: List[Optional[dict]] = [None] * len(jobs)
        pending = list(range(len(jobs)))
        stalls = 0
        while pending:
            live = list(self.conns.values())
            if not live:
                self._start_or_wait()          # every host dropped: wait for one to come back, then go on
                live = list(self.conns.values())
            parts = self._split(pending, live)
            failed: List[str] = []

            def work(conn: _Conn, idx: List[int]) -> None:
                if not idx:
                    return
                self._batch += 1
                try:
                    conn.run_batch(self._batch, [jobs[i] for i in idx], idx, results, on_result)
                except (RemoteError, OSError, ValueError) as e:
                    print(f"[remote] {conn.host.name} failed: {e}; moving its jobs to other hosts",
                          file=sys.stderr)
                    failed.append(conn.host.name)

            threads = [threading.Thread(target=work, args=(c, parts[c.host.name])) for c in live]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            for name in failed:
                c = self.conns.pop(name, None)
                if c:
                    c.close()
            before = len(pending)
            pending = [i for i in range(len(jobs)) if results[i] is None]
            stalls = 0 if len(pending) < before else stalls + 1
            if stalls > 5:                     # hosts come back but every batch fails: not a dropped connection
                raise RemoteError("all evaluation hosts failed; unfinished jobs: %d" % len(pending))
        return results  # type: ignore[return-value]

    def close(self) -> None:
        for c in self.conns.values():
            c.close()
        self.conns = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
