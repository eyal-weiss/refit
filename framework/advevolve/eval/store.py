"""Persistent stores: content-addressed instances and a results table.

The results table is the central data structure of the system. Every run of
(candidate program, instance, seed, time limit) is stored once. Both loops read
from it: the designer's fitness is an aggregate over a row restricted to the
current map pool, the adversary's objective is a column score against the
current champions, and the failure atlas is an analysis of the whole matrix.
When the pool changes, only the missing cells are computed.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from ..core.instance import Instance

_INSTANCE_ID = re.compile(r"[0-9a-f]{16}")


def check_instance_id(iid) -> str:
    """An instance id is the 16-hex-digit digest of the instance (Instance.digest). Ids also arrive from run records
    and over the evaluation protocol, and they name files, so anything else is refused."""
    if not isinstance(iid, str) or not _INSTANCE_ID.fullmatch(iid):
        raise ValueError(f"not an instance id: {str(iid)[:40]!r}")
    return iid


class InstanceStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, inst: Instance) -> str:
        iid = inst.digest()
        p = self.path(iid)
        if not p.exists():
            inst.save(p)
        return iid

    def path(self, iid: str) -> Path:
        return self.root / f"{check_instance_id(iid)}.json"

    def get(self, iid: str) -> Instance:
        return Instance.load(self.path(iid))

    def __contains__(self, iid: str) -> bool:
        return self.path(iid).exists()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  key TEXT PRIMARY KEY,
  program TEXT NOT NULL,
  family TEXT NOT NULL,
  instance TEXT NOT NULL,
  seed INTEGER NOT NULL,
  time_limit REAL NOT NULL,
  status TEXT NOT NULL,
  valid INTEGER,
  soc INTEGER,
  makespan INTEGER,
  lb INTEGER,
  runtime REAL,
  record TEXT NOT NULL,
  created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_program ON runs(program);
CREATE INDEX IF NOT EXISTS runs_instance ON runs(instance);
CREATE TABLE IF NOT EXISTS programs (
  program TEXT PRIMARY KEY,
  family TEXT NOT NULL,
  payload TEXT NOT NULL,
  created REAL NOT NULL
);
"""


class ResultStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.executescript(_SCHEMA)
        self._db.commit()

    def get_many(self, keys: Iterable[str]) -> Dict[str, dict]:
        keys = list(keys)
        out: Dict[str, dict] = {}
        with self._lock:
            for k in range(0, len(keys), 500):
                chunk = keys[k:k + 500]
                q = f"SELECT key, record FROM runs WHERE key IN ({','.join('?' * len(chunk))})"
                for key, rec in self._db.execute(q, chunk):
                    out[key] = json.loads(rec)
        return out

    def put_many(self, records: List[dict]) -> None:
        now = time.time()
        rows = [(r["key"], r["program"], r["family"], r["instance"], r["seed"], r["time_limit"],
                 r["status"], int(bool(r.get("valid"))), r.get("soc"), r.get("makespan"), r.get("lb"),
                 r.get("runtime"), json.dumps(r), now) for r in records]
        with self._lock:
            self._db.executemany("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
            self._db.commit()

    def put_program(self, program_key: str, family: str, payload: dict) -> None:
        with self._lock:
            self._db.execute("INSERT OR IGNORE INTO programs VALUES (?,?,?,?)",
                             (program_key, family, json.dumps(payload), time.time()))
            self._db.commit()

    def get_program(self, program_key: str) -> Optional[dict]:
        with self._lock:
            row = self._db.execute("SELECT payload FROM programs WHERE program = ?", (program_key,)).fetchone()
        return json.loads(row[0]) if row else None

    def runs_for_instance(self, iid: str) -> List[dict]:
        with self._lock:
            return [json.loads(r) for (r,) in self._db.execute("SELECT record FROM runs WHERE instance = ?", (iid,))]

    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
