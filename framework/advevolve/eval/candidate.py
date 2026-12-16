"""Candidates: a planner family plus the programs filling some of its slots."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ..slots.loader import source_hash

CODE_VERSION = "0.2"   # manual part; the hash below also changes whenever host code changes


def _code_hash() -> str:
    """Hash of every source file that can change a run's outcome (core, planners, slots, and the
    native drivers with their upstream patches and pinned build; not the binaries, built per host)."""
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha1()
    files = [f for sub in ("core", "planners", "slots") for f in sorted((root / sub).glob("*.py"))]
    native = root.parent / "native"
    files += sorted(f for f in native.rglob("*") if f.suffix in (".cpp", ".h", ".patch") and "build" not in f.parts)
    files += sorted((root.parent / "scripts").glob("build_*.sh"))
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:10]


CODE_HASH = _code_hash()


@dataclass(frozen=True)
class Candidate:
    family: str
    sources: Tuple[Tuple[str, str], ...] = ()          # sorted (slot name, source)
    params: Tuple[Tuple[str, Any], ...] = ()
    label: str = field(default="", compare=False)

    @staticmethod
    def make(family: str, sources: Optional[Dict[str, str]] = None,
             params: Optional[Dict[str, Any]] = None, label: str = "") -> "Candidate":
        # slot_memory=True is the default; drop it so the key matches a candidate that omits it.
        params = {k: v for k, v in (params or {}).items() if not (k == "slot_memory" and v is True)}
        return Candidate(family, tuple(sorted((sources or {}).items())),
                         tuple(sorted(params.items())), label)

    @property
    def key(self) -> str:
        payload = {"v": CODE_VERSION, "code": CODE_HASH, "family": self.family,
                   "slots": [(k, source_hash(v)) for k, v in self.sources],
                   "params": [list(p) for p in self.params]}
        return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    def sources_dict(self) -> Dict[str, str]:
        return dict(self.sources)

    def params_dict(self) -> Dict[str, Any]:
        return dict(self.params)

    def name(self) -> str:
        return self.label or f"{self.family}:{self.key[:6]}"

    def to_dict(self) -> dict:
        return {"family": self.family, "sources": self.sources_dict(), "params": self.params_dict(),
                "label": self.label, "key": self.key}

    @staticmethod
    def from_dict(d: dict) -> "Candidate":
        return Candidate.make(d["family"], d.get("sources"), d.get("params"), d.get("label", ""))
