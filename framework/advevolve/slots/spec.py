"""Typed slots: the only places where evolved code enters a planner.

A slot is a single Python function with a fixed name and signature, a contract
written for the LLM, a default (human-written) implementation, and a statement
of what the host planner guarantees whatever code fills the slot. The host
checks every output against the contract and falls back to the default on any
exception or violation, so a bad program costs performance, never validity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass(frozen=True)
class SlotSpec:
    name: str              # "<family>.<slot>", e.g. "lacam.rank_moves"
    family: str
    function: str          # name of the function the program must define
    signature: str         # shown to the LLM
    contract: str          # inputs, outputs, invariants; shown to the LLM
    default_source: str    # human-written baseline program
    guarantee: str         # what the host guarantees for ANY program in this slot
    api_doc: str = ""      # documentation of the view object passed to the slot


REGISTRY: Dict[str, SlotSpec] = {}


def register(spec: SlotSpec) -> SlotSpec:
    REGISTRY[spec.name] = spec
    return spec


def get_spec(name: str) -> SlotSpec:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown slot {name!r}; registered: {sorted(REGISTRY)}") from None


def slots_of(family: str) -> List[SlotSpec]:
    return [s for s in REGISTRY.values() if s.family == family]
