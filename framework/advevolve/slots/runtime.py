"""Guarded calls into slot code."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from .loader import compile_slot, source_hash
from .spec import SlotSpec


class SlotRuntime:
    """A loaded slot program plus its default, with call accounting.

    ``call(*args, check=...)`` runs the program; if it raises, or ``check``
    rejects its output, the default implementation's output is used instead
    and the event is counted. Timeouts raised by the evaluation worker derive
    from BaseException and are not caught here.
    """

    def __init__(self, spec: SlotSpec, source: Optional[str] = None, memory: bool = True):
        self.spec = spec
        self.memory = memory        # False: the program may keep no state between calls (see loader)
        self.default_fn: Callable = compile_slot(spec.default_source, spec.function, memory)
        self.is_default = source is None or source.strip() == spec.default_source.strip()
        self.source = spec.default_source if self.is_default else source
        self.fn: Callable = self.default_fn if self.is_default else compile_slot(source, spec.function, memory)
        self.hash = source_hash(self.source)
        self.calls = 0
        self.exceptions = 0
        self.violations = 0
        self.first_error: Optional[str] = None

    def call(self, *args, check: Optional[Callable[[Any], bool]] = None):
        self.calls += 1
        try:
            out = self.fn(*args)
        except Exception as e:  # noqa: BLE001 - slot code may raise anything
            self.exceptions += 1
            if self.first_error is None:
                self.first_error = f"{type(e).__name__}: {e}"
            return self.default_fn(*args)
        if check is not None:
            try:
                ok = check(out)
            except Exception:  # noqa: BLE001
                ok = False
            if not ok:
                self.violations += 1
                if self.first_error is None:
                    self.first_error = f"contract violation: returned {str(out)[:200]}"
                return self.default_fn(*args)
        return out

    def stats(self) -> Dict[str, Any]:
        return {"slot": self.spec.name, "hash": self.hash, "default": self.is_default,
                "calls": self.calls, "exceptions": self.exceptions,
                "violations": self.violations, "first_error": self.first_error}


def make_runtimes(specs, sources: Optional[Dict[str, str]] = None, memory: bool = True) -> Dict[str, SlotRuntime]:
    sources = sources or {}
    unknown = set(sources) - {s.name for s in specs}
    if unknown:
        raise KeyError(f"sources given for slots this planner does not have: {sorted(unknown)}")
    return {s.name: SlotRuntime(s, sources.get(s.name), memory) for s in specs}
