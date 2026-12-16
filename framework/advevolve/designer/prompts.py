"""Prompts for the designer's variation operators.

The system prompt is the same for every call in a run (so it caches): the
problem, the host planner, the slot contract and the view API. The user prompt
carries the parents, their measured behaviour, and the instances they fail on,
rendered as text, plus the operator's instruction:

  improve   rewrite one parent to fix its observed failures (EoH "M1")
  combine   merge the ideas of two parents (EoH "E2")
  explore   a new idea, different from the parents shown (EoH "E1")
  simplify  shorter equivalent of a strong parent (keeps rules readable)
  sample    no feedback: a version of the start program, written without scores, failures or other programs (the
            same-budget independent-sampling baseline, docs/plan_after_v1.md)
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence

from ..slots.spec import SlotSpec

HOSTS = {
    "pp": "Prioritized planning: agents are planned one by one with space-time A*, avoiding the paths of earlier "
          "agents. If an agent finds no path, it is moved to the front of the order and planning restarts, up to "
          "an attempt budget; solving with fewer attempts scores higher.",
    "pibt": "PIBT for large agents: every timestep, agents choose their next pose in priority order and may "
            "push lower-priority agents out of the way (recursively, for every agent in the way).",
    "lacam": "LaCAM for large agents: a complete search over joint configurations whose successor generator is "
             "the large-agent PIBT step. Better generator rules mean fewer search nodes and better solutions; "
             "completeness holds whatever the rules do.",
    "lns": "Anytime LNS: start from a solution (prioritized planning), repeatedly remove a neighbourhood of agents "
           "and replan them in random order with space-time A* against everyone else; keep the new solution if its "
           "sum of costs is no larger. A fixed number of iterations; the score is lower bound / final sum of costs.",
    "pp_pibt": "Online prioritized planning executed by PIBT pushing: agents are planned one by one with space-time A* "
               "against the plans of earlier agents (with order restarts), and every timestep PIBT moves them, planned "
               "agents first, each preferring its planned next pose and pushing agents in its way. Your function "
               "decides when to replan, which agents, and in what order; replanning everyone is slow at high "
               "density.",
}

PROBLEM = """\
Multi-agent path finding with LARGE agents. Agents are rectangles of different sizes (length x width cells)
on a 4-connected grid with obstacles. Each step an agent waits or takes one action of its motion model:
  translate4: move one cell along +x, +y, -x or -y (the heading never changes);
  forward_rotate / forward_backward_rotate: move along its heading, or turn 90 degrees about its pivot
  (a turn occupies every cell the body sweeps).
Two agents may never overlap; they may not swap through each other; a turning agent's sweep may not touch
cells another agent occupies during that step. Goal: every agent at its goal, minimising the sum of the
times at which agents reach their goals for good. Failures are timeouts or deadlocks."""

OPERATORS = {
    "improve": "Write an improved version of Parent 1 that fixes the failures shown, keeping what works.",
    "combine": "Write a new version that combines the strongest ideas of the parents into one rule.",
    "explore": "Write a version based on a substantially different idea from all parents shown.",
    "simplify": "Write a shorter, clearer version of Parent 1 that keeps its behaviour on the cases shown.",
    "sample": "Write an improved version of this program for the problem above, so that it solves as many instances as "
              "possible.",
}


def memory_rule(spec: SlotSpec, memory: bool = True) -> str:
    """The prompt's rule on state kept between calls (protocol §7: memory vs no memory)."""
    if not memory:
        return ("- Keep no state between calls: the module level may hold only imports, functions (no decorators, "
                "immutable default values)\n  and immutable constants (numbers, strings, tuples, frozensets). "
                "Deterministic given its inputs.")
    order = (" In LaCAM the calls follow the search, which backtracks between configurations, not time order."
             if spec.family == "lacam" else "")
    return ("- You may keep state between calls in module-level containers (e.g. a dict of visit counts or cached "
            "tables), mutated in place\n  (rebinding them would need `global`, which is not allowed). The program is loaded afresh for every planner run (one task set), so such state lasts "
            f"for that run only.{order}\n  Apart from such state, be deterministic given the inputs.")


def _toolbox_doc() -> str:
    from ..slots.toolbox import TOOLBOX_DOC
    return TOOLBOX_DOC


def problem_text(setting_text: str = "") -> str:
    """The problem paragraph: the generic one (PROBLEM), or one built around a setting's generated description
    (advevolve/settings.py, Setting.description), so a new setting needs no hand-written prompt text."""
    if not setting_text:
        return PROBLEM
    return ("Multi-agent path finding with LARGE agents: rectangles of different sizes on a 4-connected grid with "
            "obstacles.\n" + setting_text + "\nTwo agents may never overlap or swap through each other, and a turning "
            "agent's sweep may not touch cells another agent occupies during that step. Goal: every agent at its goal, "
            "minimising the sum of the times at which agents reach their goals for good. Failures are timeouts or "
            "deadlocks.")


def system_prompt(spec: SlotSpec, memory: bool = True, toolbox: bool = False, setting_text: str = "") -> str:
    return f"""You design components of multi-agent path finding planners. You write one Python function at a time.

## Problem
{problem_text(setting_text)}

## Host planner ({spec.family})
{HOSTS.get(spec.family, spec.family)}
Guarantee the host keeps for ANY code you write: {spec.guarantee}

## The function you write: `{spec.function}`
Signature: `{spec.signature}`
Contract: {spec.contract}
If the function raises or breaks the contract, the host silently uses the baseline instead (so errors only cost
performance). It is called many times per run, so keep it fast (no expensive loops over the whole map per call).

{spec.api_doc}
{_toolbox_doc() if toolbox else ""}
## Rules for the code
- Define exactly one top-level function named `{spec.function}` (helpers may be nested inside it or defined above it).
- Allowed imports: math, random, heapq, itertools, functools, collections, bisect, statistics, operator, numpy.
- For randomness create `rng = random.Random(<seed derived from the inputs>)`; the global `random.*` functions
  and numpy's global RNG are not allowed (results must be reproducible).
- No file, network or OS access, no print, no `global` statements (nested helpers may use `nonlocal`),
  no assigning to attributes of any object,
  no attributes starting with an underscore, no str.format (use f-strings).
- The documented attributes and keys always exist; there is no need for getattr/hasattr or try/except around them.
{memory_rule(spec, memory)}

## Answer format
First, at most five sentences on the idea and why it should help on the failures shown. Then exactly one
```python code block with the complete program."""


def user_prompt(operator: str, parents: Sequence[dict], failures: Sequence[str], pool_note: str = "",
                rejections: Sequence[str] = ()) -> str:
    parts: List[str] = []
    for k, p in enumerate(parents, 1):
        parts.append(f"## Parent {k} (fitness {p['fitness']:.3f}; solved {p['solved']}/{p['n']} instances; "
                     f"mean quality {p['quality']:.3f}; slot errors {p.get('errors', 0)})\n"
                     f"```python\n{p['source'].strip()}\n```")
        if p.get("idea"):
            parts.append(f"Idea stated by its author: {p['idea']}")
    if failures:
        parts.append("## Instances where Parent 1 does worst\n" + "\n\n".join(failures))
    if pool_note:
        parts.append(pool_note)
    if rejections:
        parts.append("## Recently rejected programs (avoid these mistakes)\n" + "\n".join(f"- {r}" for r in rejections))
    parts.append(f"## Task\n{OPERATORS[operator]}")
    return "\n\n".join(parts)


def user_prompt_sample(start_source: str) -> str:
    """The no-feedback request: only the start program and the instruction (no scores, failures or other programs)."""
    return (f"## The start program (the host's built-in version)\n```python\n{start_source.strip()}\n```\n\n"
            f"## Task\n{OPERATORS['sample']}")


_CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract(text: str) -> Optional[str]:
    """The last python code block of a response, or None."""
    blocks = _CODE.findall(text or "")
    return blocks[-1].strip() + "\n" if blocks else None


def extract_idea(text: str) -> str:
    head = (text or "").split("```")[0].strip()
    return " ".join(head.split())[:600]
