"""The designer: LLM-driven evolution of one slot of one planner family.

Each generation: pick an operator and parents, prompt the LLM with the slot
contract, the parents' code and measured behaviour, and renderings of the
instances the best parent fails on; extract the program; reject it if it does
not compile; evaluate survivors in a cascade (a few instances first, then the
whole pool); store everything.

Fitness is mean quality over the *current* pool. When the pool changes
(:meth:`Designer.set_pool`), every stored program is re-scored; the evaluator
only runs the (program, instance) pairs it has not seen.
"""
from __future__ import annotations

import json
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..eval.candidate import Candidate
from ..eval.evaluator import Evaluator, quality, solved_q
from ..slots.loader import compile_check_isolated, source_hash
from ..slots.spec import get_spec
from ..viz.ascii import legend, render
from . import prompts
from .llm import LLMClient, complete_with_retry


@dataclass
class Program:
    key: str
    source: str
    parents: List[str]
    operator: str
    generation: int
    idea: str = ""
    fitness: float = 0.0
    solved: int = 0
    n: int = 0
    errors: int = 0          # over the current pool (recomputed, never accumulated)
    calls: int = 0
    status: str = "ok"
    per_instance: Dict[str, float] = field(default_factory=dict)
    errors_by_instance: Dict[str, int] = field(default_factory=dict)
    calls_by_instance: Dict[str, int] = field(default_factory=dict)


class Designer:
    def __init__(self, family: str, slot: str, evaluator: Evaluator, llm: LLMClient, run_dir,
                 base_sources: Optional[Dict[str, str]] = None, params: Optional[Dict] = None,
                 n_parallel: int = 4, cascade: int = 3, seed: int = 0,
                 operator_weights: Optional[Dict[str, float]] = None,
                 seed_source: Optional[str] = None, seed_idea: str = "human-written baseline",
                 setting_text: str = "", feedback: bool = True):
        self.family = family
        self.spec = get_spec(slot)
        self.slot = slot
        self.ev = evaluator
        self.llm = llm
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.base_sources = dict(base_sources or {})
        self.params = dict(params or {})
        self.n_parallel = n_parallel
        self.cascade = cascade
        self.max_fallback_rate = 0.2
        self.rng = random.Random(seed)
        self.llm_max_wait = 19800.0  # seconds of retrying a failing LLM before the run stops (outlasts a usage-limit window)
        self.ops = operator_weights or {"improve": 0.5, "combine": 0.2, "explore": 0.2, "simplify": 0.1}
        # feedback = False: the independent-sampling baseline. Every request shows only the start program (no scores,
        # failures, rejections or other programs); scoring, champions and selection are unchanged.
        self.feedback = feedback
        if not feedback:
            self.ops = {"sample": 1.0}
        self.programs: Dict[str, Program] = {}
        self.pool: List[str] = []
        self.generation_index = 0
        # params["slot_memory"] = False: programs may keep no state between calls (prompt and loader agree).
        self.slot_memory = bool(self.params.get("slot_memory", True))
        # setting_text: the setting's generated description (advevolve/settings.py); empty = the generic problem text.
        self.system = prompts.system_prompt(self.spec, self.slot_memory, toolbox=bool(self.params.get("toolbox", False)),
                                            setting_text=setting_text)
        (self.run_dir / "system_prompt.txt").write_text(self.system)       # the exact prompt, for the record
        self.llm_calls = 0
        self.llm_seconds = 0.0
        # The seed program: the slot's default, or e.g. a champion transplanted from another setting.
        self.seed_key = self.add_program(seed_source or self.spec.default_source, [], "seed", idea=seed_idea).key

    # ---- candidates and scoring ---------------------------------------------
    def candidate(self, source: str, label: str = "") -> Candidate:
        return Candidate.make(self.family, {**self.base_sources, self.slot: source}, self.params,
                              label or f"{self.slot}:{source_hash(source)}")

    def add_program(self, source: str, parents: List[str], operator: str, idea: str = "") -> Program:
        cand = self.candidate(source)
        prog = Program(cand.key, source, parents, operator, self.generation_index, idea)
        self.programs[cand.key] = prog
        return prog

    def _score(self, progs: Sequence[Program], iids: Sequence[str]) -> None:
        if not progs or not iids:
            return
        cands = [self.candidate(p.source) for p in progs]
        recs = self.ev.evaluate(cands, iids)
        for p, c in zip(progs, cands):
            for iid in iids:
                rs = recs[(c.key, iid)]
                p.per_instance[iid] = statistics.fmean(quality(r, self.ev.metric) for r in rs)
                err = calls = 0
                for r in rs:
                    for st in r.get("slot_stats", []):
                        if st.get("slot") == self.slot:
                            err += st.get("exceptions", 0) + st.get("violations", 0)
                            calls += st.get("calls", 0)
                p.errors_by_instance[iid] = err
                p.calls_by_instance[iid] = calls
            self._refresh(p)
            if p.operator != "seed" and p.calls and p.errors > self.max_fallback_rate * p.calls:
                p.status = (f"rejected: host fell back to the baseline on {p.errors}/{p.calls} calls "
                            f"(exceptions or contract violations)")
            self._refresh(p)

    def _refresh(self, p: Program) -> None:
        vals = [p.per_instance[i] for i in self.pool if i in p.per_instance]
        p.errors = sum(p.errors_by_instance.get(i, 0) for i in self.pool)
        p.calls = sum(p.calls_by_instance.get(i, 0) for i in self.pool)
        p.n = len(vals)
        p.solved = sum(solved_q(v) for v in vals)
        p.fitness = statistics.fmean(vals) if vals else 0.0

    def set_pool(self, iids: Sequence[str]) -> None:
        self.pool = list(iids)
        live = [p for p in self.programs.values() if p.status == "ok"]
        self._score(live, self.pool)
        for p in live:
            self._refresh(p)
        self.save()

    # ---- selection and prompting --------------------------------------------
    def ranked(self) -> List[Program]:
        return sorted((p for p in self.programs.values() if p.status == "ok"), key=lambda p: -p.fitness)

    def best(self, k: int = 1) -> List[Candidate]:
        return [self.candidate(p.source, label=f"{self.slot}:{p.key[:6]}") for p in self.ranked()[:k]]

    def _tournament(self, k: int = 3) -> Program:
        live = self.ranked()
        pick = self.rng.sample(live, min(k, len(live)))
        return max(pick, key=lambda p: p.fitness)

    def _failures(self, p: Program, n: int = 2) -> List[str]:
        worst = sorted(self.pool, key=lambda i: p.per_instance.get(i, 0.0))[:n]
        out = []
        cand = self.candidate(p.source)
        for iid in worst:
            inst = self.ev.instances.get(iid)
            recs = self.ev.results.get_many([f"{cand.key}:{iid}:{s}:{self.ev.time_limit:g}" for s in self.ev.seeds])
            rec = next(iter(recs.values()), {})
            stats = {k: v for k, v in (rec.get("stats") or {}).items() if isinstance(v, (int, float, str))}
            out.append(f"### Instance {iid} ({inst.width}x{inst.height}, {inst.n_agents} agents): "
                       f"status={rec.get('status')}, quality={p.per_instance.get(iid, 0):.2f}, "
                       f"runtime={rec.get('runtime')}, stats={json.dumps(stats)[:300]}\n"
                       f"Upper case = start, lower case = goal, '@' = obstacle, '+' = goal overlapping something.\n"
                       f"```\n{render(inst)}\n```\n{legend(inst)}")
        return out

    def _prompt(self, op: str) -> (str, List[Program]):
        if op == "sample":
            seed = self.programs[self.seed_key]
            return prompts.user_prompt_sample(seed.source), [seed]
        p1 = self._tournament()
        parents = [p1]
        if op == "combine":
            others = [p for p in self.ranked() if p.key != p1.key]
            if others:
                parents.append(self.rng.choice(others[:5]))
        if op == "explore":
            parents = self.ranked()[:3]
        info = [{"fitness": p.fitness, "solved": p.solved, "n": p.n,
                 "quality": p.fitness, "errors": p.errors, "source": p.source, "idea": p.idea} for p in parents]
        rejected = [p.status for p in self.programs.values() if p.status.startswith("rejected")][-3:]
        user = prompts.user_prompt(op, info, self._failures(parents[0]) if op in ("improve", "simplify") else [],
                                   rejections=rejected)
        return user, parents

    # ---- one generation -------------------------------------------------------
    def generation(self, n_children: int) -> List[Program]:
        self.generation_index += 1
        ops = self.rng.choices(list(self.ops), weights=list(self.ops.values()), k=n_children)
        jobs = [self._prompt(op) + (op,) for op in ops]

        def ask(job):
            user, parents, op = job
            t0 = time.time()
            # Transient failures are retried with backoff; a lasting outage (LLMUnavailable) stops the run, so that
            # no round goes by without programs (see llm.complete_with_retry).
            comp, retries = complete_with_retry(self.llm, self.system, user, self.llm_max_wait)
            text, err = comp.text, None
            self._log({"t": time.time(), "gen": self.generation_index, "op": op,
                       "parents": [p.key for p in parents], "seconds": round(time.time() - t0, 2),
                       "model": getattr(comp, "model", None), "usage": getattr(comp, "usage", None),
                       "error": err, "retries": retries, "prompt": user, "response": text})
            return text, parents, op, time.time() - t0

        with ThreadPoolExecutor(self.n_parallel) as pool:
            answers = list(pool.map(ask, jobs))
        children: List[Program] = []
        for text, parents, op, secs in answers:
            self.llm_calls += 1
            self.llm_seconds += secs
            src = prompts.extract(text)
            if src is None:
                continue
            key = self.candidate(src).key
            if key in self.programs:
                continue
            prog = self.add_program(src, [p.key for p in parents], op, prompts.extract_idea(text))
            err = compile_check_isolated(src, self.spec.function, memory=self.slot_memory)
            if err:
                prog.status = f"rejected: {err[:200]}"
                continue
            children.append(prog)
        if children:
            head = self.pool[: self.cascade]
            self._score(children, head)
            survivors = []
            for c in children:
                if c.status != "ok":
                    continue
                parents = [self.programs[k] for k in c.parents if k in self.programs] or self.ranked()[:1]
                # solved_q, not "> 0": under soc3p an unsolved run carries a tiny partial-progress credit
                parent_solves = any(solved_q(p.per_instance.get(i, 0.0)) for p in parents for i in head)
                child_solves = any(solved_q(c.per_instance[i]) for i in head)
                if head and not child_solves and parent_solves:
                    c.status = "rejected: failed every cascade instance its parent solves"
                else:
                    survivors.append(c)
            self._score(survivors, self.pool)
        self.save()
        return children

    # ---- persistence ------------------------------------------------------------
    def _log(self, entry: dict) -> None:
        with open(self.run_dir / "llm_log.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")

    def save(self) -> None:
        data = {"family": self.family, "slot": self.slot, "generation": self.generation_index,
                "pool": self.pool, "llm_calls": self.llm_calls, "llm_seconds": round(self.llm_seconds, 1),
                "programs": [asdict(p) for p in self.programs.values()]}
        (self.run_dir / "designer.json").write_text(json.dumps(data, indent=1))
