#!/usr/bin/env python
"""Run designer-vs-adversary co-evolution on one slot of one planner family.

Example (dry run with canned LLM answers; no API calls):
    python scripts/run_coevo.py --family lacam --slot lacam.rank_moves --llm scripted --rounds 2

With Claude (API credentials, or the Claude Code CLI logged in with a Claude plan):
    python scripts/run_coevo.py --llm anthropic:claude-opus-5-5 --rounds 5
    python scripts/run_coevo.py --llm claude-cli:claude-opus-5-5@high --rounds 5

With a local open-weight model behind vLLM:
    python scripts/run_coevo.py --llm "openai:Qwen/Qwen3-Coder-30B@http://localhost:8000/v1"
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

FRAMEWORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FRAMEWORK))

from advevolve.adversary import maps  # noqa: E402
from advevolve.adversary.adversary import Adversary, AdversaryConfig  # noqa: E402
from advevolve.adversary.placement import Fleet, random_instance  # noqa: E402
from advevolve.adversary.qdmapper import QDMapperTaskAdversary  # noqa: E402
from advevolve.adversary.bank import HardBankAdversary  # noqa: E402
from advevolve.adversary.random_tasks import RandomTaskAdversary  # noqa: E402
from advevolve.adversary.tasks import LargeAgentTaskSpace, MultiMapTaskSpace  # noqa: E402
from advevolve.coevo.loop import SCHEDULES, CoEvolution, CoevoConfig, Schedule  # noqa: E402
from advevolve.core.instance import Semantics  # noqa: E402
from advevolve.designer.evolve import Designer  # noqa: E402
from advevolve.designer.llm import ScriptedClient, make_client  # noqa: E402
from advevolve.eval.candidate import Candidate  # noqa: E402
from advevolve.eval.evaluator import Evaluator  # noqa: E402
from advevolve.eval.remote import RemoteHost, RemotePool  # noqa: E402

SCRIPTED_RANK_MOVES = [
    """Prefer moves that need no pushing; pushing chains are where deadlocks start.
```python
def rank_moves(agent, options, state, view):
    return sorted(range(len(options)),
                  key=lambda k: (options[k]["blockers"] > 0, options[k]["dist"], not options[k]["wait"]))
```""",
    """Large agents should not wait when a sideways step keeps their distance; small agents yield.
```python
def rank_moves(agent, options, state, view):
    big = view.agents[agent]["area"] >= 4
    def key(k):
        o = options[k]
        return (o["dist"], o["blockers"] if big else 2 * o["blockers"], (not o["wait"]) if not big else o["wait"])
    return sorted(range(len(options)), key=key)
```""",
    """Broken on purpose (syntax error) to exercise rejection.
```python
def rank_moves(agent, options, state, view)
    return []
```""",
    """Violates the contract (returns out-of-range indices) to exercise the host fallback.
```python
def rank_moves(agent, options, state, view):
    return [len(options) + 5]
```""",
    """Break symmetric deadlocks: when an agent has been stuck for long, prefer any move that changes its pose.
```python
def rank_moves(agent, options, state, view):
    stuck = state["elapsed"] > 2 * (state["dist"] + 1)
    def key(k):
        o = options[k]
        return (o["wait"] if stuck else 0, o["dist"], o["blockers"], not o["wait"])
    return sorted(range(len(options)), key=key)
```""",
]

SCRIPTED_PRIORITY_ORDER = [
    """Plan the agents with the longest trips first; large bodies break ties.
```python
def priority_order(view):
    return sorted(range(view.n_agents), key=lambda i: (-view.agents[i]["start_dist"], -view.agents[i]["area"], i))
```""",
    """Broken on purpose (not a permutation) to exercise the host fallback.
```python
def priority_order(view):
    return [0] * view.n_agents
```""",
]

SCRIPTED_SELECT_NEIGHBORHOOD = [
    """Random-walk-free variant: the most delayed agents, round robin.
```python
def select_neighborhood(view, solution, size, iteration):
    ranked = sorted(range(view.n_agents), key=lambda i: (-solution["delays"][i], i))
    k = max(1, min(size, view.n_agents))
    start = (iteration * k) % view.n_agents
    return [ranked[(start + j) % view.n_agents] for j in range(k)]
```""",
]

SCRIPTED = {"lacam.rank_moves": SCRIPTED_RANK_MOVES, "pibt.rank_moves": SCRIPTED_RANK_MOVES,
            "pp.priority_order": SCRIPTED_PRIORITY_ORDER, "lns.select_neighborhood": SCRIPTED_SELECT_NEIGHBORHOOD}


def build_instances(ev: Evaluator, fleet: Fleet, sem: Semantics, size: int, families, seeds, tag: str):
    ids = []
    for fam in families:
        for s in seeds:
            grid = maps.FAMILIES[fam](size, size, random.Random(s))
            inst = random_instance(grid, fleet, seed=s, sem=sem, name=f"{tag}-{fam}-{s}")
            if inst is not None:
                ids.append(ev.add_instance(inst))
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="lacam")
    ap.add_argument("--slot", default="lacam.rank_moves")
    ap.add_argument("--llm", default="scripted")
    ap.add_argument("--fleet", default="4x2x2,2x3x2,8x1x1")
    ap.add_argument("--motion", default="translate4")
    ap.add_argument("--no-following", action="store_true")
    ap.add_argument("--size", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--generations", type=int, default=1)
    ap.add_argument("--children", type=int, default=4)
    ap.add_argument("--adv-iterations", type=int, default=2)
    ap.add_argument("--adv-generator", default="direct")
    ap.add_argument("--time-limit", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--remote", default="", help='evaluate on lab servers, e.g. "host_a:32,host_b:32" '
                    '(LLM calls stay on this machine)')
    ap.add_argument("--metric", default="success_time", help="soc | success | success_time")
    ap.add_argument("--parallel-llm", type=int, default=4)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--seed-families", default="empty,random,rooms")
    ap.add_argument("--seeds-per-family", type=int, default=2)
    ap.add_argument("--heldout-families", default="warehouse,blocks,maze")
    ap.add_argument("--heldout-per-family", type=int, default=2)
    ap.add_argument("--pool-cap", type=int, default=40)
    ap.add_argument("--adversary", default="builtin", choices=["builtin", "qdmapper", "random"],
                    help="builtin: AdvEvolve's map adversary; qdmapper: the QD-MAPPER fork's task adversary; random: no "
                         "adversary, each round adds fresh random task sets from the same task config (control arm)")
    ap.add_argument("--qdmapper-dir", default=str(Path(__file__).resolve().parents[2] / "qd-mapper"))
    ap.add_argument("--qdmapper-config", default="config/tasks/smoke_advevolve_lacam_tasks.gin")
    ap.add_argument("--qdmapper-evals", type=int, default=60, help="task sets evaluated per adversary round")
    ap.add_argument("--pool-schedule", default=None, choices=SCHEDULES,
                    help="with --adversary qdmapper: the pool mixes random and hard task sets in a scheduled share "
                         "(coevo/loop.py Schedule; fixed pool size --pool-cap; fresh random sets every round)")
    ap.add_argument("--probe-sets", type=int, default=20, help="--pool-schedule: random probe task sets for convergence")
    ap.add_argument("--maps", default="", help="task mode: comma-separated layout JSONs (relative to framework/); random "
                                                "task sets are spread over them (a map distribution) instead of the "
                                                "config's single layout")
    ap.add_argument("--hard-bank", default="", help="with --pool-schedule bank: JSON of certified-hard task sets "
                                                    "(scripts/hard_bank.py) used instead of a live adversary")
    ap.add_argument("--random-pool-seed", type=int, default=20_000,
                    help="--adversary random: RNG seed of the task sets added each round (vary it across replicates)")
    ap.add_argument("--task-seeds", type=int, default=20, help="qdmapper mode: random task sets in the seed pool")
    ap.add_argument("--task-heldout", type=int, default=20, help="qdmapper mode: random held-out task sets")
    ap.add_argument("--task-heldout-hard", type=int, default=20,
                    help="qdmapper mode: up to this many held-out task sets of each hard kind, from an independent "
                         "fork search against the seed program: near misses (fails, but solves with 4x the "
                         "budget) and hard solves (more than half the effort budget); 0 = none")
    ap.add_argument("--task-heldout-hard-evals", type=int, default=120,
                    help="qdmapper mode: evaluations of that independent search")
    ap.add_argument("--seed-program", default="", help="start from this program (a .py file) instead of the slot "
                    "default, e.g. a champion from another setting; it is the run's baseline")
    ap.add_argument("--no-feedback", action="store_true",
                    help="independent sampling: every request shows only the start program (no scores or failures)")
    ap.add_argument("--params", default="{}", help='planner params as JSON, e.g. \'{"max_generator_calls": 20000}\'')
    ap.add_argument("--setting", default="", help="recipe v1: a setting from advevolve/settings.py (fleet, motion, rules, "
                    "well-formed tasks); task sets from the map suite's training split; the prompt gets the setting's text")
    ap.add_argument("--agents", type=int, default=0, help="--setting: fleet size")
    ap.add_argument("--coverage", type=float, default=0.0, help="--setting: density as coverage of free cells (fleet "
                    "size per map instance; replaces --agents)")
    ap.add_argument("--agents-by-type", default="", help='--setting: per-type fleet sizes as JSON, e.g. \'{"warehouse": 100}\' '
                    "(per-type target densities; replaces --agents)")
    ap.add_argument("--suite-types", default="", help="--setting: map types (comma-separated; default: the training split)")
    ap.add_argument("--structures", default="random,flow,swap", help="--setting: task structures in the pool")
    ap.add_argument("--allow-held-out", action="store_true", help="--setting: run a held-out setting (after the freeze)")
    ap.add_argument("--min-rounds", type=int, default=0, help="extension rule (D9): stop after this many rounds unless "
                    "the champion's held-out score rose within the last --patience rounds; --rounds is then the cap")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--no-memory", action="store_true",
                    help="programs may keep no state between calls (prompt and loader); default: per-run memory allowed")
    args = ap.parse_args()

    run_dir = Path(args.run_dir or f"runs/{time.strftime('%Y%m%d-%H%M%S')}-{args.slot}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=1))
    sem = Semantics(following=not args.no_following)
    fleet = Fleet.parse(args.fleet, args.motion)
    pool = RemotePool(RemoteHost.parse(args.remote), log_dir=run_dir / "remote") if args.remote else None
    if pool is not None:
        for name, hello in pool.start().items():
            print(f"[remote] {name}: {hello['workers']} workers on {hello['host']} ({hello['cpus']} CPUs, "
                  f"load {hello['load'][0]:.1f})", flush=True)
    ev = Evaluator(run_dir / "store", n_workers=args.workers, time_limit=args.time_limit, metric=args.metric,
                   pool=pool)
    setting = None
    if args.setting:
        from advevolve.adversary.map_suite import SuiteTaskSpace
        from advevolve.settings import SETTINGS
        setting = SETTINGS[args.setting]
        if setting.held_out and not args.allow_held_out:
            raise SystemExit(f"{args.setting} is held out: no runs before recipe v1 is frozen (plan §6)")
        if not (args.agents or args.coverage or args.agents_by_type):
            raise SystemExit("--setting needs --agents, --coverage or --agents-by-type")
        sem = setting.semantics()
        by_type = json.loads(args.agents_by_type) if args.agents_by_type else None
        space = SuiteTaskSpace(setting, args.agents, "train", [t for t in args.suite_types.split(",") if t] or list(by_type or []),
                               args.structures.split(","), coverage=args.coverage, agents_by_type=by_type)
        fleet = Fleet.parse(setting.fleet(next(iter(space.agents.values()))), setting.motion)
        size = f"coverage {args.coverage:g} ({min(space.agents.values())}-{max(space.agents.values())} agents per map)" \
            if args.coverage else f"agents per map type {by_type}" if by_type else f"{args.agents} agents"
        print(f"setting {setting.name} ({setting.title}), {size}; task sets over map types "
              f"{', '.join(space.types)} x structures {', '.join(space.structures)}", flush=True)
        rng = np.random.default_rng(0)

        def task_sets(n, tag):
            out = []
            while len(out) < n:
                inst = space.decode(rng.uniform(0, 1, space.genotype_size), name=f"{tag}-{len(out)}")
                if inst is not None:
                    out.append(ev.add_instance(inst))
            return out
        seeds, heldout = task_sets(args.task_seeds, "seed-task"), task_sets(args.task_heldout, "heldout-task")
        probe = task_sets(args.probe_sets, "probe-task") if args.pool_schedule else []
    elif args.adversary in ("qdmapper", "random"):
        # Fixed layout, fleet and motion come from the fork's task config, so both sides agree.
        cfg = (Path(args.qdmapper_dir) / args.qdmapper_config).read_text()
        get = lambda key: re.search(rf"^WarehouseManager\.{key} = '([^']*)'", cfg, re.M).group(1)
        layout = json.loads((Path(args.qdmapper_dir) / get("task_map_path")).read_text())["layout"]
        follow = re.search(r"^WarehouseManager\.task_following = (\w+)", cfg, re.M)
        sem = Semantics(following=(follow is None or follow.group(1) == "True"))
        fleet = Fleet.parse(get("task_fleet"), get("task_motion"))
        space = LargeAgentTaskSpace(np.array([[ch == "@" for ch in row] for row in layout]), fleet, sem)
        if args.maps:
            if args.adversary == "qdmapper" and not args.pool_schedule:
                raise SystemExit("--maps: the QD-MAPPER adversary searches one layout; use --adversary random")
            grids = [json.loads((FRAMEWORK / m).read_text())["layout"] for m in args.maps.split(",")]
            space = MultiMapTaskSpace([LargeAgentTaskSpace(np.array([[ch == "@" for ch in row] for row in g]), fleet, sem)
                                       for g in grids])
            print(f"task sets over {len(grids)} maps: {args.maps}", flush=True)
        rng = np.random.default_rng(0)

        def task_sets(n, tag):
            out = []
            while len(out) < n:
                inst = space.decode(rng.uniform(0, 1, space.genotype_size), name=f"{tag}-{len(out)}")
                if inst is not None:
                    out.append(ev.add_instance(inst))
            return out
        seeds, heldout = task_sets(args.task_seeds, "seed-task"), task_sets(args.task_heldout, "heldout-task")
        probe = task_sets(args.probe_sets, "probe-task") if args.pool_schedule else []
    else:
        seeds = build_instances(ev, fleet, sem, args.size, args.seed_families.split(","),
                                range(args.seeds_per_family), "seed")
        heldout = build_instances(ev, fleet, sem, args.size, args.heldout_families.split(","),
                                  range(1000, 1000 + args.heldout_per_family), "heldout")
    llm = ScriptedClient(SCRIPTED[args.slot]) if args.llm == "scripted" else make_client(args.llm)
    params = json.loads(args.params)
    if args.no_memory:
        params["slot_memory"] = False
    seed_src = Path(args.seed_program).read_text() if args.seed_program else None
    designer = Designer(args.family, args.slot, ev, llm, run_dir / "designer", n_parallel=args.parallel_llm,
                        params=params, seed_source=seed_src,
                        seed_idea=f"transplanted: {Path(args.seed_program).name}" if seed_src else "human-written baseline",
                        setting_text=setting.description() if setting else "", feedback=not args.no_feedback)
    reference = [Candidate.make("lacam", params=params if args.family == "lacam" else None, label="ref-lacam"),
                 Candidate.make("lns", label="ref-lns"), Candidate.make("pp", label="ref-pp")]
    if setting is not None:
        adv = RandomTaskAdversary(ev, space, per_round=CoevoConfig().max_new_per_round, seed=args.random_pool_seed)
    elif args.hard_bank:
        adv = HardBankAdversary(ev, args.hard_bank, per_round=CoevoConfig().max_new_per_round, first=args.pool_cap // 2,
                                seed=args.random_pool_seed)
    elif args.adversary == "random":
        adv = RandomTaskAdversary(ev, space, per_round=CoevoConfig().max_new_per_round, seed=args.random_pool_seed)
    elif args.adversary == "qdmapper":
        adv = QDMapperTaskAdversary(ev, args.qdmapper_dir, args.qdmapper_config, run_dir / "qdmapper",
                                    evals_per_round=args.qdmapper_evals, remote=args.remote or "")
    else:
        adv = Adversary(AdversaryConfig(height=args.size, width=args.size, fleet=fleet, semantics=sem,
                                        generator=args.adv_generator, time_limit=args.time_limit, batch=12),
                        ev, reference)
    extra_heldout = {}
    if args.adversary == "qdmapper" and args.task_heldout_hard:
        seed_prog = designer.candidate(designer.spec.default_source, label="seed-program")
        extra_heldout.update(adv.heldout(seed_prog, args.task_heldout_hard, args.task_heldout_hard_evals))
        print("hard held-out task sets: " + ", ".join(f"{k} {len(v)}" for k, v in extra_heldout.items()), flush=True)
    cfg = CoevoConfig(rounds=args.rounds, generations_per_round=args.generations,
                      children_per_generation=args.children, adversary_iterations=args.adv_iterations,
                      min_rounds=args.min_rounds, patience=args.patience)
    print(f"seed instances {len(seeds)}, held-out {len(heldout)}, run dir {run_dir}", flush=True)
    t0 = time.time()
    sched = None
    if args.pool_schedule:
        if args.adversary != "qdmapper" and not args.hard_bank and not (setting and args.pool_schedule == "random"):
            raise SystemExit("--pool-schedule needs --adversary qdmapper or --hard-bank (the source of hard task sets)")
        if (args.pool_schedule == "bank") != bool(args.hard_bank):
            raise SystemExit("--pool-schedule bank and --hard-bank go together")
        sched = Schedule(args.pool_schedule, rounds=args.rounds, latest=max(1, args.rounds - 4))   # >= 4 hard rounds
        print(f"pool schedule {args.pool_schedule}: pool {args.pool_cap}, probe {len(probe)} task sets", flush=True)
    CoEvolution(cfg, ev, designer, adv, seeds, heldout, run_dir, pool_cap=args.pool_cap,
                extra_heldout=extra_heldout, schedule=sched,
                random_source=RandomTaskAdversary(ev, space, per_round=6, seed=args.random_pool_seed) if sched else None,
                probe_iids=probe if sched else ()).run()
    print(f"done in {time.time() - t0:.0f}s; evaluations {ev.jobs_run}; results stored {ev.results.count()}")
    for p in designer.ranked()[:3]:
        print(f"  {p.key[:8]} fitness={p.fitness:.3f} solved={p.solved}/{p.n} op={p.operator} idea={p.idea[:90]!r}")
    rejected = [p for p in designer.programs.values() if p.status != "ok"]
    print(f"  rejected programs: {len(rejected)}", [p.status[:60] for p in rejected])
    ev.close()


if __name__ == "__main__":
    main()
