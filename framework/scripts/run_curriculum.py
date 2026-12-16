#!/usr/bin/env python
"""Transfer-then-adapt: evolve a slot program through a sequence of settings, each stage starting from the
program the previous stage chose on validation (protocol, "Transfer-then-adapt curriculum").

    python scripts/run_curriculum.py --name A --start claude-pibt-generator-squares-long-mem1:5b050c2a \\
        --stage mixed_m1:config/tasks/advevolve_pibt_tasks_mixed_m1.gin:5 \\
        --stage model2fwd:config/tasks/advevolve_pibt_tasks_model2fwd.gin:5 \\
        --stage model2b:config/tasks/advevolve_pibt_tasks_model2b.gin:5 \\
        --frozen <frozen copy of the repo> --remote host_a:16

Per stage:
  1. scripts/run_coevo.py from the frozen copy (Claude designer, QD-MAPPER task adversary on the stage's config),
     with --seed-program = the previous stage's choice (the start program for stage 1);
  2. a selection spec (scripts/make_specs.py selection, PP as the only reference) runs detached on the stage's
     server (scripts/server_spec.sh): the run's programs on validation and test task sets;
  3. the validation rule (scripts/select_final.py) picks the program that seeds the next stage.
With --stage0 label:config:rounds, the curriculum first evolves stage 0 from the slot's built-in program (e.g. squares in
model 1) and starts from its validation choice, instead of --start. A finished stage is not rerun (resume). Progress:
runs/claude-curriculum-<name>.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

from advevolve.eval.compare import solved  # noqa: E402
from select_final import choose  # noqa: E402

PY = str(FW / ".venv" / "bin" / "python")
RUNS = FW / "runs"


def program(run: str, prefix: str) -> dict:
    des = json.loads((RUNS / run / "designer" / "designer.json").read_text())
    return next(p for p in des["programs"] if p["key"].startswith(prefix))


def rounds_done(run: str) -> int:
    p = RUNS / run / "coevo.json"
    return len(json.loads(p.read_text())["history"]) if p.exists() else 0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M')}] {msg}", flush=True)


def evolve(args, run: str, config: str, rounds: int, seed_file: Path) -> None:
    if rounds_done(run) >= rounds:
        log(f"{run}: already has {rounds} rounds, skipping evolution")
        return
    if (RUNS / run).exists():
        raise SystemExit(f"{run} exists but is incomplete: inspect or remove it")
    cmd = [PY, "scripts/run_coevo.py", "--family", args.family, "--slot", args.slot, "--llm", args.llm,
           "--rounds", str(rounds), "--children", "4", "--parallel-llm", "2", "--time-limit", "30",
           "--remote", args.remote, "--metric", args.metric, "--pool-cap", "60", "--adversary", "qdmapper",
           "--qdmapper-dir", str(FW.parent / "qd-mapper"), "--qdmapper-config", config, "--qdmapper-evals", "200",
           "--task-seeds", "30", "--task-heldout", "50", "--task-heldout-hard", "0", "--params", "{}",
           "--seed-program", str(seed_file), "--run-dir", str(RUNS / run)]
    log(f"{run}: evolving {rounds} rounds on {config}")
    with open(RUNS / f"{run}.log", "w") as out:
        rc = subprocess.run(cmd, cwd=Path(args.frozen) / "framework", stdout=out, stderr=subprocess.STDOUT).returncode
    if rc != 0 or rounds_done(run) < rounds:
        raise SystemExit(f"{run}: run_coevo failed (exit {rc}, {rounds_done(run)} rounds); see runs/{run}.log")


def select(args, run: str) -> dict:
    host, workers = args.remote.split(":")
    name = f"sel-{run}"
    res_path = RUNS / "exp" / name / "results.json"
    if not res_path.exists():
        spec = FW / "experiments" / f"{name}.json"
        subprocess.run([PY, "scripts/make_specs.py", "selection", "--name", name, "--runs", run, "--sel-refs", "pp",
                        "--out", str(spec)], cwd=FW, check=True)
        subprocess.run(["scripts/server_spec.sh", "launch", host, str(spec), workers], cwd=FW, check=True)
        log(f"{run}: selection spec running on {host}")
        while True:
            time.sleep(60)
            st = subprocess.run(["scripts/server_spec.sh", "status", host, name], cwd=FW, capture_output=True, text=True).stdout
            if st.startswith("exit:") and "running" not in st.splitlines()[0]:
                break
        subprocess.run(["scripts/server_spec.sh", "fetch", host, name], cwd=FW, check=True, capture_output=True)
        if not res_path.exists():
            raise SystemExit(f"{name}: no results ({st.splitlines()[0]}); see the log on {host}")
    res = json.loads(res_path.read_text())
    meta = res["spec_meta"]["runs"][run]
    progs = [lab for lab, c in res["candidates"].items() if c["meta"].get("run") == run]
    recs = {}
    for lab in progs + meta["refs"]:
        recs[lab] = {}
        for s in meta["val_sets"] + meta["test_sets"]:
            recs[lab].update(res["records"].get(lab, {}).get(s, {}))
    val = [i for s in meta["val_sets"] for i in res["sets"][s]]
    chosen, _, _ = choose(progs, recs, val)
    seed = next(p for p in progs if res["candidates"][p]["meta"]["role"] == "seed")
    test = {s: {lab: sum(solved(recs[lab].get(i)) for i in res["sets"][s]) for lab in (seed, chosen, *meta["refs"])}
            for s in meta["test_sets"]}
    return {"chosen": res["candidates"][chosen]["meta"]["key"], "seed": res["candidates"][seed]["meta"]["key"],
            "test_solved": {s: {k.split(":")[-1]: v for k, v in d.items()} for s, d in test.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--start", default="", help="run:program-key-prefix of the starting program")
    ap.add_argument("--stage0", default="", help="label:qdmapper-config:rounds; evolve the start program from the built-in one")
    ap.add_argument("--stage", action="append", required=True, help="label:qdmapper-config:rounds (in order)")
    ap.add_argument("--frozen", required=True, help="frozen copy of the repo (contains framework/)")
    ap.add_argument("--remote", required=True, help="host:workers, for evolution and selection")
    ap.add_argument("--family", default="pibt")
    ap.add_argument("--slot", default="pibt.generator")
    ap.add_argument("--metric", default="soc")
    ap.add_argument("--llm", default="claude-cli:claude-opus-5-5@high")
    args = ap.parse_args()
    state_path = RUNS / f"claude-curriculum-{args.name}.json"
    if bool(args.start) == bool(args.stage0):
        raise SystemExit("give exactly one of --start and --stage0")
    if args.stage0:
        import advevolve.planners  # noqa: F401  (registers the slots)
        from advevolve.slots.spec import get_spec
        label, config, rounds = args.stage0.split(":")
        run = f"claude-curriculum-{args.name}-s0-{label}"
        seed_file = RUNS / f"{run}.seed.py"
        seed_file.write_text(get_spec(args.slot).default_source)
        evolve(args, run, config, int(rounds), seed_file)
        sel = select(args, run)
        log(f"{run}: chosen {sel['chosen'][:8]} (built-in {sel['seed'][:8]}); test solved {sel['test_solved']}")
        args.start = f"{run}:{sel['chosen'][:8]}"
    state = {"name": args.name, "start": args.start, "stages": []}
    if args.stage0:
        state["stage0"] = {"label": label, "config": config, "rounds": int(rounds), "run": run, **sel}
    run, pre = args.start.split(":")
    current = program(run, pre)
    state["start_key"] = current["key"]
    for i, st in enumerate(args.stage, 1):
        label, config, rounds = st.split(":")
        run = f"claude-curriculum-{args.name}-s{i}-{label}"
        seed_file = RUNS / f"{run}.seed.py"
        seed_file.write_text(current["source"])
        evolve(args, run, config, int(rounds), seed_file)
        sel = select(args, run)
        log(f"{run}: chosen {sel['chosen'][:8]} (seed {sel['seed'][:8]}); test solved {sel['test_solved']}")
        state["stages"].append({"stage": i, "label": label, "config": config, "rounds": int(rounds), "run": run, **sel})
        state_path.write_text(json.dumps(state, indent=1))
        current = program(run, sel["chosen"][:8])
    log(f"curriculum {args.name} done: final program {current['key'][:8]}")


if __name__ == "__main__":
    main()
