#!/usr/bin/env python
"""The early stop check (docs/experiment_protocol.md §1a) for co-evolution runs in progress. No LLM calls.

    python scripts/watchdog.py --runs 'claude-e3*-r12-*' --after-round 2 --interval 120 \\
        [--act --act-on ceiling,no-hard --fallback /path/to/fallback.sh] --log watchdog.out

Every --interval seconds, once every run has finished --after-round rounds, it checks (thresholds are guidelines):
  ceiling        every run's latest champion solves >= --ceiling (default 0.95) of its probe sets (pool sets if the run
                 has no probe), so arms can no longer differ on coverage
  no-hard        a run whose schedule needs hard task sets has none, or an adversary run added none in its last 2 rounds
  indistinct     (from round --indistinct-round on) the arms' mean held-out scores lie within --delta of each other and
                 the spread inside some arm is at least as large: a soft flag, reported, acted on only if listed in --act-on
Flags are printed and appended to --log. With --act, a flag in --act-on stops all matching runs (their process groups)
and starts --fallback (detached). Arms come from the run names (--arm-regex, first group).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import signal
import statistics
import subprocess
import time
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
RUNS = FW / "runs"


def solve_rate(run: Path, entry: dict) -> float:
    if "probe_solved" in entry:
        return entry["probe_solved"]
    progs = {p["key"]: p for p in json.loads((run / "designer" / "designer.json").read_text())["programs"]}
    p = progs.get(entry["champion"], {})
    return p.get("solved", 0) / p["n"] if p.get("n") else 0.0


def check(hist: dict, rates: dict, arms: dict, after_round: int = 2, ceiling: float = 0.95, delta: float = 0.02,
          indistinct_round: int = 4) -> list:
    """hist: run -> history list; rates: run -> latest champion solve rate; arms: run -> arm. Returns (flag, detail)."""
    if not hist or min(len(h) for h in hist.values()) < after_round:
        return []
    flags = []
    if all(rates[r] >= ceiling for r in hist):
        flags.append(("ceiling", f"every run's champion solves >= {ceiling:.0%} ({min(rates.values()):.0%}-{max(rates.values()):.0%})"))
    for r, h in hist.items():
        e = h[-1]
        if e.get("schedule") and e["schedule"] != "random" and len(h) >= after_round and e.get("hard_available", 1) == 0 \
                and any(x.get("adversary_ran") for x in h):
            flags.append(("no-hard", f"{r}: the schedule needs hard sets but the adversary found none"))
        if "schedule" not in e and "new_adversarial" in e and len(h) >= 2 and sum(x["new_adversarial"] for x in h[-2:]) == 0:
            flags.append(("no-hard", f"{r}: the adversary added no task sets in the last 2 rounds"))
    if min(len(h) for h in hist.values()) >= indistinct_round and len(set(arms.values())) > 1:
        by = {}
        for r, h in hist.items():
            by.setdefault(arms[r], []).append(h[-1]["champion_heldout"])
        means = {a: statistics.fmean(v) for a, v in by.items()}
        within = max(max(v) - min(v) for v in by.values())
        between = max(means.values()) - min(means.values())
        if between < delta and within >= between:
            flags.append(("indistinct", f"arm means of held-out within {between:.3f} (inside an arm up to {within:.3f})"))
    return flags


def stop(run: str) -> None:
    out = subprocess.run(["pgrep", "-f", f"run-dir .*/{run}( |$)"], capture_output=True, text=True).stdout.split()
    for pid in out:
        try:
            os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="glob of run names under runs/")
    ap.add_argument("--arm-regex", default=r"claude-[a-z0-9]+?([a-z]+)-")
    ap.add_argument("--after-round", type=int, default=2)
    ap.add_argument("--ceiling", type=float, default=0.95)
    ap.add_argument("--delta", type=float, default=0.02)
    ap.add_argument("--indistinct-round", type=int, default=4)
    ap.add_argument("--interval", type=float, default=120.0)
    ap.add_argument("--act", action="store_true")
    ap.add_argument("--act-on", default="ceiling,no-hard")
    ap.add_argument("--fallback", default="")
    ap.add_argument("--log", default="")
    ap.add_argument("--once", action="store_true", help="check once and exit")
    args = ap.parse_args()
    names = sorted(Path(p).name for p in glob.glob(str(RUNS / args.runs)) if Path(p).is_dir())
    arms = {n: (re.search(args.arm_regex, n).group(1) if re.search(args.arm_regex, n) else n) for n in names}
    seen = set()

    def log(msg):
        line = f"{time.strftime('%H:%M')} {msg}"
        print(line, flush=True)
        if args.log:
            with open(args.log, "a") as f:
                f.write(line + "\n")

    log(f"watching {len(names)} runs: {', '.join(names)}")
    while True:
        hist, rates = {}, {}
        for n in names:
            try:
                h = json.loads((RUNS / n / "coevo.json").read_text())["history"]
            except (OSError, ValueError, KeyError):
                continue
            if h:
                hist[n], rates[n] = h, solve_rate(RUNS / n, h[-1])
        flags = check(hist, rates, arms, args.after_round, args.ceiling, args.delta, args.indistinct_round) \
            if len(hist) == len(names) else []
        for flag, detail in flags:
            if (flag, detail) not in seen:
                seen.add((flag, detail))
                log(f"FLAG {flag}: {detail}")
        acting = [f for f, _ in flags if f in args.act_on.split(",")]
        if args.act and acting:
            log(f"stopping {len(names)} runs ({', '.join(sorted(set(acting)))})")
            for n in names:
                stop(n)
            if args.fallback:
                subprocess.Popen(["bash", args.fallback], start_new_session=True,
                                 stdout=open(args.fallback + ".out", "a"), stderr=subprocess.STDOUT)
                log(f"started fallback {args.fallback}")
            return
        alive = [n for n in names if subprocess.run(["pgrep", "-f", f"run-dir .*/{n}( |$)"], capture_output=True).returncode == 0]
        if args.once or (hist and not alive):
            log("done" if not args.once else "checked once")
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
