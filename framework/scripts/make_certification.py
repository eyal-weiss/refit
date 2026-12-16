#!/usr/bin/env python
"""Long-budget solvability check. No Claude calls.

    python scripts/make_certification.py build --from structcal-2 --name cert-structcal-2      # spec: unsolved sets at 600 s
    python scripts/make_certification.py report --from structcal-2 --cert cert-structcal-2 [--structures] --out FILE.md

A set is "solvable" if any planner in the short-budget run solved it, or, failing that, one of the strongest planners
(tuned `pp_pibt` for its setting, PP, LaCAM with a time limit only) solves it at 600 s. The build re-creates exactly
the unsolved task sets (same set definitions and seeds; `only` lists their instance ids). The report gives, per group
of the short run, three shares (solved at the short budget / only with the long budget / never), the solvable share at
60, 120, 240 and 600 s from the recorded solve times, and with --structures the relative rule for structure strengths:
for each structure, the narrowest band whose solvable share is at least half of random tasks' in every setting.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402
from advevolve.eval.compare import solved  # noqa: E402

TUNED = FW.parent / "docs" / "metrics_reports" / "pppibt_tuned_v1.json"
TIMES = (60, 120, 240, 600)


def load(name):
    res = json.loads((FW / "runs" / "exp" / name / "results.json").read_text())
    spec = json.loads((FW / "experiments" / f"{name}.json").read_text())
    return res, spec


def solved_ids(res, group) -> set:
    out = set()
    for lab in group["candidates"]:
        for s in group["sets"]:
            out |= {i for i, r in res["records"].get(lab, {}).get(s, {}).items() if solved(r)}
    return out


def pool(srcs: list, skip=frozenset()) -> dict:
    """{group setting: {"sets", "ids", "done", "complete"}} over the short-budget runs. A group tested in several
    specs (the baselines and each family's programs on the same test sets) is pooled: its sets once, and a set is
    done if any of them solved it; complete only if every source finished it."""
    out = {}
    for src in srcs:
        res, spec = load(src)
        for g in res["groups"]:
            if g["setting"] in skip:
                continue
            c = out.setdefault(g["setting"], {"sets": {}, "ids": {}, "done": set(), "complete": True})
            c["complete"] &= all(len(res["records"].get(lab, {}).get(s, {})) == len(res["sets"][s])
                                 for lab in g["candidates"] for s in g["sets"])
            for s in g["sets"]:
                c["sets"][s] = spec["sets"][s]
                c["ids"][s] = res["sets"][s]
            c["done"] |= solved_ids(res, g)
    return out


def long_solved(names: list) -> dict:
    """{task set id: shortest solve time} over the certification runs."""
    cert = {}
    for c in names:
        res_c, _ = load(c)
        for g in res_c["groups"]:
            for lab in g["candidates"]:
                for s in g["sets"]:
                    for i, r in res_c["records"].get(lab, {}).get(s, {}).items():
                        if solved(r):
                            cert[i] = min(cert.get(i, 1e9), r.get("runtime") or 0.0)
    return cert


def cmd_build(a) -> None:
    tuned = json.loads(TUNED.read_text()) if TUNED.exists() else {}
    sets, cands, groups = {}, {}, []
    skip = set()
    for prev in filter(None, a.exclude.split(",")):            # groups already in an earlier certification spec
        skip |= {g["setting"] for g in json.loads((FW / "experiments" / f"{prev}.json").read_text())["groups"]}
    pooled = pool(a.src.split(","), skip)
    incomplete = [k for k, c in pooled.items() if not c["complete"]]   # still running in a source: certify it later
    for key, c in pooled.items():
        if not c["complete"]:
            continue
        names = []
        for s, ids in c["ids"].items():
            left = [i for i in ids if i not in c["done"]]
            if left:
                sets[s] = dict(c["sets"][s], only=left)
                names.append(s)
        if not names:
            continue
        setting = c["sets"][names[0]]["setting"]
        planners = {"pp_pibt-tuned": ("pp_pibt", tuned.get(setting, M.REFS["pp_pibt-tuned"][1])),
                    "pp": M.REFS["pp"], "lacam-time": M.REFS["lacam-time"]}
        labs = {f"{key}|{p}": M.candidate(fam, {}, params, setting=key, role="certifier")
                for p, (fam, params) in planners.items()}
        cands.update(labs)
        groups.append({"sets": names, "candidates": list(labs), "time_limit": a.time_limit, "metric": "success",
                       "setting": key})
    spec = {"name": a.name, "code_hash": M.CODE_HASH, "kind": "certification", "source": a.src, "sets": sets,
            "candidates": cands, "groups": groups}
    out = FW / "experiments" / f"{a.name}.json"
    out.write_text(json.dumps(spec, indent=1))
    n = sum(len(s["only"]) for s in sets.values())
    print(f"{out}: {n} unsolved task sets in {len(groups)} groups, {n * 3} runs at {a.time_limit:g} s; code {M.CODE_HASH}"
          + (f"; incomplete in the source, left for later: {len(incomplete)} groups" if incomplete else ""))


def three_groups(a):
    """{group setting: {"n", "short", "long", "never", "by_time": {t: share}}} for the short run's groups."""
    out = {}
    cert = long_solved(a.cert.split(","))
    for key, c in pool(a.src.split(",")).items():
        ids = [i for s in c["ids"] for i in c["ids"][s]]
        done = c["done"]
        short = sum(i in done for i in ids)
        long_ = sum(i not in done and i in cert for i in ids)
        by_time = {t: (short + sum(i not in done and cert.get(i, 1e9) <= t for i in ids)) / len(ids) for t in TIMES}
        out[key] = {"n": len(ids), "short": short / len(ids), "long": long_ / len(ids),
                    "never": 1 - (short + long_) / len(ids), "by_time": by_time}
    return out


def cmd_report(a) -> None:
    rows = three_groups(a)
    L = ["# Long-budget solvability (`scripts/make_certification.py`)", "",
         "Per group of the short run: solved at the short budget, solved only with the long budget (strongest planners, "
         "600 s), never solved; and the solvable share by time (short-run solves count at any time).", "",
         "| group | sets | solved, short budget | only with the long budget | never | solvable by 60 / 120 / 240 / 600 s |",
         "|---|---|---|---|---|---|"]
    for k, v in rows.items():
        L.append(f"| {k} | {v['n']} | {v['short']:.0%} | {v['long']:.0%} | {v['never']:.0%} | " +
                 " / ".join(f"{v['by_time'][t]:.0%}" for t in TIMES) + " |")
    if a.structures:
        # group labels <setting>-<density label>-<structure[@band]>
        by = collections.defaultdict(dict)
        for k, v in rows.items():
            setting, struct = k.split("-")[0], k.split("-", 2)[2]
            by[setting][struct] = v["short"] + v["long"]
        bases = sorted({s.split("@")[0] for d in by.values() for s in d if s != "random"})
        L += ["", "## Structure strengths by the relative rule (solvable at least half as often as random tasks, every setting)", "",
              "| structure | band | " + " | ".join(f"{s} (random {by[s].get('random', 0):.0%})" for s in sorted(by)) + " | passes everywhere |",
              "|---|---|" + "---|" * len(by) + "---|"]
        chosen = {}
        for base in bases:
            variants = sorted({s for d in by.values() for s in d if s.split("@")[0] == base},
                              key=lambda s: float(s.split("@")[1]) if "@" in s else {"stations": 0.2}.get(base, 0.33))
            for v in variants:
                ok = all(by[s].get(v, 0) >= 0.5 * by[s].get("random", 0) for s in by)
                L.append(f"| {base} | {v.split('@')[1] if '@' in v else 'default'} | " +
                         " | ".join(f"{by[s].get(v, 0):.0%}" for s in sorted(by)) + f" | {'yes' if ok else 'no'} |")
                if ok and base not in chosen:
                    chosen[base] = v
        L += ["", "Chosen (narrowest band passing everywhere): " + ", ".join(chosen.get(b, f"{b}: none") for b in bases) + "."]
    text = "\n".join(L)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--from", dest="src", required=True, help="short-budget spec run(s), comma-separated")
    b.add_argument("--name", required=True)
    b.add_argument("--time-limit", type=float, default=600.0)
    b.add_argument("--exclude", default="", help="earlier certification spec(s) whose groups to skip")
    r = sub.add_parser("report")
    r.add_argument("--from", dest="src", required=True)
    r.add_argument("--cert", required=True, help="certification run(s), comma-separated")
    r.add_argument("--structures", action="store_true")
    r.add_argument("--out", default="")
    a = ap.parse_args()
    {"build": cmd_build, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
