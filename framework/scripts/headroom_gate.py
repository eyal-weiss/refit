#!/usr/bin/env python
"""The headroom check (docs/experiment_protocol.md §1a): is a setting worth Claude calls? No LLM calls.

    # 1. task sets at candidate settings, with the best known programs and references
    python scripts/headroom_gate.py spec --name gate-1030 --cell translate4:squares:40 --cell translate4:squares:60 \\
        --program e1rand2=claude-e1random-sq-r12-2:@sel --program currA=docs/programs/currA_model2b_41f59c62.py \\
        --refs pp,pp_pibt --n 50
    scripts/server_spec.sh launch host_a experiments/gate-1030.json 32 ; ... fetch ...
    # 2. the regime of each setting
    python scripts/headroom_gate.py report runs/exp/gate-1030/results.json [--yield fresh-gate-...] --out report.md
    # 3. hard-set yield of adversary searches (scripts/fresh_adversary.py runs)
    python scripts/headroom_gate.py yield fresh-gate-m1sq60

--cell MOTION:SHAPE:N (shapes as in make_task_config.py: mixed, squares, 1x1). --program LABEL=SOURCE, where SOURCE is a
program file (docs/programs/*.py, header lines skipped) or RUN:KEY (@sel, @seed or a key prefix). Regimes, as guidelines
(the protocol's ranges are not hard cutoffs), from the best listed program's share b and the certified share c:
  too hard      c <= ~0.35 (failures mostly mean "unsolvable"; programs cannot be told apart)
  ceiling       b >= ~0.95 (only cost can differ)
  near ceiling  ~0.85 < b < ~0.95
  headroom      ~0.30 <= b <= ~0.85
  far below     b < ~0.30 (a weak start: much to gain, slow to show)
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

import make_specs as M  # noqa: E402
from advevolve.eval.compare import solved  # noqa: E402
from make_task_config import fleet  # noqa: E402

MOTION = {"translate4": "m1", "forward_rotate": "m2", "forward_backward_rotate": "m2b"}


def regime(best: float, cert: float) -> str:
    if cert <= 0.35:
        return "too hard"
    if best >= 0.95:
        return "ceiling"
    if best > 0.85:
        return "near ceiling"
    if best >= 0.30:
        return "headroom"
    return "far below"


def source(spec: str) -> str:
    if spec.endswith(".py"):
        lines = Path(spec if spec.startswith("/") else FW.parent / spec).read_text().splitlines(keepends=True)
        return "".join(lines[2:] if lines and lines[0].startswith("# Evolved") else lines)
    run, key = spec.split(":")
    from make_arm_eval import resolve
    return resolve(run, key)["source"]


def cmd_spec(args) -> None:
    progs = [(lab, source(src)) for lab, src in (p.split("=", 1) for p in args.program)]
    sets, groups, cands = {}, [], {}
    for k, cell in enumerate(args.cell):
        motion, shape, n = cell.split(":")
        f = fleet(shape, int(n))
        tag = f"gate-{MOTION[motion]}-{shape}-{n}"
        sets[tag] = M.task_set(motion, f, args.n, args.seed0 + k, tag)
        labs = {f"{tag}|{lab}": M.candidate("pibt", {"pibt.generator": src}, json.loads(args.params), setting=tag,
                                            role="program") for lab, src in progs}
        for ref in filter(None, args.refs.split(",")):
            if ref == "mdpibt" and not (motion == "translate4" and shape in ("squares", "1x1")):
                continue
            labs[f"{tag}|{ref}"] = M.candidate(M.REFS[ref][0], {}, M.REFS[ref][1], setting=tag, role="ref")
        cands.update(labs)
        groups.append({"sets": [tag], "candidates": list(labs), "time_limit": args.time_limit, "metric": "success",
                       "setting": tag})
    spec = {"name": args.name, "code_hash": M.CODE_HASH, "kind": "gate", "sets": sets, "candidates": cands, "groups": groups,
            "programs": [lab for lab, _ in progs]}
    path = FW / "experiments" / f"{args.name}.json"
    path.write_text(json.dumps(spec, indent=1))
    runs = sum(len(g["candidates"]) * args.n for g in groups)
    print(f"{path}: {len(groups)} cells, {runs} planner runs; code {M.CODE_HASH}")


def hard_yield(name: str) -> dict:
    out = {}
    for f in sorted(glob.glob(str(FW / "runs" / "exp" / name / "*" / "search" / "elites.json"))):
        els = json.loads(Path(f).read_text())["elites"]
        out[Path(f).parts[-3]] = {"elites": len(els),
                                  "certified_hard": sum(e["target_quality"] == 0 and max(e["reference_quality"]) > 0 for e in els),
                                  "positive_regret": sum(e["objective"] > 0 for e in els)}
    return out


def cmd_yield(args) -> None:
    for name in args.names:
        for prog, y in hard_yield(name).items():
            print(f"{name} {prog}: {y['elites']} elites, {y['certified_hard']} certified hard (program fails, reference "
                  f"solves), {y['positive_regret']} with positive regret")


def cmd_report(args) -> None:
    res = json.loads(Path(args.results).read_text())
    spec = json.loads((FW / "experiments" / f"{res['spec']}.json").read_text())
    progs = spec.get("programs", [])
    L = ["# Headroom check (`scripts/headroom_gate.py`; docs/experiment_protocol.md §1a)", "",
         "Share of task sets solved; certified = solved by any listed program or reference. Regime from the best listed "
         "program (b) and the certified share (c), as guidelines: too hard c ≲ 0.35; ceiling b ≳ 0.95; near ceiling "
         "0.85–0.95; headroom 0.30–0.85; far below < 0.30. SoC/LB: the best program's and PP's, on the sets both solve.", "",
         "| setting | certified | " + " | ".join(progs) + " | references | best SoC/LB (PP) | regime |",
         "|---|---|" + "---|" * len(progs) + "---|---|---|"]
    for g in res["groups"]:
        tag, ids = g["setting"], [i for s in g["sets"] for i in res["sets"][s]]
        R = {lab.split("|")[1]: {k: v for s in g["sets"] for k, v in res["records"][lab][s].items()} for lab in g["candidates"]}
        n = len(ids)
        share = {lab: sum(solved(r.get(i)) for i in ids) / n for lab, r in R.items()}
        cert = sum(any(solved(r.get(i)) for r in R.values()) for i in ids) / n
        best = max(progs, key=lambda p: share.get(p, 0))
        both = [i for i in ids if solved(R[best].get(i)) and "pp" in R and solved(R["pp"].get(i)) and R[best][i].get("lb")]
        sub = (f"{statistics.fmean(R[best][i]['soc'] / R[best][i]['lb'] for i in both):.2f} "
               f"({statistics.fmean(R['pp'][i]['soc'] / R['pp'][i]['lb'] for i in both):.2f})" if both else "–")
        refs = ", ".join(f"{lab} {share[lab]:.0%}" for lab in R if lab not in progs)
        L.append(f"| {tag} | {cert:.0%} | " + " | ".join(f"{share.get(p, 0):.0%}" for p in progs) +
                 f" | {refs} | {sub} | **{regime(share[best], cert)}** |")
    for name in args.yields:
        L += ["", f"Hard-set yield, `{name}` (QD-MAPPER search against the program):", ""]
        L += [f"- {prog}: {y['elites']} elites, **{y['certified_hard']} certified hard** (program fails, reference solves), "
              f"{y['positive_regret']} with positive regret" for prog, y in hard_yield(name).items()]
    text = "\n".join(L) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spec")
    s.add_argument("--name", required=True)
    s.add_argument("--cell", action="append", required=True)
    s.add_argument("--program", action="append", required=True)
    s.add_argument("--refs", default="pp,pp_pibt")
    s.add_argument("--n", type=int, default=50)
    s.add_argument("--seed0", type=int, default=85_000)
    s.add_argument("--time-limit", type=float, default=120.0)
    s.add_argument("--params", default="{}", help='host params of the programs (JSON), e.g. \'{"toolbox": true}\'')
    r = sub.add_parser("report")
    r.add_argument("results")
    r.add_argument("--yield", dest="yields", action="append", default=[])
    r.add_argument("--out", default="")
    y = sub.add_parser("yield")
    y.add_argument("names", nargs="+")
    args = ap.parse_args()
    {"spec": cmd_spec, "report": cmd_report, "yield": cmd_yield}[args.cmd](args)


if __name__ == "__main__":
    main()
