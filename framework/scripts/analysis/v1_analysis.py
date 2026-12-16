#!/usr/bin/env python3
"""Recipe-v1 analysis. Reads data/v1/ and the specs in
framework/experiments/ only; no planner runs, no Claude calls. Runs on any Python 3 with numpy and scipy.

    python3 scripts/analysis/v1_analysis.py          # writes docs/analysis_v1/numbers.json

Definitions (as in scripts/table_report.py):
- solvable: solved within 120 s by some row of the setting's tests, or by the strongest planners at 600 s;
  shares are of solvable sets unless named "of all".
- the tool's output for a cell: each run's program chosen by the frozen v1 rule, then the one that solves the most of the
  cell's common validation sets (valc-v1; ties: lower SoC/LB on the sets the tied programs all solve, then runtime).
  "Coverage-first" does the same with each run's most-covering program (the v2 rule).
- cost: SoC/LB averaged over the sets both rows solve, as a ratio to tuned pp_pibt's; PAR: CPU s, unsolved at 120 s.
- confidence intervals: 2,000 bootstrap resamples of the task sets (paired when comparing two rows), 95 %.
"""
from __future__ import annotations

import csv
import gzip
import itertools
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr

FW = Path(__file__).resolve().parents[2]
ROOT = FW.parent
DATA = ROOT / "data" / "v1"
OUT = ROOT / "docs" / "analysis_v1"
SETTINGS = ("S1", "S2", "S3", "R", "H")
DENS = ("low", "target", "high")
HELD_OUT = {"S1": {"warehouse-tight", "scatter"}, "R": {"warehouse-tight", "scatter"},
            "S2": {"rooms", "scatter"}, "S3": {"rooms", "scatter"}, "H": {"rooms", "scatter"}}
BASELINES = ("port-pibt", "port-lacam", "pp", "pp_pibt-tuned", "md-pibt", "la-cbs", "la-cbsh2rtc", "la-lacam",
             "port-pibt-tuned", "lns2-tuned")
REF = "pp_pibt-tuned"
ROWLAB = re.compile(r"^(v1[^-]*)-([A-Z][A-Z0-9]?)-([a-z_]+)-r([123])$")
B = 2000
RNG = np.random.default_rng(20261112)
NAMES = sorted(p.name[:-8] for p in (DATA / "results").glob("*.json.gz"))


def load(name):
    return json.load(gzip.open(DATA / "results" / f"{name}.json.gz"))


def spec(name):
    return json.loads((FW / "experiments" / f"{name}.json").read_text())


def solved(r) -> bool:
    return r is not None and r.get("status") == "solved" and bool(r.get("valid"))


def short_label(lab: str, kind: str) -> str:
    s = lab.split("|", 1)[1]
    if kind == "recipe-test-cov" and "+cov" not in s and s.startswith("v1"):   # see the <date> correction
        s = "v1+cov" + s[2:]
    return s


# ------------------------------------------------------------------------------------------------ one setting's data
class Setting:
    def __init__(self, S: str):
        self.S = S
        # the LA-MAPF decomposition sample covers 108 instances only: summarised separately (lamapf_dec_sample)
        self.files = [n for n in NAMES if re.match(rf"^test-v1[^-]*-{S}-", n) and not n.endswith("-sample")]
        # the first LNS2 test (soft search with a path-length horizon) is superseded by its re-run:
        # leave it out once the re-run's file is there
        if f"test-v1-{S}-lns2b" in NAMES:
            self.files = [n for n in self.files if n != f"test-v1-{S}-lns2"]
        self.recs = {d: defaultdict(dict) for d in DENS}       # density -> row -> id -> record
        self.ids = {d: [] for d in DENS}
        self.meta = {}                                          # id -> (map_type, structure)
        self.agents = {}                                        # id -> number of agents
        for name in self.files:
            res, sp = load(name), spec(name)
            for g in res["groups"]:
                d = g["setting"].split("-")[-1]
                for s in g["sets"]:
                    for i in res["sets"][s]:
                        if i not in self.meta:
                            self.meta[i] = (sp["sets"][s]["map_type"], sp["sets"][s].get("structure", "random"))
                            self.agents[i] = sp["sets"][s].get("agents")
                            self.ids[d].append(i)
                for lab in g["candidates"]:
                    row = short_label(lab, sp.get("kind", ""))
                    for s in g["sets"]:
                        self.recs[d][row].update(res["records"].get(lab, {}).get(s, {}))
        cert = set()
        for c in (f"cert-test-v1-{S}", f"cert-test-v1-{S}-fix"):
            if c in NAMES:
                res = load(c)
                for by in res["records"].values():
                    for d_ in by.values():
                        cert |= {i for i, r in d_.items() if solved(r)}
        self.short = {d: {i for i in self.ids[d] if any(solved(r.get(i)) for r in self.recs[d].values())} for d in DENS}
        self.solvable = {d: [i for i in self.ids[d] if i in self.short[d] or i in cert] for d in DENS}

    def rows(self):
        return sorted(set().union(*(self.recs[d] for d in DENS)))

    def vec(self, d, row, ids=None):
        r = self.recs[d].get(row, {})
        return np.array([solved(r.get(i)) for i in (ids if ids is not None else self.solvable[d])], dtype=float)

    def share(self, d, row, ids=None):
        v = self.vec(d, row, ids)
        return float(v.mean()) if len(v) else float("nan")

    def cost(self, d, row, base=REF):
        r, ref = self.recs[d].get(row, {}), self.recs[d].get(base, {})
        both = [i for i in self.solvable[d] if solved(r.get(i)) and solved(ref.get(i)) and r[i].get("lb") and ref[i].get("lb")]
        if not both:
            return float("nan")
        return statistics.fmean(r[i]["soc"] / r[i]["lb"] for i in both) / statistics.fmean(ref[i]["soc"] / ref[i]["lb"] for i in both)

    def par(self, d, row):
        r = self.recs[d].get(row, {})
        ids = self.solvable[d]
        return statistics.fmean(min(r[i].get("cpu_time") or 0, 120.0) if solved(r.get(i)) else 120.0 for i in ids) if ids else float("nan")


FLEET_BINS = ((1, 40), (41, 80), (81, 999))


def boot_share(v):
    if not len(v):
        return [float("nan")] * 2
    idx = RNG.integers(0, len(v), (B, len(v)))
    m = v[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_diff(a, b):
    if not len(a):
        return [float("nan")] * 2
    idx = RNG.integers(0, len(a), (B, len(a)))
    m = (a[idx] - b[idx]).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def mcnemar(a, b) -> float:
    only_a, only_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return float(binomtest(only_a, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0


# ------------------------------------------------------------------------------------------------ the tool's output
def common_validation(runs_csv):
    """{cell: {"rule": run, "cov": run, "programs": [{run, key, roles, solved, n}]}} from valc-v1. Before valc-v1
    exists, a provisional pick by each run's own validation count (different sets per run), flagged."""
    if "valc-v1" not in NAMES:
        out = {}
        for r in runs_csv.values():
            c = out.setdefault(r["cell"], {"provisional": True, "rule_val": -1, "cov_val": -1, "programs": []})
            if int(r["chosen_val_solved"]) > c["rule_val"]:
                c.update(rule=r["run"], rule_key=r["chosen_key"], rule_val=int(r["chosen_val_solved"]))
            if int(r["most_covering_val_solved"]) > c["cov_val"]:
                c.update(cov=r["run"], cov_key=r["most_covering_key"], cov_val=int(r["most_covering_val_solved"]))
        return out
    out = {}
    for name in sorted(n for n in NAMES if n.startswith("valc-")):
        out.update(_common_validation(name))
    return out


def _common_validation(name):
    res, sp = load(name), spec(name)
    out = {}
    for g in res["groups"]:
        cell = g["setting"]
        ids = [i for s in g["sets"] for i in res["sets"][s]]
        progs = []
        for lab in g["candidates"]:
            m = sp["candidates"][lab]["meta"]
            rec = {}
            for s in g["sets"]:
                rec.update(res["records"].get(lab, {}).get(s, {}))
            progs.append({"lab": lab, "run": m["run"], "key": m["key"], "roles": m["roles"], "rec": rec,
                          "solved": sum(solved(rec.get(i)) for i in ids), "n": len(ids)})

        def pick(role, runs=None):
            cands = [p for p in progs if role in p["roles"] and (runs is None or p["run"] in runs)]
            top = max(p["solved"] for p in cands)
            tied = [p for p in cands if p["solved"] == top]
            if len(tied) > 1:
                both = [i for i in ids if all(solved(p["rec"].get(i)) and p["rec"][i].get("lb") for p in tied)]
                key = lambda p: ((statistics.fmean(p["rec"][i]["soc"] / p["rec"][i]["lb"] for i in both) if both else 0.0),
                                 statistics.median([p["rec"][i].get("runtime") or 0 for i in ids if solved(p["rec"].get(i))] or [0]))
                tied.sort(key=key)
            return tied[0]

        r, c = pick("chosen"), pick("most-covering")
        runs = sorted({p["run"] for p in progs})
        # the tool's pick when it has only some of the runs (best of k; every subset of the cell's runs)
        subsets = {",".join(sub): pick("chosen", set(sub))["run"]
                   for k in range(1, len(runs) + 1) for sub in itertools.combinations(runs, k)}
        out[cell] = {"rule": r["run"], "rule_key": r["key"], "rule_val": r["solved"], "cov": c["run"], "cov_key": c["key"],
                     "cov_val": c["solved"], "n_val": len(ids), "subset_picks": subsets,
                     "programs": [{k: p[k] for k in ("run", "key", "roles", "solved", "n")} for p in progs]}
    return out


# ------------------------------------------------------------------------------------------------ program features
FEATURES = {"toolbox": r"toolbox", "table_path": r"\.path\(", "add_path": r"add_path\(", "hold": r"\.hold\(",
            "new_table": r"new_table\(", "heapq": r"heapq", "random": r"\brandom\b"}


def program_features(src: str) -> dict:
    f = {k: len(re.findall(p, src)) for k, p in FEATURES.items()}
    lines = [l for l in src.splitlines() if l.strip() and not l.strip().startswith("#")]
    f["loc"] = len(lines)
    f["module_state"] = sum(bool(re.match(r"^[A-Za-z_]\w*\s*=\s*(\{|\[|dict\(|set\(|defaultdict)", l)) for l in lines)
    f["functions"] = len(re.findall(r"^\s*def ", src, re.M))
    f["space_time_planning"] = int(f["table_path"] > 0 or (f["heapq"] > 0 and "time" in src))
    return f


def designer(run):
    return json.load(gzip.open(DATA / "runs" / run / "designer.json.gz"))


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    N = {"settings": {}, "cells": {}, "ablations": {}, "noise": {}, "curve": {}, "programs": {}, "tool_cost": {}}
    data = {S: Setting(S) for S in SETTINGS}
    runs_csv = {r["run"]: r for r in csv.DictReader(open(DATA / "runs.csv"))}
    valc = common_validation(runs_csv)
    N["common_validation"] = valc

    # solvability, baselines
    for S, st in data.items():
        e = {}
        for d in DENS:
            n = len(st.ids[d])
            e[d] = {"sets": n, "within": len(st.short[d]) / n, "long_only": (len(st.solvable[d]) - len(st.short[d])) / n,
                    "never": 1 - len(st.solvable[d]) / n,
                    "baselines": {b: {"share": st.share(d, b), "ci": boot_share(st.vec(d, b)),
                                      "share_all": st.share(d, b, st.ids[d]), "cost": st.cost(d, b), "par": st.par(d, b)}
                                  for b in BASELINES if b in st.recs[d]}}
            never = [i for i in st.ids[d] if i not in set(st.solvable[d])]
            by = defaultdict(lambda: [0, 0])
            for i in st.ids[d]:
                by[st.meta[i]][1] += 1
            for i in never:
                by[st.meta[i]][0] += 1
            e[d]["never_by"] = {f"{mt}|{s}": v for (mt, s), v in sorted(by.items())}
        N["settings"][S] = e

    # cells
    for cell, v in sorted(valc.items()):
        m = re.match(r"^(v1[^-]*)-([A-Z][A-Z0-9]?)-([a-z_]+)$", cell)
        variant, S, fam = m.groups()
        st = data[S]
        runs = [f"{cell}-r{k}" for k in (1, 2, 3)]
        cov_runs = ["v1+cov" + r[2:] for r in runs]
        out_row, cov_row = v["rule"], "v1+cov" + v["cov"][2:]
        c = {"variant": variant, "setting": S, "family": fam, "output_run": out_row, "cov_output_run": v["cov"],
             "dens": {}}
        for d in DENS:
            ids = st.solvable[d]
            o, ref = st.vec(d, out_row), st.vec(d, REF)
            bl = {b: st.share(d, b) for b in ("pp", REF, "lns2-tuned", "port-pibt", "port-lacam", "md-pibt", "la-cbs")
                  if b in st.recs[d]}
            best_b = max((b for b in bl if b != "port-pibt-tuned"), key=lambda b: bl[b])
            bv = st.vec(d, best_b)
            per_run = [st.share(d, r) for r in runs]
            per_cov = [st.share(d, r) for r in cov_runs]
            c["dens"][d] = {
                "output": float(o.mean()), "output_ci": boot_share(o), "output_all": st.share(d, out_row, st.ids[d]),
                "cov_output": st.share(d, cov_row), "runs": per_run, "runs_mean": float(np.mean(per_run)),
                "cov_runs": per_cov, "ref": float(ref.mean()), "diff_ref": float((o - ref).mean()),
                "diff_ref_ci": boot_diff(o, ref), "p_ref": mcnemar(o, ref), "best_baseline": best_b,
                "best_baseline_share": bl[best_b], "diff_best": float((o - bv).mean()), "diff_best_ci": boot_diff(o, bv),
                "p_best": mcnemar(o, bv), "baselines": bl, "cost": st.cost(d, out_row), "cost_runs": [st.cost(d, r) for r in runs],
                "par": st.par(d, out_row), "par_ref": st.par(d, REF)}
            if d == "target" and "lns2-tuned" in st.recs[d]:  # solved share by fleet size (solvable sets)
                fb = {}
                for lo, hi in FLEET_BINS:
                    ids_ = [i for i in ids if lo <= (st.agents.get(i) or 0) <= hi]
                    if ids_:
                        fb[f"{lo}-{hi}"] = {"n": len(ids_), "tool": st.share(d, out_row, ids_), "ref": st.share(d, REF, ids_),
                                            "lns2": st.share(d, "lns2-tuned", ids_)}
                c["dens"][d]["by_fleet"] = fb
            if "lns2-tuned" in st.recs[d]:          # the hand-adapted baseline (large-agent MAPF-LNS2 port, tuned)
                lv = st.vec(d, "lns2-tuned")
                c["dens"][d]["vs_lns2"] = {"lns2": float(lv.mean()), "diff": float((o - lv).mean()), "diff_ci": boot_diff(o, lv),
                                           "p": mcnemar(o, lv), "cost": st.cost(d, out_row, "lns2-tuned"),
                                           "par_lns2": st.par(d, "lns2-tuned")}
        # selection quality: is the pick the run whose program does best on the test (target), and what is lost if not
        tt = [st.share("target", r) for r in runs]
        vals = {q["run"]: q["solved"] for q in v.get("programs", []) if "chosen" in q["roles"]}
        best = runs[tt.index(max(tt))]
        a, b = st.vec("target", cov_row), st.vec("target", out_row)
        c["selection"] = {"pick_is_test_best": c["dens"]["target"]["output"] >= max(tt) - 1e-9,
                          "regret": max(tt) - c["dens"]["target"]["output"],
                          "cov_regret": max(st.share("target", r) for r in cov_runs) - c["dens"]["target"]["cov_output"],
                          "test_best_run": best,
                          # validation sets the pick solves beyond the runner-up (common sets; the frozen rule's programs)
                          "val_margin": (vals[out_row] - max(x for r, x in vals.items() if r != out_row)) if vals else None,
                          "cov_minus_rule": float((a - b).mean()), "cov_minus_rule_ci": boot_diff(a, b),
                          "cov_minus_rule_p": mcnemar(a, b)}
        # breakdown: output - tuned pp_pibt by map type x structure (all densities pooled, solvable sets)
        bins = defaultdict(lambda: [0.0, 0.0, 0])
        ho = {"held_out": [0.0, 0.0, 0], "training": [0.0, 0.0, 0]}
        hs = {"held_out": [0.0, 0.0, 0], "training": [0.0, 0.0, 0]}     # stations@0.6 is a test-only structure
        for d in DENS:
            r, ref = st.recs[d].get(out_row, {}), st.recs[d].get(REF, {})
            for i in st.solvable[d]:
                k = st.meta[i]
                a, b = solved(r.get(i)), solved(ref.get(i))
                bins[k][0] += a; bins[k][1] += b; bins[k][2] += 1
                h = ho["held_out" if k[0] in HELD_OUT[S] else "training"]
                h[0] += a; h[1] += b; h[2] += 1
                if k[0] not in HELD_OUT[S]:
                    h = hs["held_out" if k[1].startswith("stations") else "training"]
                    h[0] += a; h[1] += b; h[2] += 1
        c["breakdown"] = {f"{mt}|{s}": {"tool": v_[0] / v_[2], "ref": v_[1] / v_[2], "n": v_[2]} for (mt, s), v_ in sorted(bins.items())}
        c["held_out_maps"] = {k: {"tool": v_[0] / v_[2], "ref": v_[1] / v_[2], "n": v_[2]} for k, v_ in ho.items() if v_[2]}
        c["held_out_structure"] = {k: {"tool": v_[0] / v_[2], "ref": v_[1] / v_[2], "n": v_[2]} for k, v_ in hs.items() if v_[2]}
        # tool cost
        rc = [runs_csv[r] for r in runs if r in runs_csv]
        c["tool_cost"] = {k: sum(float(x[k]) for x in rc) for k in ("claude_calls", "output_tokens", "cache_read_tokens",
                                                                    "cache_write_tokens", "api_equiv_usd", "llm_hours", "wall_hours")}
        c["rounds"] = [int(x["rounds"]) for x in rc]
        # programs: features of every run's chosen program, with its target share
        feats = []
        for r in runs:
            des = designer(r)
            key = runs_csv[r]["chosen_key"]
            p = next(p for p in des["programs"] if p["key"] == key)
            f = program_features(p["source"])
            f.update(run=r, key=key, idea=p.get("idea", ""), target_share=st.share("target", r),
                     is_output=(r == out_row), generation=p.get("generation"), operator=p.get("operator"),
                     seed=p.get("operator") in (None, "seed") or p.get("idea") == "human-written baseline")
            feats.append(f)
        c["programs"] = feats
        N["cells"][cell] = c

    # ablations and variants: output vs v1 output, paired over sets
    pairs = [("toolbox off", "v1+notoolbox", "pibt", ("S1", "S2")), ("warehouse/random only", "v1+whrandom", "pibt", ("S1", "S2")),
             ("transfer", "v1+transfer", "pibt", ("S2", "S3")),
             ("independent sampling", "v1+sampling", "pibt", ("S2",)), ("independent sampling", "v1+sampling", "lacam", ("H",))]
    for name, var, fam, sets in pairs:
        for S in sets:
            if f"{var}-{S}-{fam}" not in N["cells"]:          # not run (yet)
                continue
            st = data[S]
            base, alt = N["cells"][f"v1-{S}-{fam}"], N["cells"][f"{var}-{S}-{fam}"]
            e = {}
            for d in DENS:
                a, b = st.vec(d, alt["output_run"]), st.vec(d, base["output_run"])
                e[d] = {"v1": float(b.mean()), "variant": float(a.mean()), "diff": float((a - b).mean()),
                        "diff_ci": boot_diff(a, b), "p": mcnemar(a, b), "v1_runs_mean": base["dens"][d]["runs_mean"],
                        "variant_runs_mean": alt["dens"][d]["runs_mean"]}
            N["ablations"][f"{name}|{S}"] = e
    pt = {}
    for S in ("S1", "S2"):
        st = data[S]
        pt[S] = {d: st.share(d, "port-pibt-tuned") for d in DENS if "port-pibt-tuned" in st.recs[d]}
    N["ablations"]["port parameter tuning only"] = pt

    # LA-MAPF inside its author's decompositions, 108-instance S1 sample (option (c)): solved counts on
    # the sample's own instances, next to tuned pp_pibt and the tool's PIBT output on the same instances
    if "test-v1-S1-lamapf-dec-sample" in NAMES:
        res = load("test-v1-S1-lamapf-dec-sample")
        st = data["S1"]
        out_row = N["cells"]["v1-S1-pibt"]["output_run"]
        dec = {}
        for g in res["groups"]:
            d = g["setting"].split("-")[-1]
            ids = [i for s_ in g["sets"] for i in res["sets"][s_]]
            e = {"instances": len(ids), "solvable": sum(i in set(st.solvable[d]) for i in ids),
                 "tuned pp_pibt": sum(solved(st.recs[d].get(REF, {}).get(i)) for i in ids),
                 "tool PIBT": sum(solved(st.recs[d].get(out_row, {}).get(i)) for i in ids), "solvers": {}}
            for lab in g["candidates"]:
                rec = {}
                for s_ in g["sets"]:
                    rec.update(res["records"].get(lab, {}).get(s_, {}))
                lv = sorted(r.get("largest_level") for r in rec.values() if r.get("largest_level") is not None)
                mem = sum(str(r.get("reason", "")).startswith("memory") for r in rec.values())
                e["solvers"][lab.split("|", 1)[1]] = {
                    "solved": sum(solved(rec.get(i)) for i in ids), "ran": len(rec), "memory_cap": mem,
                    "timeout": sum(r.get("status") == "timeout" for r in rec.values()),
                    "largest_level_median": statistics.median(lv) if lv else None, "with_levels": len(lv)}
            dec[d] = e
        N["lamapf_dec_sample"] = dec

    # noise retest: same program, same sets, two test runs (share of all target sets)
    res, sp = (load("noise-retest-v1"), spec("noise-retest-v1")) if "noise-retest-v1" in NAMES else ({"groups": []}, {})
    for g in res["groups"]:
        S = g["setting"].split("-")[0]
        ids = [i for s in g["sets"] for i in res["sets"][s]]
        st = data[S]
        for lab in g["candidates"]:
            row = lab.split("|", 1)[1]
            rec2 = {}
            for s in g["sets"]:
                rec2.update(res["records"].get(lab, {}).get(s, {}))
            r1 = st.recs["target"].get(row, {})
            a = np.array([solved(r1.get(i)) for i in ids], float)
            b = np.array([solved(rec2.get(i)) for i in ids], float)
            N["noise"][f"{S}|{row}"] = {"first": float(a.mean()), "second": float(b.mean()), "diff": float(b.mean() - a.mean()),
                                        "flip_rate": float((a != b).mean()), "n": len(ids), "p": mcnemar(a, b)}

    # budget curve
    for cell in ("v1-S1-pibt", "v1-S2-pibt", "v1-H-lacam"):
        name = "curve-" + cell
        res, sp = load(name), spec(name)
        g = res["groups"][0]
        ids = [i for s in g["sets"] for i in res["sets"][s]]
        st = data[cell.split("-")[1]]
        solv = set(st.solvable["target"])
        share = {}
        for lab in g["candidates"]:
            rec = {}
            for s in g["sets"]:
                rec.update(res["records"].get(lab, {}).get(s, {}))
            share[lab.split("|", 1)[1]] = (sum(solved(rec.get(i)) for i in ids) / len(ids),
                                           sum(solved(rec.get(i)) for i in ids if i in solv) / len(solv & set(ids)))
        pts = [{"run": c["run"], "rounds": c["rounds"], "calls": c["claude_calls"], "share_all": share[c["label"]][0],
                "share": share[c["label"]][1]} for c in sp["checkpoints"]]
        chosen = {r: {"share": st.share("target", r), "share_all": st.share("target", r, st.ids["target"]),
                      "rounds": int(runs_csv[r]["rounds"]), "calls": int(runs_csv[r]["claude_calls"])}
                  for r in sorted({p["run"] for p in pts})}
        N["curve"][cell] = {"points": pts, "chosen": chosen}

    # in-run held-out (final champion) vs test share of the round-10 champion (budget-curve cells)
    xs, ys = [], []
    for cell, cv in N["curve"].items():
        for p in cv["points"]:
            if p["rounds"] == 10:
                hist = json.load(gzip.open(DATA / "runs" / p["run"] / "coevo.json.gz"))["history"]
                xs.append(hist[9]["champion_heldout"])
                ys.append(p["share_all"])
    N["inrun_vs_test"] = {"n": len(xs), "spearman": float(spearmanr(xs, ys).correlation) if len(xs) > 2 else float("nan"),
                          "points": list(zip(xs, ys))}

    # champion volatility in each run: how often the pool champion changed, and how often it went back to an earlier one
    N["runs"] = {}
    for r, row in runs_csv.items():
        hist = json.load(gzip.open(DATA / "runs" / r / "coevo.json.gz"))["history"]
        ch = [h["champion"] for h in hist]
        N["runs"][r] = {"rounds": len(ch), "champion_changes": sum(a != b for a, b in zip(ch, ch[1:])),
                        "returns": sum(ch[k] != ch[k - 1] and ch[k] in ch[:k - 1] for k in range(1, len(ch))),
                        "chosen_is_final_champion": row["chosen_key"] == ch[-1],
                        "chosen_was_champion": row["chosen_key"] in ch, "cell": row["cell"]}

    # space-time planning (toolbox path calls) among all runs' chosen programs, and their target shares
    tb = defaultdict(list)
    for cell, c in N["cells"].items():
        for p in c["programs"]:
            tb[(c["variant"], p["table_path"] > 0)].append(p["target_share"])
    N["toolbox_use"] = {f"{v}|{'path' if k else 'no path'}": {"n": len(x), "mean_target_share": float(np.mean(x))}
                        for (v, k), x in sorted(tb.items())}

    # when and how the chosen programs were made (v1 PIBT and LaCAM cells)
    progs = [p for c in N["cells"].values() if c["variant"] == "v1" and c["family"] != "pp_pibt" for p in c["programs"]]
    ops = defaultdict(list)
    for p in progs:
        ops[p["operator"]].append(p["target_share"])
    N["chosen_programs"] = {
        "n": len(progs),
        "generation_vs_share_spearman": float(spearmanr([p["generation"] for p in progs],
                                                        [p["target_share"] for p in progs]).correlation),
        "by_operator": {k: {"n": len(v), "mean_target_share": float(np.mean(v))} for k, v in sorted(ops.items())},
        "pp_pibt_seed_chosen": sum(p["seed"] or p["loc"] <= 6 for c in N["cells"].values()
                                   if c["family"] == "pp_pibt" for p in c["programs"])}

    # best of k runs: the expected test share (target) of the tool's pick from k of a cell's runs, averaged over every
    # subset of size k, with the subset's Claude calls
    N["best_of_k"] = {}
    for cell, c in N["cells"].items():
        st = data[c["setting"]]
        sp = valc[cell]["subset_picks"]
        e = {}
        for k in (1, 2, 3):
            subs = [sub for sub in sp if len(sub.split(",")) == k]
            e[k] = {"share": float(np.mean([st.share("target", sp[sub]) for sub in subs])),
                    "share_all": float(np.mean([st.share("target", sp[sub], st.ids["target"]) for sub in subs])),
                    "calls": float(np.mean([sum(int(runs_csv[r]["claude_calls"]) for r in sub.split(",")) for sub in subs])),
                    "beats_ref": float(np.mean([st.share("target", sp[sub]) > c["dens"]["target"]["ref"] for sub in subs])),
                    "subsets": len(subs)}
        N["best_of_k"][cell] = e

    # extension rounds (D9: past round 10 only while the in-run held-out score kept rising): did they make the pick?
    ext = [(p, N["runs"][p["run"]]["rounds"]) for c in N["cells"].values() for p in c["programs"]]
    N["extension"] = {"runs": len(ext), "extended": sum(r > 10 for _, r in ext),
                      "pick_from_extension": sum(p["generation"] is not None and p["generation"] > 10 for p, r in ext),
                      "picks_from_extension": [(p["run"], p["generation"], p["target_share"]) for p, r in ext
                                               if p["generation"] is not None and p["generation"] > 10]}

    # totals of the tool's cost
    tot = defaultdict(float)
    for r in runs_csv.values():
        for k in ("claude_calls", "api_equiv_usd", "llm_hours", "wall_hours", "output_tokens"):
            tot[k] += float(r[k])
    N["tool_cost"] = dict(tot, runs=len(runs_csv))

    (OUT / "numbers.json").write_text(json.dumps(N, indent=1, default=float))
    print(f"wrote {OUT / 'numbers.json'}: {len(N['cells'])} cells, {len(N['ablations'])} ablation entries, "
          f"{len(N['noise'])} noise retests")


if __name__ == "__main__":
    main()
