#!/usr/bin/env python3
"""Tables of the recipe-v1 analysis (docs/analysis_v1.md), from docs/analysis_v1/numbers.json.

    python3 scripts/analysis/v1_tables.py      # writes docs/analysis_v1/tables.md
"""
from __future__ import annotations

import json
import re

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
N = json.loads((ROOT / "docs" / "analysis_v1" / "numbers.json").read_text())
SETTINGS = ("S1", "S2", "S3", "R", "H")
DENS = ("low", "target", "high")
FAMS = ("pibt", "lacam", "pp_pibt")
FN = {"pibt": "PIBT", "lacam": "LaCAM", "pp_pibt": "pp_pibt"}


def p(x, d=0):
    return "–" if x is None or x != x else f"{100 * x:.{d}f}%"


def pp(x):
    return "–" if x != x else f"{100 * x:+.0f}"


def ci(c):
    return f"[{100 * c[0]:.0f}, {100 * c[1]:.0f}]"


def pv(x):
    return "<0.001" if x < 0.001 else f"{x:.2f}" if x >= 0.01 else f"{x:.3f}"


def cells(variant="v1"):
    return {k: v for k, v in N["cells"].items() if v["variant"] == variant}


def t_main():
    L = ["| setting, density | solvable | tool: PIBT | tool: LaCAM | tool: pp_pibt | tuned pp_pibt | LNS2 | PP | LaCAM port | "
         "PIBT port | published |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for S in SETTINGS:
        for d in DENS:
            e = N["settings"][S][d]
            b = e["baselines"]
            row = [f"{S} {d}", f"{round(e['sets'] * (e['within'] + e['long_only']))}/{e['sets']}"]
            for f in FAMS:
                c = N["cells"].get(f"v1-{S}-{f}")
                row.append(f"**{p(c['dens'][d]['output'])}**" if c else "–")
            for k in ("pp_pibt-tuned", "lns2-tuned", "pp", "port-lacam", "port-pibt"):
                row.append(p(b[k]["share"]) if k in b else "–")
            la = [b[k]["share"] for k in ("la-cbs", "la-cbsh2rtc", "la-lacam") if k in b]
            row.append(f"MD-PIBT {p(b['md-pibt']['share'])}" if "md-pibt" in b else
                       f"LA-MAPF {p(max(la))}" if la else "–")
            L.append("| " + " | ".join(row) + " |")
    return L


def t_vs_ref():
    L = ["| cell | density | output − tuned pp_pibt (pp) [95% CI] | McNemar p | mean of 3 runs | range of runs | "
         "cost (SoC/LB vs tuned pp_pibt) | PAR s (tuned pp_pibt) |", "|---|---|---|---|---|---|---|---|"]
    for k, c in sorted(cells().items(), key=lambda kv: (SETTINGS.index(kv[1]["setting"]), FAMS.index(kv[1]["family"]))):
        for d in DENS:
            e = c["dens"][d]
            L.append(f"| {c['setting']} {FN[c['family']]} | {d} | {pp(e['diff_ref'])} [{pp(e['diff_ref_ci'][0])}, "
                     f"{pp(e['diff_ref_ci'][1])}] | {pv(e['p_ref'])} | {p(e['runs_mean'])} | "
                     f"{p(min(e['runs']))}–{p(max(e['runs']))} | {e['cost']:.2f} | {e['par']:.0f} ({e['par_ref']:.0f}) |")
    return L


def t_vs_ref_target():
    L = ["| cell | output | tuned pp_pibt | difference (pp) [95% CI] | McNemar p | mean of 3 runs | cost | PAR s (tuned pp_pibt) |",
         "|---|---|---|---|---|---|---|---|"]
    for k, c in sorted(cells().items(), key=lambda kv: (SETTINGS.index(kv[1]["setting"]), FAMS.index(kv[1]["family"]))):
        e = c["dens"]["target"]
        L.append(f"| {c['setting']} {FN[c['family']]} | {p(e['output'])} | {p(e['ref'])} | {pp(e['diff_ref'])} "
                 f"[{pp(e['diff_ref_ci'][0])}, {pp(e['diff_ref_ci'][1])}] | {pv(e['p_ref'])} | {p(e['runs_mean'])} | "
                 f"{e['cost']:.2f} | {e['par']:.0f} ({e['par_ref']:.0f}) |")
    return L


def t_vs_lns2():
    L = ["| cell | density | output | LNS2 (tuned) | difference (pp) [95% CI] | McNemar p | cost (SoC/LB vs LNS2) | PAR s (LNS2) |",
         "|---|---|---|---|---|---|---|---|"]
    for k, c in sorted(cells().items(), key=lambda kv: (SETTINGS.index(kv[1]["setting"]), FAMS.index(kv[1]["family"]))):
        for d in DENS:
            e = c["dens"][d]
            x = e.get("vs_lns2")
            if x is None:
                continue
            L.append(f"| {c['setting']} {FN[c['family']]} | {d} | {p(e['output'])} | {p(x['lns2'])} | {pp(x['diff'])} "
                     f"[{pp(x['diff_ci'][0])}, {pp(x['diff_ci'][1])}] | {pv(x['p'])} | {x['cost']:.2f} | "
                     f"{e['par']:.0f} ({x['par_lns2']:.0f}) |")
    return L


def t_by_fleet():
    L = ["| cell | fleet size | solvable sets | output | tuned pp_pibt | LNS2 (tuned) |", "|---|---|---|---|---|---|"]
    for k, c in sorted(cells().items(), key=lambda kv: (SETTINGS.index(kv[1]["setting"]), FAMS.index(kv[1]["family"]))):
        if c["family"] == "pp_pibt":
            continue
        for b, x in c["dens"]["target"].get("by_fleet", {}).items():
            L.append(f"| {c['setting']} {FN[c['family']]} | {b.replace('-999', '+').replace('81+', '81 or more')} | {x['n']} | "
                     f"{p(x['tool'])} | {p(x['ref'])} | {p(x['lns2'])} |")
    return L


def t_ablations_target():
    L = ["| comparison | setting | v1 output | variant output | difference (pp) [95% CI] | McNemar p | v1 mean of runs | "
         "variant mean of runs |", "|---|---|---|---|---|---|---|---|"]
    for k, e in N["ablations"].items():
        if "|" in k:
            name, S = k.split("|")
            x = e["target"]
            L.append(f"| {name} | {S} | {p(x['v1'])} | {p(x['variant'])} | {pp(x['diff'])} [{pp(x['diff_ci'][0])}, "
                     f"{pp(x['diff_ci'][1])}] | {pv(x['p'])} | {p(x['v1_runs_mean'])} | {p(x['variant_runs_mean'])} |")
    return L


def t_selection():
    L = ["| cell | common validation, rule's pick (of 50) | common validation, most-covering | output (rule) | "
         "output (coverage first) | test: output (rule) | test: output (coverage first) | test: runs (rule) | "
         "test: runs (most-covering) |", "|---|---|---|---|---|---|---|---|---|"]
    q = lambda xs: "/".join(f"{100 * x:.0f}" for x in xs)
    for k, c in sorted(N["cells"].items(), key=lambda kv: (kv[1]["variant"] != "v1", SETTINGS.index(kv[1]["setting"]),
                                                          FAMS.index(kv[1]["family"]))):
        v = N["common_validation"][k]
        progs = v.get("programs", [])
        runs = sorted({x["run"] for x in progs})
        val = lambda role: "/".join(str(next((x["solved"] for x in progs if x["run"] == r and role in x["roles"]), "?"))
                                      for r in runs) if progs else "–"
        e = c["dens"]["target"]
        name = (c["variant"].replace("v1", "") + " " if c["variant"] != "v1" else "") + f"{c['setting']} {FN[c['family']]}"
        L.append(f"| {name.strip()} | {val('chosen')} | {val('most-covering')} | r{v['rule'][-1]} | r{v['cov'][-1]} | "
                 f"{p(e['output'])} | {p(e['cov_output'])} | {q(e['runs'])} | {q(e['cov_runs'])} |")
    return L


def t_held_out():
    q = lambda d: f"{100 * d['tool']:.0f} / {100 * d['ref']:.0f}"
    L = ["| cell | training map types | held-out map types | trained structures* | held-out structure* |",
         "|---|---|---|---|---|"]
    for k, c in sorted(cells().items(), key=lambda kv: (SETTINGS.index(kv[1]["setting"]), FAMS.index(kv[1]["family"]))):
        h, g = c["held_out_maps"], c["held_out_structure"]
        L.append(f"| {c['setting']} {FN[c['family']]} | {q(h['training'])} | {q(h['held_out'])} | {q(g['training'])} | "
                 f"{q(g['held_out'])} |")
    return L


def t_ablations():
    L = ["| comparison | setting | density | v1 output | variant output | difference (pp) [95% CI] | McNemar p | "
         "v1 mean of runs | variant mean of runs |", "|---|---|---|---|---|---|---|---|---|"]
    for k, e in N["ablations"].items():
        if "|" not in k:
            continue
        name, S = k.split("|")
        for d in DENS:
            x = e[d]
            L.append(f"| {name} | {S} | {d} | {p(x['v1'])} | {p(x['variant'])} | {pp(x['diff'])} [{pp(x['diff_ci'][0])}, "
                     f"{pp(x['diff_ci'][1])}] | {pv(x['p'])} | {p(x['v1_runs_mean'])} | {p(x['variant_runs_mean'])} |")
    return L


def t_cost():
    L = ["| cell | rounds (3 runs) | Claude calls | output tokens | API-equivalent $ | LLM hours | wall hours |",
         "|---|---|---|---|---|---|---|"]
    tot = {"claude_calls": 0, "output_tokens": 0, "api_equiv_usd": 0, "llm_hours": 0, "wall_hours": 0}
    nruns = 0
    for k, c in sorted(N["cells"].items(), key=lambda kv: (kv[1]["variant"] != "v1", SETTINGS.index(kv[1]["setting"]),
                                                          FAMS.index(kv[1]["family"]))):
        t = c["tool_cost"]
        nruns += len(c["rounds"])
        for x in tot:
            tot[x] += t[x]
        L.append(f"| {k} | {', '.join(map(str, c['rounds']))} | {t['claude_calls']:.0f} | {t['output_tokens'] / 1e6:.1f} M | "
                 f"{t['api_equiv_usd']:.0f} | {t['llm_hours']:.1f} | {t['wall_hours']:.1f} |")
    L.append(f"| **all {nruns} runs** | | {tot['claude_calls']:.0f} | {tot['output_tokens'] / 1e6:.1f} M | "
             f"{tot['api_equiv_usd']:.0f} | {tot['llm_hours']:.1f} | {tot['wall_hours']:.1f} |")
    return L


def t_noise():
    L = ["| setting | program | original test | retest | difference (pp) | task sets that flip | McNemar p | sets |",
         "|---|---|---|---|---|---|---|---|"]
    for k, e in sorted(N["noise"].items()):
        S, row = k.split("|")
        L.append(f"| {S} | {row} | {p(e['first'])} | {p(e['second'])} | {pp(e['diff'])} | {p(e['flip_rate'])} | "
                 f"{pv(e['p'])} | {e['n']} |")
    return L


def t_programs():
    L = ["| run | target | operator | round | lines | `.path(` | `add_path` | `hold` |", "|---|---|---|---|---|---|---|---|"]
    for k, c in sorted(cells().items(), key=lambda kv: (SETTINGS.index(kv[1]["setting"]), FAMS.index(kv[1]["family"]))):
        for q in c["programs"]:
            L.append(f"| {q['run']}{' (output)' if q['is_output'] else ''} | {p(q['target_share'])} | {q['operator']} | "
                     f"{q['generation']} | {q['loc']} | {q['table_path']} | {q['add_path']} | {q['hold']} |")
    return L


def programs_md():
    """Every v1 run's chosen program with its full design note (docs/analysis_v1/programs.md)."""
    L = ["# The program chosen in each v1 run, with its design note", "",
         "Generated by `framework/scripts/analysis/v1_tables.py` from `docs/analysis_v1/numbers.json`. Target: solved "
         "share of solvable target-density test sets. The full source is in `data/v1/runs/<run>/designer.json.gz`.", ""]
    for k, c in sorted(N["cells"].items(), key=lambda kv: (kv[1]["variant"] != "v1", SETTINGS.index(kv[1]["setting"]),
                                                          FAMS.index(kv[1]["family"]))):
        for q in c["programs"]:
            L += [f"## {q['run']}{' (the output)' if q['is_output'] else ''}", "",
                  f"Target {p(q['target_share'])}; operator {q['operator']}, round {q['generation']}; {q['loc']} lines; "
                  f"key `{q['key']}`.", "", q["idea"].strip(), ""]
    return L


def t_best_of_k():
    L = ["| cell | tuned pp_pibt | k = 1 | k = 2 | k = 3 | Claude calls (k = 1 / 2 / 3) | pick beats tuned pp_pibt (k = 1 / 2 / 3) |",
         "|---|---|---|---|---|---|---|"]
    for k, c in sorted(cells().items(), key=lambda kv: (SETTINGS.index(kv[1]["setting"]), FAMS.index(kv[1]["family"]))):
        e = N["best_of_k"][k]
        calls = " / ".join(f"{e[x]['calls']:.0f}" for x in "123")
        L.append(f"| {c['setting']} {FN[c['family']]} | {p(c['dens']['target']['ref'])} | "
                 + " | ".join(p(e[x]["share"]) for x in "123") + f" | {calls} | "
                 + " / ".join(p(e[x]["beats_ref"]) for x in "123") + " |")
    return L


def t_lamapf_dec():
    if "lamapf_dec_sample" not in N:
        return ["(not run yet)"]
    labs = sorted(next(iter(N["lamapf_dec_sample"].values()))["solvers"])
    L = ["| density | instances (solvable) | " + " | ".join(labs) + " | tuned pp_pibt | tool: PIBT |",
         "|---|---|" + "---|" * (len(labs) + 2)]
    for d in DENS:
        e = N["lamapf_dec_sample"].get(d)
        if not e:
            continue
        cell = lambda v: (f"{v['solved']} ({v['memory_cap']} mem, {v['timeout']} t/o; level {v['largest_level_median']:g} "
                      f"of {v['with_levels']})" if v["largest_level_median"] is not None else
                      f"{v['solved']} ({v['memory_cap']} mem, {v['timeout']} t/o)")
        L.append(f"| {d} | {e['instances']} ({e['solvable']}) | " + " | ".join(cell(e["solvers"][l]) for l in labs)
                 + f" | {e['tuned pp_pibt']} | {e['tool PIBT']} |")
    return L


def t_never():
    L = ["| setting | never solved (target) | map types with the most never-solved sets |", "|---|---|---|"]
    for S in SETTINGS:
        t = N["settings"][S]["target"]
        by = {}
        for k, (nv, n) in t["never_by"].items():
            mt = k.split("|")[0]
            a = by.setdefault(mt, [0, 0])
            a[0] += nv
            a[1] += n
        top = sorted(by.items(), key=lambda kv: -kv[1][0] / kv[1][1])[:3]
        L.append(f"| {S} | {p(t['never'])} | " + ", ".join(f"{mt} {p(a / b)}" for mt, (a, b) in top) + " |")
    return L


def t_volatility():
    L = ["| cell | champion changes per run | returns to an earlier champion | rule's pick = final champion | "
         "rule's pick was a champion |", "|---|---|---|---|---|"]
    by = {}
    for r, v in N["runs"].items():
        by.setdefault(v["cell"], []).append(v)
    for cell in sorted(by, key=lambda c: (not c.startswith("v1-"), c)):
        vs = by[cell]
        L.append(f"| {cell} | {', '.join(str(v['champion_changes']) + '/' + str(v['rounds']) for v in vs)} | "
                 f"{sum(v['returns'] for v in vs)} | {sum(v['chosen_is_final_champion'] for v in vs)} of {len(vs)} | "
                 f"{sum(v['chosen_was_champion'] for v in vs)} of {len(vs)} |")
    return L


def strings():
    """Numbers quoted in the report's prose ({{s:name}} in docs/analysis_v1/report.template.md)."""
    pib = [N["cells"][f"v1-{S}-pibt"]["dens"]["target"] for S in SETTINGS]
    rng = lambda xs, f: f"{f(min(xs))}–{f(max(xs))}"
    sel = [c["selection"] for c in N["cells"].values()]
    noise = list(N["noise"].values())
    t = N["tool_cost"]
    out = {"pibt_target_range": rng([e["output"] for e in pib], p), "ref_target_range": rng([e["ref"] for e in pib], p),
           "pibt_gain_range": f"{100 * min(e['diff_ref'] for e in pib):+.0f} to {100 * max(e['diff_ref'] for e in pib):+.0f}",
           "pick_best_count": str(sum(x["pick_is_test_best"] for x in sel)),
           "max_regret": f"{100 * max(x['regret'] for x in sel):.1f}",
           "calls": f"{t['claude_calls']:,.0f}", "usd": f"${t['api_equiv_usd']:,.0f}", "llm_h": f"{t['llm_hours']:.0f}",
           "wall_h": f"{t['wall_hours']:.0f}"}
    sl = [c["selection"] for c in N["cells"].values()]
    wide = [x for x in sl if x["val_margin"] >= 4]
    out["wide_margin"] = f"{len(wide)}"
    out["wide_margin_hits"] = f"{sum(x['pick_is_test_best'] for x in wide)}"
    out["miss_max_margin"] = str(max(x["val_margin"] for x in sl if not x["pick_is_test_best"]))
    out["miss_count"] = str(sum(not x["pick_is_test_best"] for x in sl))
    better = [x for x in sl if x["cov_minus_rule_p"] < 0.05 and x["cov_minus_rule"] > 0]
    worse = [x for x in sl if x["cov_minus_rule_p"] < 0.05 and x["cov_minus_rule"] < 0]
    out["cov_better"], out["cov_worse"] = str(len(better)), str(len(worse))
    out["cov_same"] = str(len(sl) - len(better) - len(worse))
    beats = [S for S, e in zip(SETTINGS, pib) if e["runs_mean"] > e["ref"]]
    out["pibt_mean_beats"] = f"{len(beats)} of 5 settings ({', '.join(beats)})"
    out["pibt_worst_below"] = str(sum(min(e["runs"]) < e["ref"] for e in pib))
    out["pibt_runs_mean_range"] = rng([e["runs_mean"] for e in pib], p)
    out["n_cells"] = str(len(sel))
    rr = [r for r in N["runs"].values() if r["cell"] in N["cells"]]          # runs of finished cells only
    out["vol_runs"] = str(len(rr))
    out["vol_changes_mean"] = f"{np.mean([r['champion_changes'] for r in rr]):.0f}"
    out["vol_returns"] = str(sum(r["returns"] for r in rr))
    out["vol_final"] = str(sum(r["chosen_is_final_champion"] for r in rr))
    x = N["extension"]
    out["ext_runs"], out["ext_extended"], out["ext_picks"] = str(x["runs"]), str(x["extended"]), str(x["pick_from_extension"])
    # runs whose frozen-rule pick and most-covering program differ: which solves more common validation sets
    cmp_ = []
    for v in N["common_validation"].values():
        by = {}
        for q in v["programs"]:
            for role in q["roles"]:
                by.setdefault(q["run"], {})[role] = (q["key"], q["solved"])
        for r, x in by.items():
            if "chosen" in x and "most-covering" in x and x["chosen"][0] != x["most-covering"][0]:
                cmp_.append(x["most-covering"][1] - x["chosen"][1])
    out["rule_diff_runs"] = str(len(cmp_))
    out["cov_val_more"] = str(sum(d > 0 for d in cmp_))
    out["cov_val_fewer"] = str(sum(d < 0 for d in cmp_))
    out["cov_val_same"] = str(sum(d == 0 for d in cmp_))
    out["gen_spearman"] = f"{N['chosen_programs']['generation_vs_share_spearman']:.2f}"
    out["inrun_spearman"] = f"{N['inrun_vs_test']['spearman']:.2f}"
    out["n_runs"] = f"{t['runs']:.0f}"
    ev = [e for k, e in N["noise"].items() if "pp_pibt" not in k]
    out["noise_evolved_same"] = f"{sum(round(e['n'] * (1 - e['flip_rate'])) for e in ev):,} of {sum(e['n'] for e in ev):,}"
    if noise:
        out["noise_range"] = f"{100 * min(e['diff'] for e in noise):+.0f} to {100 * max(e['diff'] for e in noise):+.0f} points"
        out["flip_range"] = rng([e["flip_rate"] for e in noise], p)
    return out


def main():
    out = []
    for name, f in (("main", t_main), ("vs_ref", t_vs_ref), ("vs_ref_target", t_vs_ref_target), ("vs_lns2", t_vs_lns2), ("by_fleet", t_by_fleet), ("selection", t_selection),
                    ("held_out", t_held_out), ("ablations", t_ablations), ("ablations_target", t_ablations_target), ("cost", t_cost), ("noise", t_noise), ("programs", t_programs),
                    ("never", t_never), ("best_of_k", t_best_of_k), ("lamapf_dec", t_lamapf_dec), ("volatility", t_volatility)):
        out += [f"## {name}", ""] + f() + [""]
    (ROOT / "docs" / "analysis_v1" / "programs.md").write_text("\n".join(programs_md()))
    path = ROOT / "docs" / "analysis_v1" / "tables.md"
    path.write_text("\n".join(out))
    print(f"wrote {path}")
    tpl = ROOT / "docs" / "analysis_v1" / "report.template.md"
    if tpl.exists():
        tables = {}
        for block in "\n".join(out).split("## ")[1:]:
            name, _, body = block.partition("\n")
            tables[name.strip()] = body.strip()
        S = strings()
        text = re.sub(r"\{\{table:(\w+)\}\}", lambda m: tables[m.group(1)], tpl.read_text())
        text = re.sub(r"\{\{s:(\w+)\}\}", lambda m: S.get(m.group(1), "**[pending]**"), text)
        report = ROOT / "docs" / "analysis_v1.md"
        report.write_text(text)
        print(f"wrote {report}; pending: {text.count('[pending]')}")


if __name__ == "__main__":
    main()
