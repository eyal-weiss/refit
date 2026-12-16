"""Paired comparisons of two programs on the same task sets (protocol §5).

Records are the evaluator's run records (one per program and task set). Coverage: McNemar on
the discordant pairs. Cost: the sum of costs (SoC) on the task sets both programs solve, as a
ratio to the reference (below 1 = cheaper), with a Wilcoxon signed-rank test on the differences.
"""
from __future__ import annotations

import math
import statistics
from typing import Dict, Iterable, List, Optional

from scipy.stats import binomtest, wilcoxon


def solved(rec: Optional[dict]) -> bool:
    return rec is not None and rec.get("status") == "solved" and bool(rec.get("valid"))


def mcnemar(a: Dict[str, dict], b: Dict[str, dict], ids: Iterable[str]) -> dict:
    ids = list(ids)
    only_a = sum(solved(a.get(i)) and not solved(b.get(i)) for i in ids)
    only_b = sum(solved(b.get(i)) and not solved(a.get(i)) for i in ids)
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"only_a": only_a, "only_b": only_b, "p": p}


def _wilcoxon(diffs: List[float]) -> float:
    nz = [d for d in diffs if d]
    if len(nz) < 6:
        return float("nan")
    try:
        return float(wilcoxon(nz).pvalue)
    except ValueError:
        return float("nan")


def paired_cost(a: Dict[str, dict], ref: Dict[str, dict], ids: Iterable[str]) -> dict:
    """SoC of `a` relative to `ref` on the task sets both solve."""
    both = [i for i in ids if solved(a.get(i)) and solved(ref.get(i)) and ref[i].get("soc")]
    ratios = [a[i]["soc"] / ref[i]["soc"] for i in both]
    diffs = [a[i]["soc"] - ref[i]["soc"] for i in both]
    return {"n": len(both),
            "median_ratio": statistics.median(ratios) if ratios else float("nan"),
            "mean_ratio": statistics.fmean(ratios) if ratios else float("nan"),
            "geomean_ratio": math.exp(statistics.fmean(math.log(r) for r in ratios)) if ratios else float("nan"),
            "cheaper": sum(d < 0 for d in diffs), "equal": sum(d == 0 for d in diffs),
            "costlier": sum(d > 0 for d in diffs), "p": _wilcoxon(diffs)}


def soc_over_lb(recs: Dict[str, dict], ids: Iterable[str]) -> float:
    vals = [recs[i]["soc"] / recs[i]["lb"] for i in ids if solved(recs.get(i)) and recs[i].get("lb")]
    return statistics.fmean(vals) if vals else float("nan")


def suboptimality(runs: Dict[str, Dict[str, dict]], ids: Iterable[str]) -> dict:
    """Sum of costs normalised by the lower bound (each agent's shortest path alone, turns included), on the task
    sets that every program in `runs` solves, so that no program is judged on easier sets than another.
    Returns {"n": sets, label: {"mean", "median"}}. The bound is loose for large turning agents, so values above 1
    mix sub-optimality with the gap between bound and optimum."""
    both = [i for i in ids if all(solved(r.get(i)) and r[i].get("lb") for r in runs.values())]
    out = {"n": len(both)}
    for lab, r in runs.items():
        v = [r[i]["soc"] / r[i]["lb"] for i in both]
        out[lab] = {"mean": statistics.fmean(v) if v else float("nan"), "median": statistics.median(v) if v else float("nan")}
    return out


def paired_suboptimality(a: Dict[str, dict], ref: Dict[str, dict], ids: Iterable[str]) -> dict:
    """Mean SoC / lower bound of `a` and of `ref` on the task sets both solve: {"n", "a", "ref"}."""
    both = [i for i in ids if solved(a.get(i)) and solved(ref.get(i)) and a[i].get("lb")]
    m = lambda r: statistics.fmean(r[i]["soc"] / r[i]["lb"] for i in both) if both else float("nan")
    return {"n": len(both), "a": m(a), "ref": m(ref)}


def sub_cell(c: dict) -> str:
    """Table cell: mean SoC/LB of the program, with the reference's on the same sets in brackets."""
    return "–" if not c["n"] else f"{c['a']:.2f} ({c['ref']:.2f})"


def median_runtime(recs: Dict[str, dict], ids: Iterable[str], field: str = "runtime") -> float:
    rts = [recs[i].get(field) or 0.0 for i in ids if solved(recs.get(i))]
    return statistics.median(rts) if rts else float("nan")


def penalized_runtime(recs: Dict[str, dict], ids: Iterable[str], limit: float, field: str = "runtime") -> float:
    """Mean runtime over the task sets, with every unsolved one counted at the time limit (QD-MAPPER's CPU-runtime
    objective, arXiv 2409.06888). Use it on certified-solvable sets, so unsolvable ones do not dominate."""
    ids = list(ids)
    if not ids:
        return float("nan")
    return statistics.fmean(min(recs[i].get(field) or 0.0, limit) if solved(recs.get(i)) else limit for i in ids)


def solved_within(recs: Dict[str, dict], ids: Iterable[str], times: Iterable[float], field: str = "runtime") -> List[int]:
    """How many task sets are solved within each time in `times` (points of a solved-vs-time curve)."""
    rts = [recs[i].get(field) or 0.0 for i in ids if solved(recs.get(i))]
    return [sum(r <= t for r in rts) for t in times]


def at_goal_rate(recs: Dict[str, dict], ids: Iterable[str]) -> float:
    """Mean fraction of agents at their goals at the end (1 for solved runs): the success-rate part of QD-MAPPER's
    regularized success rate. Only planners that execute step by step report it for failed runs (PIBT, pp_pibt);
    nan if any failed run lacks it."""
    vals = []
    for i in ids:
        r = recs.get(i)
        if solved(r):
            vals.append(1.0)
        elif r is not None and r.get("at_goal") is not None and r.get("n_agents"):
            vals.append(r["at_goal"] / r["n_agents"])
        else:
            return float("nan")
    return statistics.fmean(vals) if vals else float("nan")


def cost_cell(c: dict) -> str:
    """Compact table cell: median SoC ratio (cheaper / costlier, n both solved; Wilcoxon p)."""
    if not c["n"]:
        return "–"
    return f"{c['median_ratio']:.3f} ({c['cheaper']}/{c['costlier']} of {c['n']}; p={c['p']:.2g})"
