#!/usr/bin/env python3
"""Figures of the recipe-v1 analysis (docs/analysis_v1.md), from docs/analysis_v1/numbers.json (written by
scripts/analysis/v1_analysis.py). Static, light mode, for the PDF and the Markdown report. Needs matplotlib.

    python3 scripts/analysis/v1_figures.py      # writes docs/figures/analysis_v1/F*.svg and .png

Colours (validated palette, all pairs pass for colour-vision deficiency; aqua has low contrast on white, so every
aqua mark is also labelled): blue, orange, aqua for categories in that fixed order; one blue ramp for ordered
levels; blue-to-red through a grey midpoint for signed differences.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
N = json.loads((ROOT / "docs" / "analysis_v1" / "numbers.json").read_text())
OUT = ROOT / "docs" / "figures" / "analysis_v1"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMP = {"low": "#86b6ef", "target": "#2a78d6", "high": "#104281"}
RED, MID = "#e34948", "#f0efec"
INK, INK2, MUTED, GRID, BASE, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
FAM = {"pibt": BLUE, "lacam": ORANGE, "pp_pibt": AQUA}
FAMNAME = {"pibt": "PIBT", "lacam": "LaCAM", "pp_pibt": "pp_pibt"}
SETTINGS = ("S1", "S2", "S3", "R", "H")
DENS = ("low", "target", "high")
BNAME = {"pp_pibt-tuned": "tuned pp_pibt", "pp": "PP", "port-pibt": "PIBT port", "port-lacam": "LaCAM port",
         "md-pibt": "MD-PIBT (published)", "la-cbs": "LA-CBS (published)", "la-cbsh2rtc": "LA-CBSH2-RTC (published)",
         "la-lacam": "LA-LaCAM (published)", "port-pibt-tuned": "PIBT port, tuned", "lns2-tuned": "LNS2 (tuned)"}

plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.labelsize": 9, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2,
    "svg.fonttype": "none", "pdf.fonttype": 42, "text.color": INK})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")          # for the paper (AAAI: TrueType fonts embedded)
    plt.close(fig)


def pct(ax, axis="x"):
    f = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(f)


def main_cells():
    return {k: v for k, v in N["cells"].items() if v["variant"] == "v1"}


# ---------------------------------------------------------------------------------------- F1 main results (target)
def f1():
    ROWS = [("tool: PIBT", "pibt", BLUE), ("tool: LaCAM", "lacam", ORANGE), ("tool: pp_pibt", "pp_pibt", AQUA),
            ("tuned pp_pibt", "pp_pibt-tuned", INK2), ("LNS2 (tuned)", "lns2-tuned", INK2), ("PP", "pp", MUTED)]
    MARK = {"lns2-tuned": "s"}
    fig, ax = plt.subplots(figsize=(6.7, 3.0))
    off = np.linspace(-0.33, 0.33, len(ROWS))
    for g, S in enumerate(SETTINGS):
        b = N["settings"][S]["target"]["baselines"]
        fams = {c["family"]: c["dens"]["target"] for c in main_cells().values() if c["setting"] == S}
        for (lab, key, col), dx in zip(ROWS, off):
            if key in fams:
                v, ci = fams[key]["output"], fams[key]["output_ci"]
            elif key in b:
                v, ci = b[key]["share"], b[key]["ci"]
            else:
                continue
            ax.plot([g + dx] * 2, ci, color=col, lw=1.4)
            ax.plot(g + dx, v, MARK.get(key, "o"), color=col, ms=6 if key in fams else 5, mec=SURF, mew=1, zorder=3)
        if g:
            ax.axvline(g - 0.5, color=GRID, lw=0.8)
    h, l = [], []
    for lab, key, col in ROWS:
        h.append(plt.Line2D([], [], marker=MARK.get(key, "o"), ls="", color=col, ms=5.5))
        l.append(lab)
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=6, fontsize=7, handletextpad=0.2,
              columnspacing=0.8)
    ax.set_xticks(range(len(SETTINGS)))
    ax.set_xticklabels(SETTINGS, fontsize=9, fontweight="bold")
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.5, len(SETTINGS) - 0.5)
    ax.set_ylim(0, 1)
    pct(ax, "y")
    ax.set_ylabel("solved (of solvable)")
    fig.tight_layout()
    save(fig, "F1_main_target")


# ---------------------------------------------------------------------------------------- F2 density
def f2():
    fig, axes = plt.subplots(1, 5, figsize=(6.7, 2.3), sharey=True)
    x = np.arange(3)
    for ax, S in zip(axes, SETTINGS):
        for cell, c in sorted(main_cells().items(), key=lambda kv: kv[1]["family"] != "pibt"):
            if c["setting"] == S and c["family"] in ("pibt", "lacam"):
                v = [c["dens"][d]["output"] for d in DENS]
                ax.plot(x, v, "-o", color=FAM[c["family"]], ms=4.5, lw=1.6, mec=SURF, mew=0.8, label=f"tool: {FAMNAME[c['family']]}")
        r = [N["settings"][S][d]["baselines"]["pp_pibt-tuned"]["share"] for d in DENS]
        ax.plot(x, r, "--o", color=INK2, ms=4, lw=1.3, mec=SURF, mew=0.8, label="tuned pp_pibt")
        ax.set_xticks(x)
        ax.set_xticklabels(["low", "tgt", "high"], fontsize=7)
        ax.set_xlim(-0.3, 2.3)
        ax.set_ylim(0, 1)
        pct(ax, "y")
        ax.set_title(S)
    axes[0].set_ylabel("solved (of solvable)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1), fontsize=7.5)
    fig.tight_layout(w_pad=0.3)
    save(fig, "F2_density")


# ---------------------------------------------------------------------------------------- F3 cost vs coverage
def f3():
    fig, ax = plt.subplots(figsize=(6.7, 3.6))
    for cell, c in main_cells().items():
        t = c["dens"]["target"]
        ax.plot(t["diff_ref"], t["cost"], "o", color=FAM[c["family"]], ms=8, mec=SURF, mew=1.5, zorder=3)
        if c["family"] != "pp_pibt":
            ax.annotate(c["setting"], (t["diff_ref"], t["cost"]), xytext=(5, 4), textcoords="offset points",
                        fontsize=7.5, color=INK2)
    ax.text(0.02, 0.85, "pp_pibt: S1, S2, S3, H", fontsize=7.5, color=INK2, ha="center")
    ax.axvline(0, color=BASE, lw=1, zorder=1)
    ax.axhline(1, color=BASE, lw=1, zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(0.75, 30)
    ax.set_yticks([0.8, 1, 1.5, 2, 5, 10, 20])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:+.0f}"))
    ax.set_xlabel("coverage gain over tuned pp_pibt (percentage points, target density)")
    ax.set_ylabel("SoC/LB relative to tuned pp_pibt\n(on sets both solve; log scale)")
    for f, col in FAM.items():
        ax.plot([], [], "o", color=col, ms=7, label=f"tool: {FAMNAME[f]}")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, "F3_cost_coverage")


# ---------------------------------------------------------------------------------------- F4 heatmaps
def f4():
    from matplotlib.patches import Rectangle
    cmap = LinearSegmentedColormap.from_list("div", [RED, MID, BLUE])
    norm = TwoSlopeNorm(vcenter=0, vmin=-0.6, vmax=0.6)
    bds = {S: N["cells"][f"v1-{S}-pibt"]["breakdown"] for S in SETTINGS}
    types = sorted({k.split("|")[0] for bd in bds.values() for k in bd})
    structs = sorted({k.split("|")[1] for bd in bds.values() for k in bd}, key=lambda s: (s != "random", s))
    fig, grid = plt.subplots(2, 3, figsize=(6.7, 6.4))
    axes = grid.flat
    for ax, S in zip(axes, SETTINGS):
        M = np.full((len(types), len(structs)), np.nan)
        for k, v in bds[S].items():
            mt, st = k.split("|")
            M[types.index(mt), structs.index(st)] = v["tool"] - v["ref"]
        im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(types)):
            for j in range(len(structs)):
                if np.isnan(M[i, j]):
                    ax.text(j, i, "–", ha="center", va="center", fontsize=7, color=MUTED)
                else:
                    ax.text(j, i, f"{M[i, j] * 100:+.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if abs(M[i, j]) > 0.4 else INK)
        for t in HELD[S]:
            ax.add_patch(Rectangle((-0.5, types.index(t) - 0.5), len(structs), 1, fill=False, ec=INK, lw=1.2))
        ax.set_xticks(range(len(structs)))
        ax.set_xticklabels([s.split("@")[0] for s in structs], rotation=35, ha="right", fontsize=7)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(S)
        ax.set_yticks(range(len(types)))
        ax.set_yticklabels(types if S in ("S1", "R") else [], fontsize=7)
    grid[1, 2].axis("off")
    cb = fig.colorbar(im, ax=grid[1, 2], orientation="horizontal", fraction=0.08, pad=0.0, aspect=12, anchor=(0.5, 0.7))
    cb.set_label("tool (PIBT) − tuned pp_pibt\n(percentage points)", fontsize=7.5)
    cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:+.0f}"))
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout(h_pad=1.0, w_pad=0.5)
    cb.outline.set_visible(False)
    save(fig, "F4_where_heatmap")


HELD = {"S1": {"warehouse-tight", "scatter"}, "R": {"warehouse-tight", "scatter"}, "S2": {"rooms", "scatter"},
        "S3": {"rooms", "scatter"}, "H": {"rooms", "scatter"}}


# ---------------------------------------------------------------------------------------- F5 run spread
def f5():
    cells = sorted(N["cells"].items(), key=lambda kv: (kv[1]["variant"] != "v1", SETTINGS.index(kv[1]["setting"]),
                                                       ["pibt", "lacam", "pp_pibt"].index(kv[1]["family"])))
    fig, ax = plt.subplots(figsize=(6.7, 5.4))
    y = np.arange(len(cells))[::-1]
    for yi, (cell, c) in zip(y, cells):
        t = c["dens"]["target"]
        ax.plot([min(t["runs"]), max(t["runs"])], [yi, yi], color=GRID, lw=3, solid_capstyle="round", zorder=1)
        ax.plot(t["runs"], [yi] * 3, "o", color=MUTED, ms=5, zorder=2)
        ax.plot(t["output"], yi, "o", ms=9, mfc="none", mec=BLUE, mew=2, zorder=3)
        ax.plot(t["ref"], yi, "|", color=ORANGE, ms=11, mew=2, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([c.replace("v1-", "").replace("v1+", "+") for c, _ in cells], fontsize=7.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1)
    pct(ax)
    ax.set_xlabel("solved (of solvable), target density")
    ax.plot([], [], "o", color=MUTED, ms=5, label="each run's program (frozen rule)")
    ax.plot([], [], "o", ms=9, mfc="none", mec=BLUE, mew=2, label="the tool's output (picked on common validation)")
    ax.plot([], [], "|", color=ORANGE, ms=11, mew=2, label="tuned pp_pibt")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.12), ncol=2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "F5_run_spread")


# ---------------------------------------------------------------------------------------- F6 budget curve
def f6():
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.5), sharey=True)
    for ax, (cell, cv) in zip(axes, N["curve"].items()):
        runs = sorted({p["run"] for p in cv["points"]})
        for r, col in zip(runs, (BLUE, ORANGE, AQUA)):
            pts = [p for p in cv["points"] if p["run"] == r]
            ax.plot([p["rounds"] for p in pts], [p["share"] for p in pts], "-o", color=col, ms=3.5, lw=1.5, mec=SURF, mew=0.6,
                    label=f"run {r[-1]}")
            ch = cv["chosen"][r]
            ax.plot(ch["rounds"] + 0.35, ch["share"], "D", color=col, ms=5, mec=INK, mew=0.7, zorder=4)
        ref = N["settings"][cell.split("-")[1]]["target"]["baselines"]["pp_pibt-tuned"]["share"]
        ax.axhline(ref, color=INK2, lw=1, ls=(0, (3, 2)))
        ax.text(20.5, ref + 0.02, "tuned pp_pibt", fontsize=6.5, color=INK2, ha="right")
        ax.set_title(cell.replace("v1-", "").replace("-", " "))
        ax.set_xlabel("round", fontsize=8)
        ax.set_ylim(0, 1)
        pct(ax, "y")
        ax.set_xticks([2, 6, 10, 14, 18])
        ax.set_xlim(1, 21)
    axes[0].set_ylabel("solved (of solvable), target")
    axes[0].plot([], [], "D", color=MUTED, mec=INK, mew=0.8, label="the run's chosen program, at its final round")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.12), fontsize=7)
    fig.tight_layout()
    save(fig, "F6_budget_curve")


# ---------------------------------------------------------------------------------------- F7 ablations
def f7():
    rows = [k for k in N["ablations"] if "|" in k]
    fig, ax = plt.subplots(figsize=(6.7, 3.2))
    y = np.arange(len(rows))[::-1]
    for yi, k in zip(y, rows):
        for j, d in enumerate(DENS):
            e = N["ablations"][k][d]
            yy = yi + (1 - j) * 0.22
            ax.plot(e["diff_ci"], [yy, yy], color=RAMP[d], lw=1.5)
            ax.plot(e["diff"], yy, "o", color=RAMP[d], ms=5.5, mec=SURF, mew=1, label=d if yi == y[0] else None)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([k.replace("|", ", ") for k in rows], fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:+.0f}"))
    ax.set_xlabel("variant's output − v1's output, solved share (pp, paired 95% CI)")
    ax.legend(title="density", loc="lower center", fontsize=7.5, title_fontsize=7.5)
    fig.tight_layout()
    save(fig, "F7_ablations")


# ---------------------------------------------------------------------------------------- F8 solvability
def f8():
    fig, ax = plt.subplots(figsize=(6.7, 2.8))
    labels, x = [], []
    i = 0
    for S in SETTINGS:
        for d in DENS:
            e = N["settings"][S][d]
            ax.bar(i, e["within"], color=RAMP["high"], width=0.8, edgecolor=SURF, lw=1)
            ax.bar(i, e["long_only"], bottom=e["within"], color=RAMP["low"], width=0.8, edgecolor=SURF, lw=1)
            ax.bar(i, e["never"], bottom=e["within"] + e["long_only"], color=GRID, width=0.8, edgecolor=SURF, lw=1)
            labels.append(d)
            x.append(i)
            i += 1
        i += 0.6
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7, rotation=90)
    for k, S in enumerate(SETTINGS):
        ax.text(np.mean(x[3 * k:3 * k + 3]), -0.3, S, ha="center", fontsize=9, fontweight="bold",
                transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 1)
    pct(ax, "y")
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("share of test task sets")
    from matplotlib.patches import Patch
    ax.legend([Patch(color=RAMP["high"]), Patch(color=RAMP["low"]), Patch(color=GRID)],
              ["solved within 120 s by some row", "only with 600 s", "never solved"], loc="upper center",
              bbox_to_anchor=(0.5, 1.2), ncol=3, fontsize=7.5)
    fig.tight_layout()
    save(fig, "F8_solvability")


# ---------------------------------------------------------------------------------------- F9 noise
def f9():
    if not N["noise"]:
        return
    rows = sorted(N["noise"].items())
    fig, ax = plt.subplots(figsize=(6.7, 2.6))
    y = np.arange(len(rows))[::-1]
    for yi, (k, e) in zip(y, rows):
        ax.plot([e["first"], e["second"]], [yi, yi], color=GRID, lw=3, zorder=1)
        ax.plot(e["first"], yi, "o", ms=10, mfc="none", mec=BLUE, mew=2, zorder=2)
        ax.plot(e["second"], yi, "o", color=ORANGE, ms=5, zorder=3)
        ax.text(1.01, yi, f"{e['flip_rate']:.0%} of sets flip", va="center", fontsize=7, color=INK2,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(y)
    ax.set_yticklabels([k.replace("|", ": ").replace("pp_pibt-tuned", "tuned pp_pibt") for k, _ in rows], fontsize=7.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1)
    pct(ax)
    ax.set_xlabel("solved (of all target test sets)")
    ax.plot([], [], "o", ms=9, mfc="none", mec=BLUE, mew=2, label="original test")
    ax.plot([], [], "o", ms=5, color=ORANGE, label="retest")
    ax.legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    save(fig, "F9_noise")


# ---------------------------------------------------------------------------------------- F10 best of k runs
def f10():
    fig, axes = plt.subplots(1, 5, figsize=(6.7, 2.4), sharey=True)
    for ax, S in zip(axes, SETTINGS):
        for cell, c in sorted(main_cells().items(), key=lambda kv: ["pibt", "lacam", "pp_pibt"].index(kv[1]["family"])):
            if c["setting"] != S:
                continue
            e = N["best_of_k"][cell]
            ax.plot([1, 2, 3], [e[k]["share"] for k in "123"], "-o", color=FAM[c["family"]], ms=4.5, lw=1.6, mec=SURF,
                    mew=0.8, label=f"tool: {FAMNAME[c['family']]}")
        ax.axhline(N["settings"][S]["target"]["baselines"]["pp_pibt-tuned"]["share"], color=INK2, lw=1.2,
                   ls=(0, (3, 2)), label="tuned pp_pibt")
        ax.set_xticks([1, 2, 3])
        ax.set_xlim(0.7, 3.3)
        ax.set_ylim(0, 1)
        pct(ax, "y")
        ax.set_title(S)
        ax.set_xlabel("runs (k)", fontsize=7.5)
    axes[0].set_ylabel("solved (of solvable), target")
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index(x) for x in ("tool: PIBT", "tool: LaCAM", "tool: pp_pibt", "tuned pp_pibt")]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.1),
               fontsize=7.5)
    fig.tight_layout(w_pad=0.3)
    save(fig, "F10_best_of_k")


if __name__ == "__main__":
    for f in (f1, f2, f3, f4, f5, f6, f7, f8, f9, f10):
        f()
    print(f"wrote {OUT}")
