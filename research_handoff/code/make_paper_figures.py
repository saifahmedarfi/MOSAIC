#!/usr/bin/env python
"""Vector figures for the paper, built only from the frozen analysis outputs.

Every number plotted here is read from `results/ladder_analysis.json` or
`results/payoff2_analysis.json`. Nothing is recomputed, simulated or smoothed.
Run from the handoff root:

    python code/make_paper_figures.py

Writes PDF (vector) into `paper/figures/`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Palette validated with the dataviz validator (light surface, categorical):
# all five checks PASS, worst adjacent CVD dE 13.9. Assigned in FIXED order,
# never cycled: GA family first, then the language-model family.
C = {"graph_ga": "#3A6FB0", "mol_ga": "#D4703A",
     "reinvent": "#8E5FA8", "augmented_memory": "#4E9A6A"}
ORDER = ["graph_ga", "mol_ga", "reinvent", "augmented_memory"]
LBL = {"graph_ga": "graph\\_ga", "mol_ga": "mol\\_ga",
       "reinvent": "reinvent", "augmented_memory": "augmented\\_memory"}
NICE = {"graph_ga": "graph_ga", "mol_ga": "mol_ga",
        "reinvent": "reinvent", "augmented_memory": "augmented_memory"}
INK, INK2, GRID = "#1A1A1A", "#5A5A5A", "#D8D8D8"
BUDGETS = [250, 500, 1000, 2000, 5000, 10000]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.labelcolor": INK, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "figure.facecolor": "white",
})

A = json.loads((RES / "ladder_analysis.json").read_text())
P2 = json.loads((RES / "payoff2_analysis.json").read_text())


def despine(ax, keep=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)


# --------------------------------------------------------------- figure 1
def fig_resolution_map():
    """Which (backbone, budget) cells resolve the exploration settings at all."""
    cells = A["C_RES"]["cells"]
    it = cells.items() if isinstance(cells, dict) else enumerate(cells)
    grid, degen = {}, {}
    for _, v in it:
        n = sum(1 for c in v["contrasts"].values() if c.get("resolved"))
        grid[(v["backbone"], v["budget"])] = n
        degen[(v["backbone"], v["budget"])] = v.get("n_degenerate_contrasts", 0)

    fig, ax = plt.subplots(figsize=(6.6, 2.05))
    for i, bb in enumerate(ORDER):
        y = len(ORDER) - 1 - i
        for j, B in enumerate(BUDGETS):
            n = grid.get((bb, B), 0)
            d = degen.get((bb, B), 0)
            if d == 3:
                ax.add_patch(plt.Rectangle((j - .42, y - .36), .84, .72,
                             facecolor="#F2F2F2", edgecolor="#9A9A9A",
                             linewidth=.6, linestyle=(0, (2, 1.6)), zorder=1))
                ax.text(j, y, "0/3", ha="center", va="center", fontsize=7.5,
                        color="#8A8A8A", zorder=3)
                ax.text(j, y - .60, "identical", ha="center", va="center",
                        fontsize=5.6, color="#8A8A8A", style="italic", zorder=3)
                continue
            frac = n / 3.0
            ax.add_patch(plt.Rectangle((j - .42, y - .36), .84, .72,
                         facecolor=C[bb], alpha=0.10 + 0.72 * frac,
                         edgecolor="white", linewidth=1.4, zorder=1))
            ax.text(j, y, f"{n}/3", ha="center", va="center", fontsize=7.8,
                    color="white" if frac > 0.5 else INK,
                    fontweight="bold" if n else "normal", zorder=3)

    ax.set_xticks(range(len(BUDGETS)))
    ax.set_xticklabels([f"{b:,}" for b in BUDGETS])
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([NICE[b] for b in reversed(ORDER)], fontsize=7.8)
    ax.set_xlim(-.6, len(BUDGETS) - .4)
    ax.set_ylim(-.85, len(ORDER) - .5)
    ax.set_xlabel("oracle-call budget $B$")
    ax.tick_params(length=0)
    despine(ax, keep=())
    ax.set_title("Setting contrasts resolved at $\\alpha=0.05$ (Holm, 3 per cell); "
                 "PMO's official budget is 10,000",
                 loc="left", color=INK, pad=6)
    fig.savefig(OUT / "fig1_resolution_map.pdf")
    plt.close(fig)
    return {k: v for k, v in grid.items()}


# --------------------------------------------------------------- figure 2
def fig_budget_curves():
    """A(B) for the fixed best setting, with the AICc-selected family."""
    curves = A["C_SHAPE"]["curves"]
    fam = {b: d["best_family"] for b, d in A["C_SHAPE"]["per_backbone"].items()}
    fig, ax = plt.subplots(figsize=(3.28, 2.5))
    for bb in ORDER:
        xs = [r["budget"] for r in curves if r["backbone"] == bb]
        ys = [r["auc_top10"] for r in curves if r["backbone"] == bb]
        o = np.argsort(xs)
        xs, ys = np.array(xs)[o], np.array(ys)[o]
        ax.plot(xs, ys, color=C[bb], linewidth=2.0, marker="o",
                markersize=4.0, markeredgecolor="white", markeredgewidth=1.0,
                zorder=3, label=NICE[bb])
        ax.annotate(f"{NICE[bb]} ({fam[bb]})", (xs[-1], ys[-1]),
                    textcoords="offset points", xytext=(-4, 7 if bb != "reinvent" else -11),
                    ha="right", fontsize=6.4, color=C[bb], fontweight="bold")
    ax.set_xscale("log")
    ax.set_xticks(BUDGETS)
    ax.set_xticklabels([f"{b//1000}k" if b >= 1000 else str(b) for b in BUDGETS])
    ax.set_xlabel("oracle-call budget $B$ (log scale)")
    ax.set_ylabel("AUC-top-10, best fixed setting")
    ax.grid(axis="y", color=GRID, linewidth=.5, zorder=0)
    ax.set_axisbelow(True)
    despine(ax)
    ax.legend(frameon=False, loc="upper left", fontsize=6.4, handlelength=1.4)
    fig.savefig(OUT / "fig2_budget_curves.pdf")
    plt.close(fig)
    return fam


# --------------------------------------------------------------- figure 3
def fig_probe_payoff():
    """Ceiling vs displacement for the 32 cells where a controller net exists."""
    cells = A["C_PAY"]["cells"]
    fig, ax = plt.subplots(figsize=(3.28, 2.5))
    finite = [c for c in cells
              if np.isfinite(c["predicted_displacement"])
              and c["predicted_displacement"] > 0]
    lo = min(min(c["predicted_ceiling"] for c in finite if c["predicted_ceiling"] > 0),
             min(c["predicted_displacement"] for c in finite))
    hi = max(max(c["predicted_ceiling"] for c in finite),
             max(c["predicted_displacement"] for c in finite))
    pad = [lo * 0.5, hi * 2.0]
    # The inequality forbids a win when the ceiling is below the displacement,
    # i.e. BELOW the diagonal. That is the shaded half.
    ax.fill_between(pad, [pad[0]] * 2, pad, color="#F6EDE6", zorder=0)
    ax.plot(pad, pad, color=INK2, linewidth=.9, linestyle=(0, (3, 2)), zorder=2)
    ax.text(.62, .90, "bound holds:  $G^*\\geq D$", transform=ax.transAxes,
            fontsize=6.0, color=INK2, ha="left", va="center")
    ax.text(.035, .085, "shaded: the inequality forbids a win  ($G^* < D$)",
            transform=ax.transAxes, fontsize=6.0, color="#9A5A3A",
            ha="left", va="center")
    for bb in ORDER:
        sub = [c for c in finite if c["backbone"] == bb]
        if not sub:
            continue
        x = [c["predicted_displacement"] for c in sub]
        y = [max(c["predicted_ceiling"], 1e-5) for c in sub]
        viol = [c["bound_violated"] for c in sub]
        ax.scatter([a for a, v in zip(x, viol) if v],
                   [b for b, v in zip(y, viol) if v],
                   s=26, facecolor=C[bb], edgecolor="white", linewidth=.9,
                   zorder=4, label=f"{NICE[bb]}, violated")
        ax.scatter([a for a, v in zip(x, viol) if not v],
                   [b for b, v in zip(y, viol) if not v],
                   s=30, facecolor="white", edgecolor=C[bb], linewidth=1.4,
                   zorder=4, marker="D", label=f"{NICE[bb]}, held")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(*pad); ax.set_ylim(*pad)
    ax.set_xlabel("displacement $D(B,p)$ the probe costs")
    ax.set_ylabel("hindsight ceiling $G^*(B\\!-\\!p)$")
    ax.grid(color=GRID, linewidth=.45, zorder=1)
    ax.set_axisbelow(False)
    despine(ax)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, frameon=True, framealpha=.92, edgecolor="none",
              facecolor="white", fontsize=5.6, loc="upper left",
              handlelength=1.0, labelspacing=.22, borderpad=.3)
    fig.savefig(OUT / "fig3_probe_payoff.pdf")
    plt.close(fig)
    n_viol = sum(c["bound_violated"] for c in cells)
    return len(cells), n_viol


# --------------------------------------------------------------- figure 4
def fig_floor():
    """Observed effect vs the minimum detectable difference, per contrast."""
    con = A["C_FLOOR"]["contrasts"]
    fig, ax = plt.subplots(figsize=(3.28, 2.5))
    n_deg = 0
    pts = {bb: ([], [], []) for bb in ORDER}
    for key, d in con.items():
        bb = key.split("@")[0]
        if d.get("degenerate") or d.get("mdd_at_design") is None:
            n_deg += 1
            continue
        pts[bb][0].append(d["mdd_at_design"])
        pts[bb][1].append(abs(d["observed_difference"]))
        pts[bb][2].append(bool(d["detectable_at_design"]))
    allv = [v for bb in ORDER for v in pts[bb][0] + pts[bb][1] if v > 0]
    pad = [min(allv) * .5, max(allv) * 2.0]
    ax.fill_between(pad, pad, [pad[1]] * 2, color="#EAF0F7", zorder=0)
    ax.plot(pad, pad, color=INK2, linewidth=.9, linestyle=(0, (3, 2)), zorder=2)
    ax.text(.035, .84, "shaded: detectable  ($|\\Delta| \\geq$ MDD)",
            transform=ax.transAxes, fontsize=6.0, color="#3A5A80",
            ha="left", va="center")
    ax.text(.045, .26, "below the design's floor", transform=ax.transAxes,
            fontsize=6.0, color=INK2, ha="left", va="center")
    for bb in ORDER:
        mdd, obs, det = pts[bb]
        ax.scatter([m for m, d in zip(mdd, det) if d],
                   [o for o, d in zip(obs, det) if d],
                   s=24, facecolor=C[bb], edgecolor="white", linewidth=.8,
                   zorder=4, label=NICE[bb])
        ax.scatter([m for m, d in zip(mdd, det) if not d],
                   [o for o, d in zip(obs, det) if not d],
                   s=20, facecolor="white", edgecolor=C[bb], linewidth=1.1,
                   zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(*pad); ax.set_ylim(*pad)
    ax.set_xlabel("MDD at the frozen design (9 oracles, 5 seeds)")
    ax.set_ylabel("$|$observed $\\Delta|$")
    ax.grid(color=GRID, linewidth=.45, zorder=1)
    despine(ax)
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([], [], marker="o", linestyle="none", markersize=4,
                    markerfacecolor="white", markeredgecolor=INK2,
                    label="open = below floor"))
    ax.legend(handles=h, frameon=True, framealpha=.92, edgecolor="none",
              facecolor="white", fontsize=5.6, loc="lower right",
              handlelength=1.0, labelspacing=.22, borderpad=.3)
    fig.savefig(OUT / "fig4_resolution_floor.pdf")
    plt.close(fig)
    return len(con), n_deg


# --------------------------------------------------------------- figure 5
def fig_pipeline():
    """Data flow: one run per cell, truncated to six budgets, then criteria."""
    fig, ax = plt.subplots(figsize=(6.6, 1.62))
    ax.set_xlim(0, 100); ax.set_ylim(0, 26); ax.axis("off")

    def box(x, y, w, h, text, fc="white", ec=INK2, fs=5.9, bold=False, tc=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.35,rounding_size=1.2",
                     facecolor=fc, edgecolor=ec, linewidth=.7, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=tc, zorder=3,
                fontweight="bold" if bold else "normal", linespacing=1.45)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                     mutation_scale=7, color=INK2, linewidth=.7, zorder=1,
                     shrinkA=0, shrinkB=0))

    box(0.5, 9, 20, 9,
        "frozen rule\n9 oracles, 3 settings\n5 seeds, 5 backbones",
        fc="#F4F4F6", bold=True)
    box(24.5, 9, 18, 9,
        "one run per cell\nat B = 10,000\nevery call recorded")
    box(46.5, 9, 16, 9,
        "exact truncation\nAUC recomputed at\n250 ... 10,000",
        fc="#EAF0F7")
    box(66.5, 14.5, 15.5, 7.0, "C_RES · C_SHAPE\nC_FLOOR")
    box(66.5, 4.4, 15.5, 7.0, "C_PAY · C_SCALE\nC_PAY2", fc="#F6EDE6")
    box(86, 9, 13.5, 9, "verdict\nTHEORY-FAILS", fc="#F6EDE6",
        bold=True, ec="#9A5A3A")
    for a, b in ((20.5, 24.5), (42.5, 46.5)):
        arrow(a, 13.5, b, 13.5)
    arrow(62.5, 15.0, 66.5, 17.4)
    arrow(62.5, 12.0, 66.5, 8.6)
    arrow(82, 17.4, 86, 15.0)
    arrow(82, 8.6, 86, 12.0)
    ax.text(50, 0.8, "one 10,000-call run yields all six budgets; the truncation is "
            "asserted exact to $10^{-10}$, so the ladder costs no extra oracle calls",
            ha="center", fontsize=5.9, color=INK2, style="italic")
    ax.text(74.2, 22.6, "pre-registered criteria", ha="center", fontsize=6.0,
            color=INK2, style="italic")
    fig.savefig(OUT / "fig5_pipeline.pdf")
    plt.close(fig)


if __name__ == "__main__":
    g = fig_resolution_map()
    fam = fig_budget_curves()
    n_cells, n_viol = fig_probe_payoff()
    n_con, n_deg = fig_floor()
    fig_pipeline()
    print("figures written to", OUT)
    print(f"  fig1  resolution map, {len(g)} cells")
    print(f"  fig2  budget curves, families = {fam}")
    print(f"  fig3  probe-payoff, {n_viol}/{n_cells} bound cells violated")
    print(f"  fig4  floor, {n_con} contrasts, {n_deg} degenerate/excluded")
    print("  fig5  pipeline schematic")
