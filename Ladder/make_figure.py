#!/usr/bin/env python
"""Figure 6 - the budget ladder and the Probe-Payoff Inequality.

Reads `Ladder/ladder_analysis.json` only. Three panels, left to right:

  A  the budget curve A(B), measured, with the winning fitted family
  B  the inequality: the hindsight ceiling against what a probe displaces
  C  the resolution floor: observed differences against what is detectable

Panel B is the argument. If the displacement line sits above the ceiling line,
no selector can pay at that budget, whatever it is built from.

    python Ladder/make_figure.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                        # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Ladder"))
import theory as T                        # noqa: E402

AN = ROOT / "Ladder" / "ladder_analysis.json"
OUT = ROOT / "figures_final" / "fig6_ladder_probe_payoff.png"

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#d8d8d8"
# Orange is 2.88:1 on white, below the 3:1 line, so every orange mark below
# carries a direct text label and is never identified by colour alone.


def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=3)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def log_budget_axis(ax, budgets):
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_locator(FixedLocator(budgets))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{b:,}" for b in budgets]))


def main() -> int:
    if not AN.exists():
        raise SystemExit(f"REFUSED: {AN.name} not found. Run Ladder/analyze_ladder.py.")
    a = json.loads(AN.read_text())
    shape, scale, floor = a["C_SHAPE"], a["C_SCALE"], a["C_FLOOR"]["contrasts"]
    backbones = sorted(shape["per_backbone"])
    if not backbones:
        raise SystemExit("REFUSED: no fitted curves in the analysis; nothing to draw.")
    colours = {bb: c for bb, c in zip(backbones, [BLUE, ORANGE, INK, INK2])}

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    fig.patch.set_facecolor("white")

    # ---------------------------------------------------------------- A
    ax = axes[0]
    style(ax)
    budgets = [p["budget"] for p in shape["per_backbone"][backbones[0]]["points"]]
    for bb in backbones:
        d = shape["per_backbone"][bb]
        bs = np.array([p["budget"] for p in d["points"]], dtype=float)
        ys = np.array([p["auc_top10"] for p in d["points"]], dtype=float)
        ax.plot(bs, ys, "-o", color=colours[bb], lw=2, ms=6, zorder=3,
                markeredgecolor="white", markeredgewidth=1.4)
        if d["best_family"] and d["params"]:
            fit = T.CurveFit(d["best_family"], tuple(d["params"]), 0.0, 0.0, len(bs))
            grid = np.logspace(np.log10(bs.min()), np.log10(bs.max()), 200)
            ax.plot(grid, fit.predict(grid), "--", color=colours[bb], lw=1.2,
                    alpha=0.65, zorder=2)
        ax.annotate(f"{bb}  ({d['best_family']})", xy=(bs[-1], ys[-1]),
                    xytext=(-6, 9), textcoords="offset points", ha="right",
                    fontsize=8.5, color=colours[bb], fontweight="bold")
    log_budget_axis(ax, budgets)
    ax.set_xlabel("oracle budget B (log scale)", fontsize=9, color=INK2)
    ax.set_ylabel("AUC-top-10 of the best fixed setting", fontsize=9, color=INK2)
    ax.set_title("A   The budget curve is logarithmic", fontsize=10.5,
                 color=INK, fontweight="bold", loc="left")

    # ---------------------------------------------------------------- B
    ax = axes[1]
    style(ax)
    bb = backbones[0]
    d = shape["per_backbone"][bb]
    fit = T.CurveFit(d["best_family"], tuple(d["params"]), 0.0, 0.0, len(d["points"]))
    ceil = scale["per_backbone"].get(bb, {}).get("ceiling_by_budget", {})
    bs = np.array(sorted(int(k) for k in ceil), dtype=float) if ceil else np.array(budgets, float)
    grid = np.logspace(np.log10(bs.min()), np.log10(bs.max()), 200)

    rho = 0.30
    d_prop = np.array([T.displacement_cost(fit, b, rho * b) for b in grid])
    d_abs = np.array([T.displacement_cost(fit, b, 300.0) for b in grid])
    ax.plot(grid, d_prop, "-", color=ORANGE, lw=2.4, zorder=4)
    ax.plot(grid, d_abs, color=INK2, lw=1.8, ls=(0, (5, 2)), zorder=3)
    if ceil:
        ys = np.array([ceil[str(int(b))] for b in bs], dtype=float)
        ax.plot(bs, ys, "-o", color=BLUE, lw=2.4, ms=6, zorder=5,
                markeredgecolor="white", markeredgewidth=1.4)
        # Anchored at the FIRST point and offset upward: the ceiling can sit at
        # or near zero, where a downward offset lands on the x-axis label.
        ax.annotate("hindsight ceiling $G^*(B)$\n(no selector beats this)",
                    xy=(bs[0], ys[0]), xytext=(10, 12),
                    textcoords="offset points", ha="left", va="bottom",
                    fontsize=8.5, color=BLUE, fontweight="bold")
    ax.annotate(f"probe = {rho:.0%} of budget\nconstant at every B",
                xy=(grid[-1], d_prop[-1]), xytext=(-8, 8), textcoords="offset points",
                ha="right", fontsize=8.5, color=ORANGE, fontweight="bold")
    # Anchored partway up its own curve: this line decays toward zero at the
    # right, where a label lands on the x tick labels.
    j = max(1, len(grid) // 5)
    ax.annotate("probe = 300 calls\n(decays as $\\beta p/B$)", xy=(grid[j], d_abs[j]),
                xytext=(12, 10), textcoords="offset points", ha="left", va="bottom",
                fontsize=8.5, color=INK2)
    log_budget_axis(ax, [int(b) for b in bs])
    ax.set_xlabel("oracle budget B (log scale)", fontsize=9, color=INK2)
    ax.set_ylabel("AUC-top-10", fontsize=9, color=INK2)
    ax.set_title(f"B   What a probe costs vs what it could win  ({bb})",
                 fontsize=10.5, color=INK, fontweight="bold", loc="left")

    # ---------------------------------------------------------------- C
    ax = axes[2]
    style(ax)
    # A contrast whose per-seed differences are all exactly zero has no MDD:
    # the analysis marks it `degenerate` and refuses to compute one, because a
    # zero-variance difference is a design fact, not a measurement. Those rows
    # are excluded from the plot and COUNTED in the panel, never dropped
    # silently - mol_ga at B in {250, 500} is six such contrasts, and the
    # reason is that its 500-molecule starting population is identical across
    # settings at those budgets.
    keys = sorted(floor)
    degenerate = [k for k in keys if floor[k].get("mdd_at_design") is None]
    keys = [k for k in keys if floor[k].get("mdd_at_design") is not None]
    if keys:
        obs = np.array([abs(floor[k]["observed_difference"]) for k in keys])
        mdd = np.array([floor[k]["mdd_at_design"] for k in keys])
        flo = np.array([floor[k]["mdd_floor"] for k in keys])
        order = np.argsort(mdd)
        y = np.arange(len(keys))
        ax.hlines(y, 0, mdd[order], color=GRID, lw=3, zorder=1)
        ax.scatter(mdd[order], y, s=34, color=ORANGE, zorder=3,
                   edgecolor="white", linewidth=1.1)
        ax.scatter(flo[order], y, s=26, marker="|", color=INK2, zorder=4)
        ax.scatter(obs[order], y, s=34, color=BLUE, zorder=5,
                   edgecolor="white", linewidth=1.1)
        ax.set_yticks([])
        n_det = int(np.sum(obs >= mdd))
        # Three series on one row-chart: a direct label beside any one mark would
        # collide with the marks of the others, so the labels sit as a text key
        # inside the panel, each in its series colour. Orange is still named in
        # words, never identified by colour alone.
        ax.set_ylim(len(keys) - 0.4, -1.5)
        for frac, txt, col in ((0.055, "detectable difference (MDD)", ORANGE),
                               (0.125, "observed |Δ|", BLUE),
                               (0.195, "floor: the limit as seeds → ∞", INK2)):
            ax.text(0.985, frac, txt, transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=8.5, color=col, fontweight="bold")
        ax.set_xlabel("AUC-top-10 difference", fontsize=9, color=INK2)
        ax.set_title(f"C   {len(keys) - n_det} of {len(keys)} contrasts sit below "
                     f"what is detectable", fontsize=10.5, color=INK,
                     fontweight="bold", loc="left")
        ylab = f"{len(keys)} contrasts (backbone x budget x setting pair)"
        if degenerate:
            ylab += f"\n+ {len(degenerate)} with zero variance, excluded"
        ax.set_ylabel(ylab, fontsize=8.5, color=INK2)
    else:
        ax.text(0.5, 0.5, "no contrasts", ha="center", va="center", color=INK2)

    fig.suptitle("The budget ladder: a bigger budget does not make a probe cheaper",
                 fontsize=12.5, color=INK, fontweight="bold", x=0.007, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170, facecolor="white")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
