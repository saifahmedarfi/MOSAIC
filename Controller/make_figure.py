import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt, matplotlib.ticker as mticker
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#d8d8d8"
mpl.rcParams.update({"figure.dpi":160,"savefig.dpi":160,"savefig.bbox":"tight",
    "figure.facecolor":"white","axes.facecolor":"white","axes.edgecolor":INK2,
    "axes.linewidth":0.8,"axes.labelcolor":INK,"axes.titlesize":10,"axes.titleweight":"bold",
    "axes.titlecolor":INK,"xtick.color":INK2,"ytick.color":INK2,"text.color":INK,
    "font.size":9,"legend.frameon":False,"grid.color":GRID,"grid.linewidth":0.6})

g = pd.read_csv(HERE / "controller_grid.csv")
ctl = g[g.policy != "oracle_best"]
ref = ctl[(ctl.budget == 1000) & (ctl.probe_calls == 300)]

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1))

# -- left: gross vs net at the reference point, both backbones ------------------------
ax = axes[0]
pols = ["gini_monotone", "tree2", "knn1", "cluster_tag", "bandit_etc"]
y = np.arange(len(pols))
for off, (bb, col) in zip((-0.18, 0.18), (("graph_ga", BLUE), ("reinvent", ORANGE))):
    d = ref[ref.backbone == bb].set_index("policy").reindex(pols)
    ax.scatter(d.gross, y + off, s=34, color=col, zorder=4)
    ax.scatter(d.net, y + off, s=34, color=col, zorder=4, marker="x", linewidths=1.8)
    for yy, gr, nt in zip(y + off, d.gross, d.net):
        ax.plot([nt, gr], [yy, yy], color=col, lw=1.6, alpha=0.45, zorder=3)
ax.axvline(0, color=INK, lw=1, zorder=2)
ax.set_yticks(y); ax.set_yticklabels(pols)
ax.set_xlabel("AUC vs best fixed setting"); ax.grid(axis="x"); ax.set_axisbelow(True)
ax.set_title("Reference point: B=1000, probe=300", loc="left")
# No legend box and no colour key here: both collided with the marks. Open a clear
# band above the first row for the marker note, and let the right panel's direct
# labels serve as the colour key -- the two panels share the palette.
ax.set_ylim(len(pols) - 0.4, -1.05)
ax.text(0.02, 0.97, "dot = probe free      × = net of probe", transform=ax.transAxes,
        fontsize=7.5, color=INK2, va="top")

# -- right: the probe price, as budget grows -----------------------------------------
ax = axes[1]
for bb, col in (("graph_ga", BLUE), ("reinvent", ORANGE)):
    d = (ctl[(ctl.backbone == bb) & (ctl.probe_calls == 75)]
         .groupby("budget").net.max().reset_index())      # best policy per budget
    ax.plot(d.budget, d.net, "o-", color=col, lw=2, ms=6, zorder=3)
    f = d.iloc[0]
    ax.annotate(bb, (f.budget, f.net), textcoords="offset points", xytext=(9, 6),
                ha="left", color=col, fontsize=8, fontweight="bold", zorder=4)
ax.axhline(0, color=INK, lw=1, zorder=2)
ax.set_xscale("log"); ax.minorticks_off()
ax.xaxis.set_minor_formatter(mticker.NullFormatter())
ax.set_xticks([250, 500, 1000, 2000])
ax.xaxis.set_major_formatter(mticker.FixedFormatter(["250", "500", "1k", "2k"]))
ax.set_xlabel("oracle budget"); ax.set_ylabel("best net gain (AUC)")
ax.grid(axis="y"); ax.set_axisbelow(True); ax.margins(x=0.12)
ax.set_title("Cheapest probe (75 calls), best policy", loc="left")

fig.suptitle("The controller has signal; the probe costs about ten times more",
             fontsize=10, fontweight="bold", x=0.02, ha="left", y=1.04)
fig.tight_layout()
out = ROOT / "figures_final" / "fig5_controller.png"
fig.savefig(out)
print("wrote", out.relative_to(ROOT))
