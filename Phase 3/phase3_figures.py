#!/usr/bin/env python
"""Phase 3 figures. Each one skips itself, loudly, when its inputs are absent.

Writes PNGs into `Phase 3/`:
    phase3_arms_by_metric.png        per-run metric spread by arm (matches notebook Part 10)
    phase3_per_oracle_arms.png       arm means per oracle, per metric
    phase3_criterionF_fidelity.png   the fidelity CIs against +/- F_BOUND
    phase3_criteria_PQ.png           the P and Q bootstrap differences against thresholds
    phase3_sweep_execution.png       wall clock and generations per arm
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("LCE_ROOT", Path(__file__).resolve().parents[2])).resolve()
os.environ["LCE_ROOT"] = str(ROOT)
os.environ["MPLBACKEND"] = "Agg"
for p in (str(ROOT / "src"), str(ROOT / "vendor" / "mol_opt")):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt         # noqa: E402
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import phase3_stats as P3St             # noqa: E402

PHASE3 = ROOT / "Phase 3"
FRAME = PHASE3 / "phase3_frame.csv"
ANALYSIS = PHASE3 / "phase3_analysis.json"
WROTE: list = []


def save(fig, name: str) -> None:
    p = PHASE3 / name
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    WROTE.append(name)
    print(f"  wrote Phase 3/{name}")


def skip(name: str, why: str) -> None:
    print(f"  skip  {name}: {why}")


DF = pd.read_csv(FRAME) if FRAME.exists() else pd.DataFrame()
AN = json.loads(ANALYSIS.read_text()) if ANALYSIS.exists() else {}
ARMS = [a for a in P3St.ARMS if len(DF) and a in set(DF["arm"])]

if not len(DF):
    print(f"  no {FRAME.name}: run phase3_analysis.py after a sweep. No figure has data.")

# ------------------------------------------------- 1. per-run metrics by arm
if len(DF):
    fig, axes = plt.subplots(1, len(P3St.METRICS), figsize=(5 * len(P3St.METRICS), 4.2))
    rng = np.random.default_rng(0)
    for ax, m in zip(np.atleast_1d(axes), P3St.METRICS):
        for i, a in enumerate(ARMS):
            v = DF[DF["arm"] == a][m].dropna()
            if not len(v):
                continue
            ax.scatter(np.full(len(v), i) + rng.normal(0, 0.06, len(v)), v, s=10, alpha=0.5)
            ax.scatter([i], [v.mean()], marker="_", s=600, c="k", zorder=3)
        ax.set_xticks(range(len(ARMS)))
        ax.set_xticklabels(ARMS, rotation=15)
        ax.set_title(m)
        ax.grid(alpha=0.3)
    fig.suptitle("Phase 3 -- per-run metrics by arm (bar = mean)")
    save(fig, "phase3_arms_by_metric.png")
else:
    skip("phase3_arms_by_metric.png", "no analysis frame")

# ------------------------------------------------- 2. per-oracle arm means
if len(DF) and DF["oracle"].nunique() > 1:
    oracles = sorted(DF["oracle"].unique())
    fig, axes = plt.subplots(len(P3St.METRICS), 1,
                             figsize=(max(7, 1.1 * len(oracles)), 3.1 * len(P3St.METRICS)),
                             sharex=True)
    w = 0.8 / max(len(ARMS), 1)
    for ax, m in zip(np.atleast_1d(axes), P3St.METRICS):
        for i, a in enumerate(ARMS):
            g = DF[DF["arm"] == a].groupby("oracle")[m].mean().reindex(oracles)
            ax.bar(np.arange(len(oracles)) + i * w - 0.4 + w / 2, g.values, width=w, label=a)
        ax.set_ylabel(m)
        ax.grid(alpha=0.3, axis="y")
    np.atleast_1d(axes)[0].legend(ncol=len(ARMS), fontsize=8)
    np.atleast_1d(axes)[-1].set_xticks(np.arange(len(oracles)))
    np.atleast_1d(axes)[-1].set_xticklabels(oracles, rotation=35, ha="right", fontsize=8)
    fig.suptitle("Phase 3 -- arm means per oracle")
    save(fig, "phase3_per_oracle_arms.png")
else:
    skip("phase3_per_oracle_arms.png", "needs more than one oracle in the frame")

# ------------------------------------------------- 3. Criterion F fidelity CIs
CF = AN.get("criterion_F")
if CF and CF.get("per_metric"):
    per = CF["per_metric"]
    names = list(per)
    fig, ax = plt.subplots(figsize=(7, 0.9 * len(names) + 2))
    bound = CF.get("bound", P3St.F_BOUND)
    ax.axvspan(-bound, bound, color="tab:green", alpha=0.12,
               label=f"equivalence band +/-{bound}")
    ax.axvline(0, color="k", lw=0.8)
    for i, m in enumerate(names):
        lo, hi = per[m]["lo"], per[m]["hi"]
        inside = per[m]["inside"]
        ax.plot([lo, hi], [i, i], lw=3,
                color="tab:green" if inside else "tab:red")
        ax.plot([(lo + hi) / 2], [i], "o", color="k", ms=4)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("anchor - control  (95% CI)")
    ax.set_title(f"Criterion F -- reimplementation fidelity (passes={CF.get('passes')})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="x")
    save(fig, "phase3_criterionF_fidelity.png")
else:
    skip("phase3_criterionF_fidelity.png", "criterion_F absent from phase3_analysis.json")

# ------------------------------------------------- 4. Criteria P and Q
CP, CQ = AN.get("criterion_P"), AN.get("criterion_Q")
if CP and CQ:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (c, label, thr, thr_label) in zip(axes, [
            (CP, "hypervolume: treatment - control", AN["prereg"]["delta_p"], "delta_p"),
            (CQ, "auc_top10: control - treatment", AN["prereg"]["eps_q"], "eps_q")]):
        ax.bar([0], [c["diff"]], width=0.5,
               color="tab:green" if c.get("passes") else "tab:red")
        if thr is not None:
            ax.axhline(thr, ls="--", c="k", lw=1, label=f"{thr_label}={thr:.4f}")
            ax.legend(fontsize=8)
        ax.set_xticks([])
        ax.set_title(f"{label}\nrate={c['rate']:.3f} passes={c.get('passes')}", fontsize=9)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Phase 3 -- co-primary criteria P and Q")
    save(fig, "phase3_criteria_PQ.png")
else:
    skip("phase3_criteria_PQ.png", "criteria P/Q absent (no frozen delta_p, or no sweep)")

# ------------------------------------------------- 5. sweep execution
if len(DF) and "elapsed_s" in DF:
    cols = [c for c in ("elapsed_s", "steps", "n_fallback_generations") if c in DF]
    fig, axes = plt.subplots(1, len(cols), figsize=(4.6 * len(cols), 3.8))
    for ax, c in zip(np.atleast_1d(axes), cols):
        data = [DF[DF["arm"] == a][c].dropna().values for a in ARMS]
        if any(len(d) for d in data):
            ax.boxplot(data, labels=ARMS)
        ax.set_title(c)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Phase 3 -- execution profile by arm")
    save(fig, "phase3_sweep_execution.png")
else:
    skip("phase3_sweep_execution.png", "no analysis frame")

print(f"\n  {len(WROTE)} figure(s) written")
