"""The grid the frozen rule says to report, plus gross-gain intervals.

The verdict is decided at the reference point only (frozen). This file reports the
whole grid so that no cell can be quietly promoted to headline, and so the reader
can see whether a cheaper probe would have changed the answer.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import controller_lib as C
from run_controller_eval import evaluate, boot_ci, cost_at, CONTROLLERS, ORACLES

RULE = C.load_rule()
G = RULE["evaluation_protocol"]["grid_reported"]
POL = list(CONTROLLERS) + ["bandit_etc"]

rows = []
for bb in ["graph_ga", "reinvent"]:
    for B in G["budgets"]:
        for K in G["probe_calls"]:
            cost, exact = cost_at(bb, B, K)
            if not np.isfinite(cost):
                continue
            df = evaluate(bb, B, K)
            base = df["fixed_best"].values
            for pol in POL:
                d = df[pol].values - base
                gm, glo, ghi = boot_ci(d)
                nm, nlo, nhi = boot_ci(d - cost)
                rows.append(dict(backbone=bb, budget=B, probe_calls=K, policy=pol,
                                 cost=cost, cost_exact=exact,
                                 gross=gm, gross_lo=glo, gross_hi=ghi,
                                 net=nm, net_lo=nlo, net_hi=nhi,
                                 net_positive=bool(nlo > 0),
                                 gross_positive=bool(glo > 0)))
            # ceiling, for reference
            gm, glo, ghi = boot_ci(df["oracle_best"].values - base)
            rows.append(dict(backbone=bb, budget=B, probe_calls=K, policy="oracle_best",
                             cost=0.0, cost_exact=True, gross=gm, gross_lo=glo, gross_hi=ghi,
                             net=gm, net_lo=glo, net_hi=ghi,
                             net_positive=bool(glo > 0), gross_positive=bool(glo > 0)))

g = pd.DataFrame(rows)
g.to_csv(HERE / "controller_grid.csv", index=False)

ctl = g[g.policy.isin(POL)]
print(f"grid cells evaluated      : {len(ctl)}  ({ctl.backbone.nunique()} backbones x "
      f"{ctl.budget.nunique()} budgets x {ctl.probe_calls.nunique()} probes x {len(POL)} policies)")
print(f"cells with net gain > 0   : {int((ctl.net > 0).sum())}")
print(f"cells with net CI above 0 : {int(ctl.net_positive.sum())}")
print(f"cells with GROSS gain > 0 : {int((ctl.gross > 0).sum())} of {len(ctl)}")
print(f"cells with GROSS CI above 0: {int(ctl.gross_positive.sum())}")
print(f"\nbest net cell anywhere    : {ctl.net.max():+.5f}  "
      f"({ctl.loc[ctl.net.idxmax(), 'policy']}, {ctl.loc[ctl.net.idxmax(), 'backbone']}, "
      f"B={ctl.loc[ctl.net.idxmax(), 'budget']}, k={ctl.loc[ctl.net.idxmax(), 'probe_calls']})")
print(f"best gross cell anywhere  : {ctl.gross.max():+.5f}  "
      f"({ctl.loc[ctl.gross.idxmax(), 'policy']}, {ctl.loc[ctl.gross.idxmax(), 'backbone']}, "
      f"B={ctl.loc[ctl.gross.idxmax(), 'budget']})")

print("\n--- cheapest probe (75 calls), net gain by budget ---")
sub = ctl[ctl.probe_calls == 75].pivot_table(index=["backbone", "policy"],
                                             columns="budget", values="net")
print(sub.round(5).to_string())
print("\n--- GROSS gain (probe free) at the reference budget 1000 ---")
sub2 = ctl[(ctl.budget == 1000)].pivot_table(index=["backbone", "policy"],
                                             columns="probe_calls", values="gross")
print(sub2.round(5).to_string())
print(f"\nwrote Controller/controller_grid.csv")
