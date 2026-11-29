"""The controller of proposal section 7.3, its ablations and its baselines.

Evaluated offline against Study 5's complete factorial. Every policy returns a
SETTING for a held-out oracle; the realised AUC is then looked up from the
recorded run, so no outcome here is modelled or simulated.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = ("explore_low", "explore_mid", "explore_high")
FEATURES = ["reward_mean", "reward_std", "reward_skew", "reward_kurtosis", "gini",
            "dynamic_range", "ruggedness_corr", "ruggedness_absdelta", "basin_width",
            "neighbor_gain"]


# ----------------------------------------------------------------------------- data
def load_rule() -> dict:
    """Load the frozen rule and verify its digest. Refuses on mismatch."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from phase1_stats import canonical_json
    d = json.loads((ROOT / "Controller" / "preregistration_controller.json").read_text())
    claimed = d.pop("_sha256")
    actual = hashlib.sha256(canonical_json(d).encode()).hexdigest()
    if claimed != actual:
        raise SystemExit(f"REFUSED: controller rule digest mismatch\n"
                         f"  claimed {claimed}\n  actual  {actual}")
    return d


def load_data():
    cells = pd.read_csv(ROOT / "Phase 3" / "phase3_stress_cells.csv")
    diag = pd.read_csv(ROOT / "Phase 3" / "phase3_stress_diagnostics.csv")
    via = pd.read_csv(ROOT / "Phase 3" / "phase3_stress_viability.csv")
    # mean over seeds -> one AUC per (oracle, backbone, setting, budget)
    perf = (cells.groupby(["oracle", "cluster", "backbone", "setting", "budget"])
                 .auc_top10.mean().reset_index())
    return perf, diag, via


def probe_cost(via: pd.DataFrame, backbone: str, budget: int, probe: int) -> float:
    """Study 5's own cost column, reused unmodified. NaN where undefined."""
    r = via[(via.backbone == backbone) & (via.budget == budget) & (via.probe_calls == probe)]
    if len(r) == 0 or str(r.iloc[0]["status"]) != "ok":
        return float("nan")
    return float(r.iloc[0]["cost"])


# ------------------------------------------------------------------- policy helpers
def _best_setting(perf: pd.DataFrame, oracle: str, backbone: str, budget: int) -> str:
    d = perf[(perf.oracle == oracle) & (perf.backbone == backbone) & (perf.budget == budget)]
    return str(d.loc[d.auc_top10.idxmax(), "setting"])


def _auc(perf: pd.DataFrame, oracle: str, backbone: str, budget: int, setting: str) -> float:
    d = perf[(perf.oracle == oracle) & (perf.backbone == backbone)
             & (perf.budget == budget) & (perf.setting == setting)]
    return float(d.auc_top10.iloc[0])


def _feat(diag: pd.DataFrame, probe: int) -> pd.DataFrame:
    d = diag[diag.probe_calls == probe].set_index("oracle")
    return d


# --------------------------------------------------------------------- the policies
def controller_knn1(train, held, X, perf, backbone, budget) -> str:
    """Nearest training oracle in z-scored diagnostic space -> its best setting."""
    mu, sd = X.loc[train].mean(), X.loc[train].std(ddof=0).replace(0, 1.0)
    Z = (X - mu) / sd
    d = ((Z.loc[train] - Z.loc[held]) ** 2).sum(axis=1)
    return _best_setting(perf, str(d.idxmin()), backbone, budget)


def controller_tree2(train, held, X, perf, backbone, budget) -> str:
    """Depth-2 decision tree fit on the training oracles' best settings."""
    from sklearn.tree import DecisionTreeClassifier
    y = [_best_setting(perf, o, backbone, budget) for o in train]
    if len(set(y)) == 1:
        return y[0]
    clf = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X.loc[train].values, y)
    return str(clf.predict(X.loc[[held]].values)[0])


def controller_gini_monotone(train, held, X, perf, backbone, budget) -> str:
    """The Phase 0/1 pre-registered rule: split training gini into terciles,
    high gini -> explore_low, low gini -> explore_high."""
    g = X.loc[train, "gini"]
    lo, hi = g.quantile(1 / 3), g.quantile(2 / 3)
    v = X.loc[held, "gini"]
    return "explore_high" if v <= lo else ("explore_low" if v >= hi else "explore_mid")


def controller_cluster_tag(train, held, X, perf, backbone, budget, clusters=None) -> str:
    """Majority best setting among training oracles sharing the held-out cluster tag."""
    tag = clusters[held]
    peers = [o for o in train if clusters[o] == tag]
    if not peers:
        peers = list(train)
    votes = pd.Series([_best_setting(perf, o, backbone, budget) for o in peers])
    return str(votes.mode().iloc[0])


def baseline_fixed_best(train, held, X, perf, backbone, budget) -> str:
    """The single setting with the best mean AUC over the TRAINING oracles."""
    d = perf[(perf.backbone == backbone) & (perf.budget == budget) & (perf.oracle.isin(train))]
    return str(d.groupby("setting").auc_top10.mean().idxmax())


def baseline_bandit_etc(train, held, X, perf, backbone, budget, explore_budget=250) -> str:
    """Explore-then-commit: try all 3 settings at the shortest recorded budget on the
    HELD-OUT oracle itself, then commit to the observed winner. Uses no training
    oracles - it is an online policy, and it pays for its exploration in `cost`."""
    return _best_setting(perf, held, backbone, explore_budget)


CONTROLLERS = {
    "knn1": controller_knn1,
    "tree2": controller_tree2,
    "gini_monotone": controller_gini_monotone,
    "cluster_tag": controller_cluster_tag,
}
BASELINES = {
    "fixed_best": baseline_fixed_best,
    "bandit_etc": baseline_bandit_etc,
}
