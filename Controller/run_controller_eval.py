"""Evaluate the section 7.3 controller against the frozen rule. Offline, exact."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import controller_lib as C
from controller_lib import (ROOT, SETTINGS, FEATURES, CONTROLLERS, BASELINES,
                            _auc, _best_setting, _feat)

RULE = C.load_rule()
print(f"rule VERIFIED | declared modal outcome: {RULE['declared_modal_outcome']}\n")
perf, diag, via = C.load_data()
CLUSTERS = dict(perf.groupby("oracle").cluster.first())
ORACLES = sorted(perf.oracle.unique())
REF_B, REF_K = RULE["evaluation_protocol"]["reference_point"]["budget"], \
               RULE["evaluation_protocol"]["reference_point"]["probe_calls"]
NBOOT, ALPHA = RULE["evaluation_protocol"]["n_boot"], RULE["evaluation_protocol"]["alpha"]


def cost_at(backbone, budget, k):
    """Study 5's measured cost; log-linear interpolation off-grid (flagged in output)."""
    d = via[(via.backbone == backbone) & (via.budget == budget) & (via.status == "ok")]
    if d.empty: return float("nan"), False
    ks, cs = d.probe_calls.values.astype(float), d.cost.values.astype(float)
    o = np.argsort(ks); ks, cs = ks[o], cs[o]
    exact = float(k) in set(ks)
    return float(np.interp(float(k), ks, cs)), exact


def evaluate(backbone, budget, probe):
    """One leave-one-oracle-out pass. Returns per-oracle realised AUC for each policy."""
    X = _feat(diag, probe)[FEATURES].astype(float)
    rows = []
    rng = np.random.default_rng(0)
    for held in ORACLES:
        train = [o for o in ORACLES if o != held]
        rec = {"oracle": held, "cluster": CLUSTERS[held]}
        truth = _best_setting(perf, held, backbone, budget)
        rec["oracle_best"] = _auc(perf, held, backbone, budget, truth)
        rec["_truth"] = truth
        for name, fn in CONTROLLERS.items():
            s = (fn(train, held, X, perf, backbone, budget, clusters=CLUSTERS)
                 if name == "cluster_tag" else fn(train, held, X, perf, backbone, budget))
            rec[name] = _auc(perf, held, backbone, budget, s)
            rec[f"_pick_{name}"] = s
        for name, fn in BASELINES.items():
            s = fn(train, held, X, perf, backbone, budget)
            rec[name] = _auc(perf, held, backbone, budget, s)
            rec[f"_pick_{name}"] = s
        for s in SETTINGS:
            rec[f"fixed_{s.split('_')[1]}"] = _auc(perf, held, backbone, budget, s)
        rec["random"] = float(np.mean([_auc(perf, held, backbone, budget, s) for s in SETTINGS]))
        rows.append(rec)
    return pd.DataFrame(rows)


def boot_ci(x, n_boot=NBOOT, alpha=ALPHA, seed=0):
    """Bootstrap the mean, resampling ORACLES as the unit."""
    r = np.random.default_rng(seed); x = np.asarray(x, float)
    d = np.array([r.choice(x, x.size, True).mean() for _ in range(n_boot)])
    return float(x.mean()), float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); out = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out


# ------------------------------------------------------------------ the reference point
results = {"reference_point": {"budget": REF_B, "probe_calls": REF_K}, "backbones": {}}
POLICIES = list(CONTROLLERS) + ["fixed_best", "bandit_etc", "random",
                                "fixed_low", "fixed_mid", "fixed_high", "oracle_best"]
print("=" * 78)
print(f"REFERENCE POINT  budget={REF_B}  probe={REF_K} calls   (leave-one-oracle-out, n=8)")
print("=" * 78)

for bb in ["graph_ga", "reinvent"]:
    df = evaluate(bb, REF_B, REF_K)
    cost, exact = cost_at(bb, REF_B, REF_K)
    base = df["fixed_best"].values
    ceil_gap = (df["oracle_best"] - base).mean()
    print(f"\n--- {bb} --- probe cost {cost:.5f}{'' if exact else ' (interpolated)'}"
          f" | ceiling above fixed_best {ceil_gap:+.5f}")
    print(f"{'policy':<16}{'AUC':>9}{'vs fixed_best':>15}{'net of probe':>14}"
          f"{'95% CI (net)':>24}{'hits':>7}")
    bbres, pv = {}, {}
    for pol in POLICIES:
        gross = df[pol].values
        delta = gross - base
        needs_probe = pol in CONTROLLERS or pol == "bandit_etc"
        net = delta - (cost if needs_probe else 0.0)
        m, lo, hi = boot_ci(net)
        hits = (df[f"_pick_{pol}"] == df["_truth"]).sum() if f"_pick_{pol}" in df else None
        hs = f"{hits}/8" if hits is not None else "-"
        print(f"{pol:<16}{gross.mean():>9.4f}{delta.mean():>+15.5f}{m:>+14.5f}"
              f"{f'[{lo:+.5f}, {hi:+.5f}]':>24}{hs:>7}")
        bbres[pol] = {"auc": float(gross.mean()), "delta_vs_fixed_best": float(delta.mean()),
                      "net": m, "ci": [lo, hi], "ci_excludes_zero": bool(lo > 0),
                      "needs_probe": needs_probe,
                      "hits": int(hits) if hits is not None else None}
        if pol in CONTROLLERS:
            # one-sided bootstrap p for net > 0
            r = np.random.default_rng(1)
            d = np.array([r.choice(net, net.size, True).mean() for _ in range(NBOOT)])
            pv[pol] = float((d <= 0).mean())
    for k, p in holm(pv).items():
        bbres[k]["p_raw"], bbres[k]["p_holm"] = pv[k], p
    bbres["_probe_cost"] = {"value": cost, "exact": exact}
    bbres["_ceiling_gap"] = float(ceil_gap)
    results["backbones"][bb] = bbres
    results.setdefault("per_oracle", {})[bb] = json.loads(
        df[[c for c in df.columns if not c.startswith("_pick_")]].to_json(orient="records"))

# ------------------------------------------------------------------------- the verdict
c_net = any(results["backbones"][bb][p]["ci_excludes_zero"]
            for bb in results["backbones"] for p in CONTROLLERS)
gross_pos = any(results["backbones"][bb][p]["delta_vs_fixed_best"] > 0
                for bb in results["backbones"] for p in CONTROLLERS)
verdict = ("CONTROLLER-POSITIVE" if c_net else
           "CONTROLLER-FREE-POSITIVE" if gross_pos else "CONTROLLER-NEGATIVE")
results["criteria"] = {"C_NET_passes": bool(c_net), "any_gross_gain": bool(gross_pos)}
results["verdict"] = verdict
results["declared_modal_outcome"] = RULE["declared_modal_outcome"]
results["modal_matched"] = verdict == RULE["declared_modal_outcome"]

print("\n" + "=" * 78)
print(f"VERDICT: {verdict}")
print(f"declared modal outcome: {RULE['declared_modal_outcome']}  "
      f"-> matched: {results['modal_matched']}")
print("=" * 78)
(HERE / "controller_results.json").write_text(json.dumps(results, indent=2) + "\n")
print(f"\nwrote Controller/controller_results.json")
