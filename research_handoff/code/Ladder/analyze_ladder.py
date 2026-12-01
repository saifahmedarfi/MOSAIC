#!/usr/bin/env python
"""Study 6 - evaluate the frozen criteria and emit a verdict.

Reads the run records, verifies the frozen rule's digest, and evaluates C_RES,
C_SHAPE, C_PAY, C_SCALE and C_FLOOR exactly as `preregistration_ladder.json`
states them. Refuses rather than guessing: a digest mismatch, or an incomplete
sweep whose gaps are not reported, yields REFUSED.

    python Ladder/analyze_ladder.py
"""
from __future__ import annotations

import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Ladder"))

import ladder_lib as L          # noqa: E402
import theory as T              # noqa: E402
from run_ladder import load_rule  # noqa: E402

OUT_JSON = ROOT / "Ladder" / "ladder_analysis.json"
OUT_CELLS = ROOT / "Ladder" / "ladder_cells.csv"
OUT_CURVE = ROOT / "Ladder" / "ladder_curves.csv"
CONTROLLER_GRID = ROOT / "Controller" / "controller_grid.csv"


# ==========================================================================
# Loading
# ==========================================================================
def load_cells(rule: dict, runs_dir: Optional[Path] = None) -> tuple[pd.DataFrame, dict]:
    """One row per (oracle, backbone, setting, seed, budget). AUC at each ladder
    budget comes from the recorded buffer by exact truncation."""
    d = rule["design"]
    runs_dir = Path(runs_dir or L.RUNS_DIR)
    rows, missing, errored = [], [], []

    for oracle in d["oracles"]:
        for backbone in rule["backbones"]["all"]:
            for setting in d["settings"]:
                for seed in d["seeds"]:
                    p = L.run_path(oracle, backbone, setting, seed, runs_dir)
                    if not p.exists():
                        missing.append((oracle, backbone, setting, seed))
                        continue
                    rec = json.loads(p.read_text())
                    if rec.get("status") != "ok" or not rec.get("full_buffer"):
                        errored.append((oracle, backbone, setting, seed,
                                        rec.get("error")))
                        continue
                    triples = [(t[0], float(t[1]), int(t[2])) for t in rec["full_buffer"]]
                    for B in d["ladder_budgets"]:
                        rows.append({
                            "oracle": oracle, "backbone": backbone, "setting": setting,
                            "seed": int(seed), "budget": int(B),
                            "auc_top10": L.top_auc_at(triples, B),
                            "top10_mean": L.top_k_mean_at(triples, B),
                            "n_calls_total": len(triples),
                        })

    # A backbone enters the criteria only if its grid is COMPLETE. A partially
    # run backbone has an unbalanced oracle x setting x seed design, and a mean
    # taken over whichever cells happened to finish is not the quantity any
    # criterion names. Such a backbone is reported as incomplete and excluded -
    # never silently averaged, and never quietly dropped either.
    df = pd.DataFrame(rows)
    expected_per_backbone = (len(d["oracles"]) * len(d["settings"]) * len(d["seeds"])
                             * len(d["ladder_budgets"]))
    complete, incomplete = [], {}
    if not df.empty:
        for bb, n in df.groupby("backbone").size().items():
            if int(n) == expected_per_backbone:
                complete.append(str(bb))
            else:
                incomplete[str(bb)] = {"rows_present": int(n),
                                       "rows_expected": expected_per_backbone}
    if not df.empty:
        df = df[df["backbone"].isin(complete)].reset_index(drop=True)

    status = {
        "n_missing": len(missing),
        "n_errored": len(errored),
        "missing_cells": [list(m) for m in missing[:200]],
        "errored_cells": [list(e) for e in errored[:200]],
        "backbones_complete_and_analysed": sorted(complete),
        "backbones_incomplete_and_EXCLUDED": incomplete,
        "backbones_absent": sorted(set(rule["backbones"]["all"])
                                   - set(complete) - set(incomplete)),
        "rows_expected_per_backbone": expected_per_backbone,
    }
    return df, status


# ==========================================================================
# Bootstrap, oracle as the unit
# ==========================================================================
def boot_ci(per_oracle: Dict[str, float], n_boot: int, alpha: float,
            seed: int = 0) -> tuple[float, float, float]:
    """Percentile CI of the mean, resampling oracles with replacement."""
    keys = sorted(per_oracle)
    vals = np.array([per_oracle[k] for k in keys], dtype=float)
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(vals.mean()), float(lo), float(hi)


def holm(pvals: Dict[str, float], alpha: float) -> Dict[str, dict]:
    """Holm-Bonferroni. Mirrors phase0_lib.holm."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, prev = len(items), {}, False
    for i, (k, p) in enumerate(items):
        thresh = alpha / (m - i)
        rej = (p <= thresh) and not prev
        if not rej:
            prev = True
        out[k] = {"p": float(p), "threshold": float(thresh), "reject": bool(rej)}
    return out


def boot_p_two_sided(per_oracle: Dict[str, float], n_boot: int, seed: int = 0) -> float:
    """Bootstrap p-value for H0: mean = 0, by the fraction of resampled means on
    the far side of zero, doubled. Floored at 1/n_boot so a p of exactly 0 is
    never reported."""
    keys = sorted(per_oracle)
    vals = np.array([per_oracle[k] for k in keys], dtype=float)
    if len(vals) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    frac = min((means <= 0).mean(), (means >= 0).mean())
    return float(max(2.0 * frac, 1.0 / n_boot))


# ==========================================================================
# C_RES - does any budget resolve a setting contrast?
# ==========================================================================
def criterion_RES(df: pd.DataFrame, rule: dict) -> dict:
    d, an = rule["design"], rule["analysis"]
    alpha, n_boot = an["alpha"], an["n_boot"]
    out: Dict[str, dict] = {}
    resolving_budgets = []

    for backbone in sorted(df["backbone"].unique()):
        for B in d["ladder_budgets"]:
            sub = df[(df.backbone == backbone) & (df.budget == B)]
            if sub.empty:
                continue
            # per (oracle, setting) mean over seeds
            cell = sub.groupby(["oracle", "setting"])["auc_top10"].mean().unstack()
            pvals, details = {}, {}
            for a, b in itertools.combinations(d["settings"], 2):
                if a not in cell or b not in cell:
                    continue
                diff = (cell[a] - cell[b]).dropna()
                if diff.empty:
                    continue
                # DEGENERACY GUARD. A contrast whose per-oracle differences are all
                # exactly zero carries no information, and reporting it as "not
                # resolved" would be wrong: it was never resolvable. This happens
                # for real - mol_ga's configured 500-molecule starting population
                # is scored before any setting takes effect, so at the ladder's
                # 250- and 500-call rungs all three settings are byte-identical at
                # a given seed. The BRS design died partly on an undetected
                # degenerate metric (`novelty`, SD 0 on 8 of 9 oracles); this names
                # the condition instead of averaging through it.
                if float(np.max(np.abs(diff.values))) == 0.0:
                    details[f"{a}_vs_{b}"] = {
                        "mean": 0.0, "lo": 0.0, "hi": 0.0,
                        "ci_excludes_zero": False, "n_oracles": int(len(diff)),
                        "degenerate": True,
                        "degenerate_reason": (
                            "every per-oracle difference is exactly 0: the two "
                            "settings produced identical runs at this budget, so "
                            "the contrast carries no information and is not a null "
                            "result about the settings"),
                        "resolved": False,
                    }
                    continue
                per_oracle = diff.to_dict()
                mean, lo, hi = boot_ci(per_oracle, n_boot, alpha, seed=hash((backbone, B, a, b)) % 2**31)
                p = boot_p_two_sided(per_oracle, n_boot, seed=hash((backbone, B, b, a)) % 2**31)
                key = f"{a}_vs_{b}"
                pvals[key] = p
                details[key] = {"mean": mean, "lo": lo, "hi": hi,
                                "ci_excludes_zero": bool(lo > 0 or hi < 0),
                                "n_oracles": int(len(diff))}
            if not details:
                continue
            # Holm corrects across the contrasts that are actually tests. A
            # degenerate contrast is not a test and must not inflate the family
            # size, which would make the surviving tests harder to pass.
            hl = holm(pvals, alpha)
            for k in details:
                if details[k].get("degenerate"):
                    continue
                details[k]["holm_p_threshold"] = hl[k]["threshold"]
                details[k]["holm_reject"] = hl[k]["reject"]
                details[k]["p"] = hl[k]["p"]
                details[k]["resolved"] = bool(hl[k]["reject"] and details[k]["ci_excludes_zero"])
            any_res = any(v.get("resolved") for v in details.values())
            n_degen = sum(1 for v in details.values() if v.get("degenerate"))
            out[f"{backbone}@{B}"] = {"backbone": backbone, "budget": B,
                                      "any_resolved": any_res,
                                      "n_degenerate_contrasts": n_degen,
                                      "n_tested_contrasts": len(pvals),
                                      "contrasts": details}
            if any_res:
                resolving_budgets.append((backbone, B))

    return {
        "cells": out,
        "resolving": [{"backbone": b, "budget": B} for b, B in resolving_budgets],
        "smallest_resolving_budget": (min(B for _, B in resolving_budgets)
                                      if resolving_budgets else None),
        "passed": bool(resolving_budgets),
    }


# ==========================================================================
# C_SHAPE - the budget curve
# ==========================================================================
def best_fixed_setting(df: pd.DataFrame, backbone: str, budget: int,
                       settings: Sequence[str]) -> Optional[str]:
    """The single setting with the highest mean AUC across oracles - the bar a
    selector has to beat."""
    sub = df[(df.backbone == backbone) & (df.budget == budget)]
    if sub.empty:
        return None
    means = sub.groupby("setting")["auc_top10"].mean()
    means = means[[s for s in settings if s in means.index]]
    return str(means.idxmax()) if len(means) else None


def criterion_SHAPE(df: pd.DataFrame, rule: dict) -> dict:
    d = rule["design"]
    out, curves = {}, []
    for backbone in sorted(df["backbone"].unique()):
        # the fixed setting is chosen at the TOP budget and held across the ladder,
        # so the curve describes one setting rather than a moving target
        fixed = best_fixed_setting(df, backbone, d["budget_top"], d["settings"])
        if fixed is None:
            continue
        pts = []
        for B in d["ladder_budgets"]:
            sub = df[(df.backbone == backbone) & (df.budget == B) & (df.setting == fixed)]
            if sub.empty:
                continue
            pts.append((B, float(sub.groupby("oracle")["auc_top10"].mean().mean())))
        if len(pts) < 4:
            continue
        B_arr = [p[0] for p in pts]
        y_arr = [p[1] for p in pts]
        fit, table = T.select_budget_curve(B_arr, y_arr)
        concave = None
        if fit is not None:
            slopes = [fit.slope(b) for b in B_arr]
            concave = bool(all(slopes[i] >= slopes[i + 1] - 1e-12
                               for i in range(len(slopes) - 1)))
        out[backbone] = {
            "fixed_setting": fixed,
            "points": [{"budget": b, "auc_top10": y} for b, y in pts],
            "aicc": {k: (None if np.isnan(v) else v) for k, v in table.items()},
            "best_family": fit.family if fit else None,
            "params": list(fit.params) if fit else None,
            "concave_over_range": concave,
            "slope_at": {str(b): fit.slope(b) for b in B_arr} if fit else None,
        }
        for b, y in pts:
            curves.append({"backbone": backbone, "setting": fixed, "budget": b,
                           "auc_top10": y, "best_family": fit.family if fit else None})
    families = [v["best_family"] for v in out.values() if v["best_family"]]
    return {
        "per_backbone": out,
        "curves": curves,
        "log_wins_everywhere": bool(families) and all(f == "log" for f in families),
        "passed": bool(families) and all(f == "log" for f in families),
    }


# ==========================================================================
# C_PAY - the Probe-Payoff Inequality as a prediction
# ==========================================================================
def ceiling_curve(df: pd.DataFrame, rule: dict, backbone: str,
                  with_setting: bool = False):
    """G*(B) at each ladder budget: mean over oracles of (best setting for THAT
    oracle) minus (the single best setting on average). Hindsight on purpose.

    The subtrahend is the best fixed setting AT THAT BUDGET, which is the fairest
    bar a selector has to clear there. Note this can differ from the single
    setting `criterion_SHAPE` fits the budget curve to, which is deliberately
    held at the top budget so the curve describes one setting rather than a
    moving target. `with_setting=True` returns the per-budget winner so the two
    can be compared instead of assumed equal.
    """
    d = rule["design"]
    out, chosen = {}, {}
    for B in d["ladder_budgets"]:
        sub = df[(df.backbone == backbone) & (df.budget == B)]
        if sub.empty:
            continue
        cell = sub.groupby(["oracle", "setting"])["auc_top10"].mean().unstack()
        cell = cell[[s for s in d["settings"] if s in cell.columns]]
        if cell.empty:
            continue
        fixed = cell.mean(axis=0).idxmax()
        out[int(B)] = float((cell.max(axis=1) - cell[fixed]).mean())
        chosen[int(B)] = str(fixed)
    return (out, chosen) if with_setting else out


def _interp_ceiling(ceil: Dict[int, float]):
    xs = np.array(sorted(ceil), dtype=float)
    ys = np.array([ceil[int(x)] for x in xs], dtype=float)

    def f(B: float) -> float:
        B = float(np.clip(B, xs.min(), xs.max()))
        return float(np.interp(np.log(B), np.log(xs), ys))
    return f


def criterion_PAY(df: pd.DataFrame, rule: dict, shape: dict) -> dict:
    if not CONTROLLER_GRID.exists():
        return {"available": False,
                "reason": f"{CONTROLLER_GRID.name} not found; C_PAY not evaluated",
                "passed": None}
    grid = pd.read_csv(CONTROLLER_GRID)
    rows, n_sign_ok, n_sign = [], 0, 0
    n_violation, n_bound = 0, 0
    n_pred_true = n_pred_true_pos = n_pred_false = n_pred_false_pos = 0

    for backbone in sorted(grid["backbone"].unique()):
        if backbone not in shape["per_backbone"]:
            continue
        info = shape["per_backbone"][backbone]
        fit = T.CurveFit(family=info["best_family"], params=tuple(info["params"]),
                         aic=0.0, rss=0.0, n=len(info["points"]))
        ceil_fn = _interp_ceiling(ceiling_curve(df, rule, backbone))

        sub = grid[grid.backbone == backbone]
        for (B, p), cell in sub.groupby(["budget", "probe_calls"]):
            pred = T.ppi_predict(ceil_fn, fit, float(B), float(p))
            # --- (a) sign test: one prediction per policy in the cell ---
            # The inequality is NECESSARY, not sufficient: can_pay=False is the
            # strong claim ("no selector can win here"), can_pay=True only says
            # the ceiling leaves room. The counts below are reported separately so
            # a reader can see whether the agreement is carried by the strong side.
            for _, r in cell.iterrows():
                n_sign += 1
                measured_pos = bool(r["net"] > 0)
                if bool(pred.can_pay) == measured_pos:
                    n_sign_ok += 1
                if pred.can_pay:
                    n_pred_true += 1
                    n_pred_true_pos += int(measured_pos)
                else:
                    n_pred_false += 1
                    n_pred_false_pos += int(measured_pos)
            # --- (b) bound test: the best policy must not beat the margin ---
            best = cell.loc[cell["net"].idxmax()]
            n_bound += 1
            violated = bool(best["net_lo"] > pred.margin)
            n_violation += int(violated)
            # The sharpest check available. The controller study's `cost` column
            # is Study 5's EMPIRICALLY MEASURED probe cost - the AUC actually
            # given up by spending those calls on a probe - not a curve fit. So
            # `predicted_displacement`, fitted here on entirely separate runs at
            # budgets Study 5 never used, is an independent estimate of the same
            # physical quantity. If the two agree, the budget-curve model is
            # validated directly rather than by its consequences.
            measured_cost = float(cell["cost"].iloc[0])
            rows.append({
                "backbone": backbone, "budget": int(B), "probe_calls": int(p),
                "predicted_ceiling": pred.ceiling,
                "predicted_displacement": pred.displacement,
                "measured_probe_cost": measured_cost,
                "displacement_abs_error": abs(pred.displacement - measured_cost),
                "predicted_margin": pred.margin,
                "predicted_can_pay": pred.can_pay,
                "best_policy": str(best["policy"]),
                "measured_net": float(best["net"]),
                "measured_net_lo": float(best["net_lo"]),
                "measured_net_hi": float(best["net_hi"]),
                "measured_net_positive": bool(best["net"] > 0),
                "bound_violated": violated,
            })

    sign_agree = (n_sign_ok / n_sign) if n_sign else float("nan")
    viol_rate = (n_violation / n_bound) if n_bound else float("nan")
    passed = bool(sign_agree >= 0.80 and viol_rate <= 0.05) if n_sign else None

    # Independent validation of the displacement model itself (descriptive; it
    # gates nothing, because the frozen rule's C_PAY gates are the two above).
    disp_check = None
    if rows:
        pred_d = np.array([r["predicted_displacement"] for r in rows], dtype=float)
        meas_d = np.array([r["measured_probe_cost"] for r in rows], dtype=float)
        ok = np.isfinite(pred_d) & np.isfinite(meas_d)
        if ok.sum() >= 3:
            disp_check = {
                "n_cells": int(ok.sum()),
                "mean_abs_error": float(np.mean(np.abs(pred_d[ok] - meas_d[ok]))),
                "median_abs_error": float(np.median(np.abs(pred_d[ok] - meas_d[ok]))),
                "pearson_r": float(np.corrcoef(pred_d[ok], meas_d[ok])[0, 1]),
                "mean_predicted": float(np.mean(pred_d[ok])),
                "mean_measured": float(np.mean(meas_d[ok])),
                "what": "ladder-fitted D(B,p) vs Study 5's empirically measured probe "
                        "cost. Independent data, independent budgets; nothing from the "
                        "controller study enters the prediction.",
            }
    return {
        "displacement_validation": disp_check,
        "available": True,
        "cells": rows,
        "n_policy_predictions": n_sign,
        "sign_agreement": sign_agree,
        "prediction_breakdown": {
            "predicted_can_pay": n_pred_true,
            "of_those_measured_positive": n_pred_true_pos,
            "predicted_cannot_pay": n_pred_false,
            "of_those_measured_positive_VIOLATIONS": n_pred_false_pos,
            "note": "The last line is the one that can falsify the necessary "
                    "condition: a cell the inequality forbids in which a selector "
                    "nonetheless won.",
        },
        "n_bound_cells": n_bound,
        "bound_violations": n_violation,
        "bound_violation_rate": viol_rate,
        "thresholds": {"sign_agreement_min": 0.80, "bound_violation_max": 0.05},
        "passed": passed,
    }


# ==========================================================================
# C_SCALE - does the ceiling grow with budget?
# ==========================================================================
def criterion_SCALE(df: pd.DataFrame, rule: dict) -> dict:
    an = rule["analysis"]
    out = {}
    for backbone in sorted(df["backbone"].unique()):
        ceil, chosen = ceiling_curve(df, rule, backbone, with_setting=True)
        if len(ceil) < 3:
            continue
        xs = np.array(sorted(ceil), dtype=float)
        ys = np.array([ceil[int(x)] for x in xs], dtype=float)
        slope = float(np.polyfit(np.log(xs), ys, 1)[0])
        # bootstrap the slope with the oracle as the unit
        d = rule["design"]
        oracles = sorted(df[df.backbone == backbone]["oracle"].unique())
        per_oracle_ceil = {}
        for o in oracles:
            sub_o = df[(df.backbone == backbone) & (df.oracle == o)]
            vals = {}
            for B in d["ladder_budgets"]:
                s2 = sub_o[sub_o.budget == B]
                if s2.empty:
                    continue
                m = s2.groupby("setting")["auc_top10"].mean()
                fixed = best_fixed_setting(df, backbone, B, d["settings"])
                if fixed is None or fixed not in m.index:
                    continue
                vals[int(B)] = float(m.max() - m[fixed])
            if len(vals) >= 3:
                per_oracle_ceil[o] = vals
        slopes = []
        if per_oracle_ceil:
            rng = np.random.default_rng(11)
            keys = sorted(per_oracle_ceil)
            for _ in range(an["n_boot"] // 10):
                pick = rng.integers(0, len(keys), size=len(keys))
                budgets = sorted(per_oracle_ceil[keys[0]])
                ys_b = []
                for B in budgets:
                    ys_b.append(np.mean([per_oracle_ceil[keys[i]].get(B, np.nan)
                                         for i in pick]))
                ys_b = np.array(ys_b, dtype=float)
                if np.any(np.isnan(ys_b)):
                    continue
                slopes.append(np.polyfit(np.log(np.array(budgets, dtype=float)), ys_b, 1)[0])
        lo, hi = (float(np.percentile(slopes, 2.5)), float(np.percentile(slopes, 97.5))) \
            if slopes else (float("nan"), float("nan"))
        out[backbone] = {
            "ceiling_by_budget": {str(k): v for k, v in sorted(ceil.items())},
            "best_fixed_setting_by_budget": {str(k): v for k, v in sorted(chosen.items())},
            "best_fixed_setting_is_stable": len(set(chosen.values())) == 1,
            "slope_per_log_budget": slope,
            "slope_lo": lo, "slope_hi": hi,
            "non_increasing": bool(hi <= 0) if slopes else None,
        }
    any_increasing = any(v.get("non_increasing") is False for v in out.values())
    return {"per_backbone": out, "passed": (not any_increasing) if out else None}


# ==========================================================================
# C_FLOOR - the resolution floor
# ==========================================================================
def criterion_FLOOR(df: pd.DataFrame, rule: dict) -> dict:
    d, an = rule["design"], rule["analysis"]
    out = {}
    for backbone in sorted(df["backbone"].unique()):
        for B in d["ladder_budgets"]:
            sub = df[(df.backbone == backbone) & (df.budget == B)]
            if sub.empty:
                continue
            for a, b in itertools.combinations(d["settings"], 2):
                diffs = {}
                for o in sorted(sub["oracle"].unique()):
                    so = sub[sub.oracle == o]
                    xa = so[so.setting == a].set_index("seed")["auc_top10"]
                    xb = so[so.setting == b].set_index("seed")["auc_top10"]
                    common = xa.index.intersection(xb.index)
                    if len(common):
                        diffs[o] = list((xa[common] - xb[common]).values)
                if len(diffs) < 3:
                    continue
                flat = [x for v in diffs.values() for x in v]
                if flat and float(np.max(np.abs(flat))) == 0.0:
                    # Same degeneracy as in C_RES. Both variance components are
                    # zero here, which would make MDD zero and the contrast look
                    # trivially "detectable". It is not: there is nothing to
                    # detect, and that is a different statement.
                    out[f"{backbone}@{B}:{a}_vs_{b}"] = {
                        "degenerate": True,
                        "degenerate_reason": "all per-seed differences are exactly 0",
                        "sigma_oracle": 0.0, "sigma_seed": 0.0,
                        "variance_share_oracle": None, "observed_difference": 0.0,
                        "mdd_at_design": None, "mdd_floor": None,
                        "mdd_floor_at_23_oracles": None, "n_oracles_required": None,
                        "detectable_at_design": None,
                    }
                    continue
                vc = T.variance_components(diffs)
                observed = float(np.mean([np.mean(v) for v in diffs.values()]))
                out[f"{backbone}@{B}:{a}_vs_{b}"] = {
                    "sigma_oracle": vc.sigma_oracle,
                    "sigma_seed": vc.sigma_seed,
                    "variance_share_oracle": (
                        vc.sigma_oracle ** 2 / (vc.sigma_oracle ** 2 + vc.sigma_seed ** 2)
                        if (vc.sigma_oracle ** 2 + vc.sigma_seed ** 2) > 0 else None),
                    "observed_difference": observed,
                    "mdd_at_design": T.mdd(vc, alpha=an["alpha"], power=an["power"]),
                    "mdd_floor": T.mdd_floor(vc, alpha=an["alpha"], power=an["power"]),
                    "mdd_floor_at_23_oracles": T.mdd_floor(
                        vc, n_oracles=23, alpha=an["alpha"], power=an["power"]),
                    "n_oracles_required": T.n_oracles_required(
                        vc, abs(observed), alpha=an["alpha"], power=an["power"])
                    if abs(observed) > 0 else None,
                    "detectable_at_design": bool(abs(observed) >= T.mdd(
                        vc, alpha=an["alpha"], power=an["power"])),
                }
    return {"contrasts": out}


# ==========================================================================
# Verdict
# ==========================================================================
def verdict(status: dict, res: dict, shape: dict, pay: dict, scale: dict) -> dict:
    reasons = []
    if status["n_missing"] or status["n_errored"]:
        reasons.append(f"{status['n_missing']} missing and {status['n_errored']} errored "
                       f"cells, reported in `sweep_status`")
    if status["backbones_incomplete_and_EXCLUDED"]:
        reasons.append("backbones excluded for an incomplete grid: "
                       + ", ".join(sorted(status["backbones_incomplete_and_EXCLUDED"])))
    if status["backbones_absent"]:
        reasons.append("backbones with no records at all: "
                       + ", ".join(status["backbones_absent"]))
    if pay.get("available") and pay.get("passed") is False:
        return {"verdict": "THEORY-FAILS",
                "why": f"C_PAY: sign agreement {pay['sign_agreement']:.3f} "
                       f"(threshold 0.80), bound violation rate "
                       f"{pay['bound_violation_rate']:.3f} (threshold 0.05).",
                "notes": reasons}
    if res["passed"]:
        return {"verdict": "LADDER-RESOLVES",
                "why": f"C_RES: a setting contrast resolves at budget "
                       f"{res['smallest_resolving_budget']}.",
                "notes": reasons}
    return {"verdict": "LADDER-NULL-PERSISTS",
            "why": "C_RES: no setting contrast resolves at any ladder budget up to "
                   "the benchmark's official 10,000.",
            "notes": reasons}


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=None,
                    help="read records from here instead of Ladder/runs (used to "
                         "rehearse the pipeline on synthetic records)")
    args = ap.parse_args()

    rule = load_rule()
    print(f"rule verified  sha256 {rule['_sha256'][:16]}")
    df, status = load_cells(rule, Path(args.runs_dir) if args.runs_dir else None)
    if df.empty:
        # Two very different situations, and they must not print the same thing.
        if status["backbones_incomplete_and_EXCLUDED"]:
            print("REFUSED: records exist, but no backbone has a COMPLETE grid, so "
                  "there is nothing a criterion can be evaluated on.")
            for bb, d in sorted(status["backbones_incomplete_and_EXCLUDED"].items()):
                print(f"  {bb}: {d['rows_present']} of {d['rows_expected']} rows "
                      f"({d['rows_present'] / d['rows_expected']:.1%})")
            print("  The sweep is resume-safe: re-run Ladder/run_ladder.py to continue.")
        else:
            print("REFUSED: no Study 6 records on disk. Run Ladder/run_ladder.py first.")
        OUT_JSON.write_text(json.dumps({
            "prereg_sha256": rule["_sha256"],
            "declared_modal_outcome": rule["declared_modal_outcome"],
            "sweep_status": status,
            "verdict": {"verdict": "REFUSED",
                        "why": "no backbone has a complete grid",
                        "notes": []},
            "matched_declared": False,
        }, indent=2, default=str) + "\n")
        print(f"wrote {OUT_JSON.relative_to(ROOT)} (status only)")
        return 2
    print(f"cells: {len(df)} rows  |  analysed {status['backbones_complete_and_analysed']}"
          f"  |  excluded {sorted(status['backbones_incomplete_and_EXCLUDED'])}"
          f"  |  absent {status['backbones_absent']}")
    print(f"  missing {status['n_missing']}, errored {status['n_errored']}")

    res = criterion_RES(df, rule)
    shape = criterion_SHAPE(df, rule)
    pay = criterion_PAY(df, rule, shape)
    scale = criterion_SCALE(df, rule)
    floor = criterion_FLOOR(df, rule)
    v = verdict(status, res, shape, pay, scale)

    df.to_csv(OUT_CELLS, index=False)
    pd.DataFrame(shape["curves"]).to_csv(OUT_CURVE, index=False)
    OUT_JSON.write_text(json.dumps({
        "prereg_sha256": rule["_sha256"],
        "declared_modal_outcome": rule["declared_modal_outcome"],
        "sweep_status": status,
        "C_RES": res, "C_SHAPE": shape, "C_PAY": pay,
        "C_SCALE": scale, "C_FLOOR": floor,
        "verdict": v,
        "matched_declared": v["verdict"] == rule["declared_modal_outcome"],
    }, indent=2, default=str) + "\n")

    print("\n" + "=" * 74)
    print(f"VERDICT: {v['verdict']}")
    print(f"  {v['why']}")
    print(f"  declared modal outcome: {rule['declared_modal_outcome']}  "
          f"-> matched: {v['verdict'] == rule['declared_modal_outcome']}")
    for n in v["notes"]:
        print(f"  note: {n}")
    print("=" * 74)
    print(f"wrote {OUT_JSON.relative_to(ROOT)}")
    print(f"wrote {OUT_CELLS.relative_to(ROOT)}")
    print(f"wrote {OUT_CURVE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
