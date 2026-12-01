#!/usr/bin/env python
"""Study 7 - the admissible-selector bound test.

Scores C_PAY2, C_PAY2_PROSPECTIVE and C_SIGN2 under
`Ladder/preregistration_payoff2.json`, and REFUSES on a digest mismatch.

Study 7 re-analyses records that already exist. It runs no optimizer, writes
nothing into `Ladder/runs/`, and does not touch Study 6's analysis or verdict.

The ceiling interpolator and the ceiling definition are IMPORTED from
`analyze_ladder.py` rather than reimplemented, so the margin computed here is
identical by construction to the one Study 6 computed.

    python Ladder/analyze_payoff2.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Ladder"))

import theory as T                                   # noqa: E402
from analyze_ladder import (                          # noqa: E402
    CONTROLLER_GRID, _interp_ceiling, ceiling_curve, load_cells,
)

RULE = ROOT / "Ladder" / "preregistration_payoff2.json"
LADDER_AN = ROOT / "Ladder" / "ladder_analysis.json"
OUT = ROOT / "Ladder" / "payoff2_analysis.json"


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def load_rule() -> dict:
    if not RULE.exists():
        raise SystemExit(f"REFUSED: {RULE.name} not found. "
                         "Run Ladder/build_prereg_payoff2.py and commit it first.")
    raw = json.loads(RULE.read_text())
    stored = raw.get("_sha256")
    rule = {k: v for k, v in raw.items() if k != "_sha256"}
    got = hashlib.sha256(canonical_json(rule).encode()).hexdigest()
    if got != stored:
        raise SystemExit("REFUSED: digest mismatch on "
                         f"{RULE.name}\n  stored {stored}\n  got    {got}\n"
                         "The frozen rule changed. Find out what changed; "
                         "do not re-freeze.")
    print(f"rule {RULE.name}  sha256 {got[:16]}  verified")
    return rule


def check_admissibility(grid: pd.DataFrame, rule: dict) -> None:
    """The frozen lists must agree with the operational test (cost > 0).

    A disagreement means the grid is not the grid the rule was written against,
    and the correct response is REFUSED, not a reclassification.
    """
    adm = set(rule["admissibility"]["admissible_policies"])
    inadm = set(rule["admissibility"]["inadmissible_policies"])
    present = set(grid["policy"].unique())

    if present != adm | inadm:
        raise SystemExit(
            "REFUSED: the grid's policy set does not match the frozen lists.\n"
            f"  grid        {sorted(present)}\n"
            f"  frozen      {sorted(adm | inadm)}\n"
            "A policy may not be reclassified to change the result.")

    for pol in sorted(present):
        costs = grid.loc[grid.policy == pol, "cost"]
        probes = bool((costs > 0).all())
        declared = pol in adm
        if probes != declared:
            raise SystemExit(
                f"REFUSED: policy '{pol}' is declared "
                f"{'admissible' if declared else 'inadmissible'} but the "
                f"operational test (cost > 0 on every row) says "
                f"{'admissible' if probes else 'inadmissible'}.")
    print(f"admissibility verified  admissible={sorted(adm)}  "
          f"inadmissible={sorted(inadm)}")


def main() -> int:
    rule = load_rule()
    if not LADDER_AN.exists():
        raise SystemExit(f"REFUSED: {LADDER_AN.name} not found. "
                         "Run Ladder/analyze_ladder.py first.")
    if not CONTROLLER_GRID.exists():
        raise SystemExit(f"REFUSED: {CONTROLLER_GRID.name} not found.")

    ladder = json.loads(LADDER_AN.read_text())
    shape = ladder["C_SHAPE"]["per_backbone"]
    grid = pd.read_csv(CONTROLLER_GRID)
    check_admissibility(grid, rule)

    adm = set(rule["admissibility"]["admissible_policies"])
    ladder_rule_raw = json.loads(
        (ROOT / "Ladder" / "preregistration_ladder.json").read_text())
    ladder_rule = {k: v for k, v in ladder_rule_raw.items() if k != "_sha256"}
    df, _status = load_cells(ladder_rule)

    # Backbones whose ladder curve did not exist when Study 7 was frozen are the
    # prospective set. The rule names it; we recompute it from the frozen rule
    # rather than from what happens to be on disk now, so that running this
    # script later cannot quietly move a backbone out of the prospective set.
    prospective = set(rule["design"]["backbones_in_grid"]) - set(shape)
    frozen_prospective = {"reinvent"}
    print(f"prospective set at freeze time: {sorted(frozen_prospective)}; "
          f"not-yet-fitted now: {sorted(prospective)}")

    rows, skipped = [], []
    for backbone in sorted(grid["backbone"].unique()):
        if backbone not in shape:
            skipped.append(backbone)
            continue
        info = shape[backbone]
        fit = T.CurveFit(family=info["best_family"], params=tuple(info["params"]),
                         aic=0.0, rss=0.0, n=len(info["points"]))
        ceil_fn = _interp_ceiling(ceiling_curve(df, ladder_rule, backbone))

        sub = grid[grid.backbone == backbone]
        for (B, p), cell in sub.groupby(["budget", "probe_calls"]):
            in_domain = bool(p < B)
            pred = T.ppi_predict(ceil_fn, fit, float(B), float(p))
            elig = cell[cell.policy.isin(adm)]
            if elig.empty:
                continue
            best = elig.loc[elig["net"].idxmax()]
            margin = float(pred.margin)
            rows.append({
                "backbone": backbone, "budget": int(B), "probe_calls": int(p),
                "in_domain": in_domain,
                "predicted_ceiling": float(pred.ceiling),
                "predicted_displacement": float(pred.displacement),
                "predicted_margin": margin,
                "predicted_can_pay": bool(pred.can_pay),
                "best_admissible_policy": str(best["policy"]),
                "measured_net": float(best["net"]),
                "measured_net_lo": float(best["net_lo"]),
                "measured_net_positive": bool(best["net"] > 0),
                "bound_violated": bool(np.isfinite(margin)
                                       and float(best["net_lo"]) > margin),
                # sign test, over admissible selectors only
                "sign_agrees": bool(bool(pred.can_pay) == bool(best["net"] > 0)),
            })

    if not rows:
        verdict, detail = "NOT-EVALUABLE", (
            "No backbone has both controller cells and a Study 6 ladder curve.")
        out = {"prereg_sha256": rule and None, "verdict": verdict, "detail": detail}
        OUT.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\nVERDICT: {verdict}\n  {detail}")
        return 0

    R = pd.DataFrame(rows)
    ind = R[R.in_domain]
    n_out = int((~R.in_domain).sum())

    n_cells = len(ind)
    n_viol = int(ind.bound_violated.sum())
    rate = (n_viol / n_cells) if n_cells else float("nan")

    pro = ind[ind.backbone.isin(frozen_prospective)]
    pro_eval = len(pro) > 0
    pro_rate = (int(pro.bound_violated.sum()) / len(pro)) if pro_eval else None

    sign2 = float(ind.sign_agrees.mean()) if n_cells else float("nan")

    passed = bool(rate <= 0.05)
    verdict = "PAYOFF-BOUND-HOLDS" if passed else "PAYOFF-BOUND-FAILS"

    out = {
        "prereg_sha256": hashlib.sha256(
            canonical_json({k: v for k, v in
                            json.loads(RULE.read_text()).items()
                            if k != "_sha256"}).encode()).hexdigest(),
        "declared_modal_outcome": rule["declared_modal_outcome"],
        "backbones_scored": sorted(R.backbone.unique()),
        "backbones_absent_no_ladder_curve": sorted(skipped),
        "out_of_domain_cells_excluded": n_out,
        "C_PAY2": {
            "evidential_status": "CONFIRMATORY - the measured side was seen before "
                                 "this rule was frozen; not a blind prediction",
            "n_cells_in_domain": n_cells,
            "bound_violations": n_viol,
            "bound_violation_rate": rate,
            "threshold": 0.05,
            "passed": passed,
            "best_admissible_net_max": float(ind.measured_net.max()),
            "n_cells_with_net_lo_above_zero": int((ind.measured_net_lo > 0).sum()),
        },
        "C_PAY2_PROSPECTIVE": {
            "evidential_status": "PREDICTIVE" if pro_eval else "NOT EVALUATED",
            "frozen_prospective_backbones": sorted(frozen_prospective),
            "evaluable": pro_eval,
            "n_cells_in_domain": int(len(pro)),
            "bound_violation_rate": pro_rate,
            "threshold": 0.05,
            "passed": (bool(pro_rate <= 0.05) if pro_eval else None),
            "note": ("Not evaluable until reinvent's ladder sweep completes. "
                     "Reported as NOT EVALUATED, never as passed."),
        },
        "C_SIGN2": {
            "sign_agreement_admissible_only": sign2,
            "n": n_cells,
            "gates": "nothing",
            "study6_sign_agreement_all_policies": 0.8333333333333334,
        },
        "verdict": verdict,
        "study6_verdict_unchanged": "THEORY-FAILS",
        "cells": rows,
    }
    OUT.write_text(json.dumps(out, indent=2, default=str) + "\n")

    print(f"\ncells: {len(R)} total | {n_cells} in-domain | "
          f"{n_out} out-of-domain excluded")
    print(f"backbones scored: {sorted(R.backbone.unique())} | "
          f"absent (no ladder curve): {sorted(skipped)}")
    print("=" * 74)
    print(f"VERDICT: {verdict}")
    print(f"  C_PAY2  violations {n_viol}/{n_cells} = {rate:.3f} "
          f"(threshold <= 0.05)  -> {'pass' if passed else 'FAIL'}")
    print(f"          max admissible net {ind.measured_net.max():+.6f}; "
          f"cells with net_lo > 0: {int((ind.measured_net_lo > 0).sum())}")
    print(f"          evidential status: CONFIRMATORY, not a blind prediction")
    print(f"  C_PAY2_PROSPECTIVE  "
          f"{'NOT EVALUATED - reinvent ladder absent' if not pro_eval else f'{pro_rate:.3f}'}")
    print(f"  C_SIGN2 sign agreement, admissible only: {sign2:.4f} "
          f"(Study 6, all policies: 0.8333)")
    print(f"  Study 6's verdict is unchanged: THEORY-FAILS")
    print("=" * 74)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
