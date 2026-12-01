#!/usr/bin/env python
"""Reproduce Table 2 of the paper: the post-hoc decomposition of C_PAY.

This is the script the paper's Reproducibility Statement refers to. It reads
only frozen artifacts and recomputes the three rows of Table 2 from scratch:

    python code/reproduce_table2.py

WHAT IT SHOWS. The pre-registered C_PAY criterion selects, per cell, the policy
with the highest measured net gain and tests THAT policy against the margin.
One of the six policies in the controller grid is `oracle_best`: the per-oracle
hindsight choice, recorded with cost exactly 0 on every row. It is inadmissible
under the paper's Definition 2.1 -- it is the ceiling itself, not a selector,
and pays nothing for the information it uses -- so the Probe-Payoff Inequality
makes no claim about it. It nevertheless has the highest net gain in every
cell, so the frozen criterion tests the inequality against the one object the
inequality excludes.

This is DIAGNOSIS, NOT A RE-SCOPING. The verdict is THEORY-FAILS under all
three specifications. No threshold, criterion or policy set was changed to
reach a different verdict, and none may be.

Inputs (relative to the handoff root):
    results/ladder_analysis.json          the frozen analysis output
    code/Controller/controller_grid.csv   the controller study's measured grid
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GRID = ROOT / "code" / "Controller" / "controller_grid.csv"
ANALYSIS = ROOT / "results" / "ladder_analysis.json"

SIGN_THRESHOLD = 0.80          # frozen in preregistration_ladder.json
VIOLATION_THRESHOLD = 0.05     # frozen in preregistration_ladder.json


def load():
    rows = list(csv.DictReader(GRID.open()))
    a = json.loads(ANALYSIS.read_text())
    pred = {(c["backbone"], c["budget"], c["probe_calls"]): c
            for c in a["C_PAY"]["cells"]}
    cells = defaultdict(list)
    for r in rows:
        cells[(r["backbone"], int(r["budget"]), int(r["probe_calls"]))].append(r)
    return a, pred, cells


def evaluate(pred, cells, keep_policy, keep_cell):
    """Return (sign_agreement, n_sign, n_violations, n_bound, by_policy)."""
    n_sign = n_ok = n_bound = n_viol = 0
    by_policy = defaultdict(int)
    for key, rs in cells.items():
        p = pred.get(key)
        if p is None or not keep_cell(p):
            continue
        sub = [r for r in rs if keep_policy(r)]
        if not sub:
            continue
        for r in sub:
            n_sign += 1
            if bool(p["predicted_can_pay"]) == bool(float(r["net"]) > 0):
                n_ok += 1
        best = max(sub, key=lambda r: float(r["net"]))
        n_bound += 1
        if float(best["net_lo"]) > p["predicted_margin"]:
            n_viol += 1
            by_policy[best["policy"]] += 1
    return n_ok / n_sign, n_sign, n_viol, n_bound, dict(by_policy)


def main() -> int:
    a, pred, cells = load()

    admissible = lambda r: float(r["cost"]) > 0        # Definition 2.1
    in_domain = lambda c: math.isfinite(c["predicted_margin"])   # p < B
    always = lambda _: True

    specs = [
        ("as pre-registered", always, always),
        ("admissible only", admissible, always),
        ("admissible, in-domain", admissible, in_domain),
    ]

    print("=" * 74)
    print("TABLE 2 -- post-hoc decomposition of C_PAY")
    print("=" * 74)
    print(f"{'specification':<24}{'sign':>8}{'violations':>18}{'gate':>8}")
    print("-" * 74)
    out = []
    for label, kp, kc in specs:
        sign, n_sign, n_viol, n_bound, who = evaluate(pred, cells, kp, kc)
        rate = n_viol / n_bound
        gate = "PASS" if (sign >= SIGN_THRESHOLD
                          and rate <= VIOLATION_THRESHOLD) else "fail"
        frac = f"{n_viol}/{n_bound} = {rate:5.1%}"
        print(f"{label:<24}{sign:>8.3f}{frac:>18}{gate:>8}")
        out.append((label, sign, n_sign, n_viol, n_bound, who))
    print("-" * 74)
    for label, sign, n_sign, n_viol, n_bound, who in out:
        print(f"  {label}: n={n_sign} policy predictions; "
              f"violations attributed to {who or '{}'}")

    # Cross-check against the frozen analysis: row 1 must match exactly.
    frozen = a["C_PAY"]
    assert abs(out[0][1] - frozen["sign_agreement"]) < 1e-12, "sign mismatch"
    assert out[0][3] == frozen["bound_violations"], "violation count mismatch"
    assert out[0][4] == frozen["n_bound_cells"], "bound-cell count mismatch"
    print("\nCROSS-CHECK: row 1 reproduces the frozen C_PAY exactly")
    print(f"  sign_agreement     {frozen['sign_agreement']:.10f}")
    print(f"  bound_violations   {frozen['bound_violations']}/"
          f"{frozen['n_bound_cells']}")
    print(f"  C_PAY passed       {frozen['passed']}")
    print(f"\nStudy 6 verdict (unchanged, frozen): "
          f"{a['verdict']['verdict']}")
    print("The verdict is THEORY-FAILS under every specification above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
