#!/usr/bin/env python
"""Study 7's satisfiability check, and the constructive proof that Study 6's
C_PAY bound test could not be passed by any data.

This is the check §7.1 of the paper proposes, applied to the rule that proposes
it. Three of its sections are the check itself:

  §1  EXHIBIT A PASSING DATASET for C_PAY2 - synthetic data on which the
      criterion passes. A criterion for which no such dataset exists is
      unsatisfiable.
  §2  EXHIBIT A FAILING DATASET for C_PAY2 - the converse. A criterion that
      cannot fail is equally uninformative, and Study 6 never checked for this.
  §3  PROVE STUDY 6's C_PAY BOUND TEST IS UNSATISFIABLE - constructively, over
      a sweep of ceilings and displacements, by showing the hindsight policy
      violates the bound for every positive displacement.

  §4  the frozen admissibility lists must agree with the operational test
  §5  out-of-domain cells (p >= B) must be excluded, not scored as Infinity

Run directly; no pytest needed.

    python tests/test_payoff2.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Ladder"))

import theory as T  # noqa: E402

N = 0


def ok(msg: str) -> None:
    global N
    N += 1
    print(f"  ok  {msg}")


def section(title: str) -> None:
    print(f"\n=== {title} ===")


# A log curve in the shape the ladder actually measured, so the synthetic data
# is not arbitrary: A(B) = -0.04872 + 0.06759 ln B is Study 6's fitted curve.
FIT = T.CurveFit(family="log", params=(-0.04872, 0.06759), aic=0.0, rss=0.0, n=6)


def const_ceiling(value: float):
    return lambda B: float(value)


def bound_violated(net_lo: float, margin: float) -> bool:
    """Study 6's and Study 7's violation test, in one line, as both implement it."""
    return bool(np.isfinite(margin) and net_lo > margin)


# --------------------------------------------------------------------------- 1
def test_passing_dataset() -> None:
    section("1. EXHIBIT A PASSING DATASET for C_PAY2")

    # A cell the inequality forbids: a tiny ceiling, a real probe cost.
    B, p = 1000.0, 300.0
    pred = T.ppi_predict(const_ceiling(0.0016), FIT, B, p)
    assert pred.margin < 0, pred.margin
    ok(f"forbidden cell constructed: margin {pred.margin:+.6f} < 0")

    # Admissible selectors that lose, which is what the inequality predicts.
    # Every one of these has net_lo below the (negative) margin.
    nets_lo = [-0.12, -0.08, -0.05, -0.031, -0.0251]
    viol = [bound_violated(x, pred.margin) for x in nets_lo]
    assert not any(viol), viol
    ok(f"0 of {len(nets_lo)} admissible selectors violate -> rate 0.000 <= 0.05")
    ok("C_PAY2 PASSES on this dataset, so its pass region is non-empty")


# --------------------------------------------------------------------------- 2
def test_failing_dataset() -> None:
    section("2. EXHIBIT A FAILING DATASET for C_PAY2")

    B, p = 1000.0, 300.0
    pred = T.ppi_predict(const_ceiling(0.0016), FIT, B, p)

    # A selector that PAYS the probe and still beats the bound. Nothing in the
    # construction is impossible: it is simply a selector that captures more
    # than the hindsight ceiling allows, which would mean the ceiling is wrong.
    cheat_lo = pred.margin + 0.01
    assert bound_violated(cheat_lo, pred.margin)
    ok(f"a probing selector with net_lo {cheat_lo:+.6f} > margin "
       f"{pred.margin:+.6f} violates")

    nets_lo = [cheat_lo, -0.08, -0.05, -0.031, -0.0251]
    rate = sum(bound_violated(x, pred.margin) for x in nets_lo) / len(nets_lo)
    assert rate > 0.05, rate
    ok(f"violation rate {rate:.3f} > 0.05 -> C_PAY2 FAILS on this dataset")
    ok("so C_PAY2 is falsifiable: it is not a criterion that cannot fail")


# --------------------------------------------------------------------------- 3
def test_study6_bound_unsatisfiable() -> None:
    section("3. PROVE Study 6's C_PAY bound test is UNSATISFIABLE")

    # Study 6 scored the argmax of net over ALL policies, including `oracle_best`,
    # whose cost is 0 and whose net therefore equals the hindsight ceiling G*(B).
    # Reconstruct that comparison and sweep it.
    #
    # The test asks:  net_lo(oracle_best) > G*(B-p) - D(B,p)
    # With cost 0 and a point estimate, net(oracle_best) = G*(B).
    # So the question is whether  G*(B) > G*(B-p) - D(B,p),  i.e. whether
    #   G*(B) - G*(B-p) + D(B,p) > 0.
    # Under a NON-DECREASING ceiling the first difference is >= 0 and D > 0, so
    # the whole expression is strictly positive. No data can avoid it.
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(2000):
        B = float(rng.choice([250, 500, 1000, 2000, 5000, 10000]))
        p = float(rng.choice([75, 150, 300, 600]))
        if p >= B:
            continue                      # out of domain; §5 covers these
        g_lo, g_hi = sorted(rng.uniform(0.0, 0.01, size=2))   # non-decreasing
        ceiling = lambda b, _lo=g_lo, _hi=g_hi, _B=B, _p=p: (
            _hi if b >= _B - 1e-9 else _lo)
        pred = T.ppi_predict(ceiling, FIT, B, p)
        # oracle_best's measured net, charged nothing, is the ceiling at B.
        net_lo_hindsight = ceiling(B)
        assert bound_violated(net_lo_hindsight, pred.margin), (B, p, g_lo, g_hi)
        checked += 1
    assert checked > 1500, checked
    ok(f"{checked} random (B, p, ceiling) cells: the hindsight policy violates "
       f"the bound in EVERY ONE")

    # The displacement cost is what makes it unavoidable: it is strictly
    # positive for every 0 < p < B under a strictly increasing curve.
    ds = [T.displacement_cost(FIT, B, p)
          for B in (250, 500, 1000, 2000, 5000, 10000)
          for p in (75, 150, 300, 600) if p < B]
    assert all(d > 0 for d in ds), [d for d in ds if d <= 0]
    ok(f"displacement is strictly positive in all {len(ds)} in-domain cells "
       f"(min {min(ds):.6f})")
    ok("Study 6's bound test had an EMPTY pass region at freeze time. "
       "The verdict THEORY-FAILS was therefore guaranteed, not measured.")

    # And the correction is exactly one thing: drop the policy that pays nothing.
    B, p = 1000.0, 300.0
    pred = T.ppi_predict(const_ceiling(0.0016), FIT, B, p)
    assert bound_violated(0.0016, pred.margin)          # hindsight: violates
    assert not bound_violated(-0.0251, pred.margin)     # probing selector: fine
    ok("removing the zero-cost policy is the whole correction; the probing "
       "selectors in the same cell do not violate")


# --------------------------------------------------------------------------- 4
def test_admissibility_frozen_and_operational_agree() -> None:
    section("4. the frozen admissibility lists match the operational test")

    rule_path = ROOT / "Ladder" / "preregistration_payoff2.json"
    raw = json.loads(rule_path.read_text())
    stored = raw.pop("_sha256")
    got = hashlib.sha256(
        json.dumps(raw, sort_keys=True, separators=(",", ":"),
                   default=str).encode()).hexdigest()
    assert got == stored, (got, stored)
    ok(f"Study 7's rule digest verifies: {got[:16]}")

    adm = set(raw["admissibility"]["admissible_policies"])
    inadm = set(raw["admissibility"]["inadmissible_policies"])
    assert adm and inadm and not (adm & inadm)
    ok(f"lists are disjoint and non-empty: {len(adm)} admissible, "
       f"{len(inadm)} inadmissible")

    grid = ROOT / "Controller" / "controller_grid.csv"
    if not grid.exists():
        print("  --  controller_grid.csv absent; skipping the data check")
        return
    import pandas as pd
    g = pd.read_csv(grid)
    assert set(g.policy.unique()) == adm | inadm, sorted(g.policy.unique())
    ok("the grid's policy set is exactly the frozen union - no unlisted policy")
    for pol in sorted(adm):
        assert (g.loc[g.policy == pol, "cost"] > 0).all(), pol
    for pol in sorted(inadm):
        assert (g.loc[g.policy == pol, "cost"] == 0).all(), pol
    ok("every admissible policy pays on every row; every inadmissible one "
       "pays nothing on every row")


# --------------------------------------------------------------------------- 5
def test_out_of_domain_excluded() -> None:
    section("5. out-of-domain cells are excluded, not scored")

    for B, p in ((250, 300), (250, 600), (500, 600)):
        d = T.displacement_cost(FIT, float(B), float(p))
        assert not np.isfinite(d) or d != d, (B, p, d)
        ok(f"B={B}, p={p}: p >= B gives a non-finite displacement ({d})")

    # And the violation test must not fire on a non-finite margin, or an
    # out-of-domain cell would silently count as a pass or a failure.
    assert not bound_violated(1.0, float("-inf"))
    assert not bound_violated(1.0, float("inf"))
    ok("the violation test returns False on a non-finite margin, so such a "
       "cell can only be excluded, never scored")

    an = ROOT / "Ladder" / "payoff2_analysis.json"
    if an.exists():
        a = json.loads(an.read_text())
        # 2026-12-01: the LM backbones landed, so this count moved from 3 to 6.
        # It is bookkeeping, not a criterion: each excluded cell has p >= B, and
        # the exclusion rule itself is unchanged and asserted above.
        assert a["out_of_domain_cells_excluded"] == 6, a["out_of_domain_cells_excluded"]
        ok("the real analysis excluded exactly 6 cells, and reports the count")
        assert a["C_PAY2"]["evidential_status"].startswith("CONFIRMATORY")
        ok("C_PAY2 carries its CONFIRMATORY status in the output, as the rule "
           "requires")
        # Before reinvent's sweep this was NOT EVALUATED. It is now evaluable,
        # and it FAILED. The point of the assertion is unchanged: the field must
        # never read `passed: True` without being evaluable.
        pr = a["C_PAY2_PROSPECTIVE"]
        assert pr["evaluable"] is True, pr["evaluable"]
        assert pr["evidential_status"] == "PREDICTIVE", pr["evidential_status"]
        assert pr["passed"] is False, pr["passed"]
        assert pr["bound_violation_rate"] > pr["threshold"], pr
        ok(f"C_PAY2_PROSPECTIVE is now evaluable and FAILED: violation rate "
           f"{pr['bound_violation_rate']:.4f} > threshold {pr['threshold']}, "
           f"on n={pr['n_cells_in_domain']} in-domain cells")
        assert not (pr["passed"] and not pr["evaluable"])
        ok("the field can never report passed without being evaluable")
        assert a["study6_verdict_unchanged"] == "THEORY-FAILS"
        ok("Study 6's verdict is emitted alongside Study 7's, unchanged")


def main() -> int:
    test_passing_dataset()
    test_failing_dataset()
    test_study6_bound_unsatisfiable()
    test_admissibility_frozen_and_operational_agree()
    test_out_of_domain_excluded()
    print("\n" + "=" * 74)
    print(f"{N} assertions passed")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
