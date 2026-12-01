#!/usr/bin/env python
"""Freeze Study 7's rule - the admissible-selector bound test.

Run ONCE, before any Study 7 result exists. Refuses if the file is already there.

Study 7 exists because Study 6's C_PAY bound test was unsatisfiable by
construction, and Study 6's `THEORY-FAILS` verdict therefore stands unaltered.
Study 7 does NOT re-score Study 6. It freezes a corrected test as a separate
study with its own verdict, so that the correction is an auditable declaration
rather than a floating post-hoc degree of freedom.

    python Ladder/build_prereg_payoff2.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Ladder" / "preregistration_payoff2.json"


def canonical_json(obj) -> str:
    """Byte-for-byte identical to the chain's canonicaliser
    (src/phase1_stats.py, src/phase2_stats.py)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def build_rule() -> dict:
    return {
        "title": "Study 7 - the admissible-selector bound test for the "
                 "Probe-Payoff Inequality",
        "version": "1.0.0",
        "proposal_section": "none - this study is new. It follows from a defect "
                            "found in Study 6's own frozen criterion.",

        # ------------------------------------------------------------------
        "status_declaration": (
            "NEW AND PRE-REGISTERED, AND EXPLICITLY NOT BLIND. This study does not "
            "re-score Study 6 and cannot overturn it. Study 6's verdict is "
            "THEORY-FAILS and that verdict stands in the record permanently, "
            "together with the diagnosis below. Study 7 is a separate study with "
            "its own rule, its own criterion and its own verdict."
        ),

        # ------------------------------------------------------------------
        "why_this_study_exists": {
            "defect": (
                "Study 6's C_PAY bound test reads, verbatim: 'the fraction of cells "
                "in which the best policy's net lower confidence bound significantly "
                "exceeds the predicted margin G*(B-p) - D(B,p)'. The best policy was "
                "taken as the argmax of measured net over the policies present in "
                "Controller/controller_grid.csv. One of those policies is "
                "`oracle_best`, whose probe cost is 0.000000 by construction because "
                "it is given the answer rather than probing for it. `oracle_best` is "
                "the argmax in 32 of 32 cells. Its net therefore equals the hindsight "
                "ceiling G*(B) itself."
            ),
            "consequence": (
                "The test compares G*(B) against G*(B-p) - D(B,p): the ceiling "
                "against itself minus a strictly positive displacement cost. For any "
                "positive ceiling and any positive displacement the comparison is "
                "true, so the bound violation rate is 1.000 by construction and the "
                "criterion cannot be satisfied by any data. This is the same class of "
                "defect as Phase 2's gate, which was unsatisfiable by construction "
                "and returned REFUSED; that refusal was obeyed and so is this one."
            ),
            "what_was_not_done": (
                "Study 6's criterion, thresholds, ceiling definition and verdict were "
                "not edited, and analyze_ladder.py was not changed. The verdict was "
                "reported as it fell. The author stopped and asked, per CLAUDE.md, and "
                "the decision to freeze a separate corrected study rather than re-score "
                "the original was the user's."
            ),
        },

        # ------------------------------------------------------------------
        "blindness_declaration": {
            "seen_before_freezing": [
                "Study 6's complete C_PAY output for graph_ga, including the sign "
                "agreement 0.8333, the bound violation rate 1.000, and all 16 "
                "bound-test cells.",
                "The per-policy summary of Controller/controller_grid.csv for BOTH "
                "backbones it contains (graph_ga and reinvent): mean cost by policy, "
                "max and mean net by policy, and the counts of rows with net > 0 and "
                "with net_lo > 0.",
                "Specifically: that 0 of 160 admissible-selector rows in that grid "
                "have net_lo > 0.",
            ],
            "therefore": (
                "C_PAY2 as applied to Controller/controller_grid.csv is CONFIRMATORY, "
                "NOT PREDICTIVE. The author already knows the measured side of the "
                "comparison. This study must never be reported as a blind prediction "
                "of that grid, and a pass on C_PAY2 is weak evidence that the "
                "inequality holds - it is strong evidence only that the inequality is "
                "not refuted by the one dataset available, under a correction that was "
                "written down before it was computed."
            ),
            "genuinely_prospective_component": (
                "The PREDICTION side for reinvent does not exist at freeze time. "
                "Study 6 evaluated C_PAY for graph_ga only, because the bound needs a "
                "fitted ladder budget curve and a ladder ceiling, and reinvent has no "
                "ladder records. reinvent's 96 controller cells therefore cannot be "
                "evaluated until its ladder sweep runs. Freezing now means reinvent's "
                "predicted margins are specified before their inputs exist. The same "
                "holds for any further backbone added to the controller grid later. "
                "C_PAY2_PROSPECTIVE below is scored separately from C_PAY2 for exactly "
                "this reason, and only it may be described as a prediction."
            ),
        },

        # ------------------------------------------------------------------
        "hypotheses": {
            "H5_admissible_bound": (
                "Restricted to ADMISSIBLE selectors - those whose decision uses only "
                "information a probe of p calls can buy, and which are therefore "
                "charged that probe's cost - no selector's net gain significantly "
                "exceeds the predicted margin G*(B-p) - D(B,p) in more than 5% of "
                "cells. The hindsight policy is not an admissible selector: it is the "
                "ceiling term G* on the right-hand side of the inequality, and scoring "
                "it as a selector compares the ceiling with itself."
            ),
        },

        # ------------------------------------------------------------------
        "admissibility": {
            "definition": (
                "A policy in Controller/controller_grid.csv is ADMISSIBLE for the bound "
                "test if and only if its decision rule depends only on information "
                "obtainable from a probe of the cell's p oracle calls, and it is "
                "charged the probe cost for those calls."
            ),
            "operational_test": (
                "cost > 0 for every row of that policy in the grid. This is a "
                "mechanical, auditable restatement of the definition for this grid: "
                "every policy that probes is charged, and the only policy charged "
                "nothing is the one that does not probe because it is given the answer."
            ),
            "admissible_policies": ["bandit_etc", "cluster_tag", "gini_monotone",
                                    "knn1", "tree2"],
            "inadmissible_policies": ["oracle_best"],
            "inadmissible_rationale": (
                "`oracle_best` selects the best setting per oracle with hindsight and "
                "pays no probe. It is the empirical realisation of G*, the ceiling the "
                "inequality is built from. It is retained in the grid and reported, "
                "because the ceiling is a quantity of interest; it is excluded from the "
                "BOUND test only, where using it on both sides is circular."
            ),
            "frozen_before_scoring": (
                "The two lists above are frozen here by name. They may not be edited "
                "after C_PAY2 is computed, and a policy may not be reclassified to "
                "change the result."
            ),
        },

        # ------------------------------------------------------------------
        "design": {
            "source": "Controller/controller_grid.csv",
            "ladder_source": "Ladder/runs/ (Study 6 records, unmodified)",
            "backbones_in_grid": ["graph_ga", "reinvent"],
            "grid_budgets": [250, 500, 1000, 2000],
            "grid_probe_calls": [75, 150, 300, 600],
            "no_new_runs": (
                "Study 7 runs no optimizer. It is a re-analysis of records that already "
                "exist for graph_ga, and will consume reinvent's ladder records when "
                "and if they exist. Nothing in Ladder/runs/ is rewritten."
            ),
            "domain_restriction": (
                "A cell with p >= B is OUT OF DOMAIN: A(B-p) is undefined and the "
                "displacement cost is infinite. Study 6 scored four such cells "
                "(B=250, p in {300, 600}) with predicted_displacement = Infinity. "
                "Study 7 excludes out-of-domain cells from C_PAY2 and reports their "
                "count explicitly. This is declared before scoring and is a domain "
                "condition of the inequality, not a threshold."
            ),
        },

        # ------------------------------------------------------------------
        "analysis": {
            "alpha": 0.05,
            "ceiling_definition": (
                "UNCHANGED from Study 6, verbatim: G*(B) = mean over oracles of [best "
                "setting's AUC at B] minus the AUC at B of the single setting that is "
                "best on average across oracles. Substituting a different ceiling "
                "definition is prohibited, as it was in Study 6."
            ),
            "curve_source": (
                "The winning curve family and parameters from Study 6's C_SHAPE, read "
                "from Ladder/ladder_analysis.json. Not refitted."
            ),
            "violation_test": (
                "A cell is a violation if net_lo > margin, where net_lo is the 95% "
                "bootstrap lower bound of the admissible selector's net gain and "
                "margin = G*(B-p) - D(B,p). Identical in form to Study 6's test; the "
                "only change is which policies are eligible to be the argmax."
            ),
        },

        # ------------------------------------------------------------------
        "criteria": {
            "C_PAY2": {
                "statement": "Over in-domain cells of Controller/controller_grid.csv, "
                             "the fraction in which the best ADMISSIBLE selector's "
                             "net lower confidence bound exceeds the predicted margin "
                             "G*(B-p) - D(B,p). Scored on every backbone that has both "
                             "controller cells and a Study 6 ladder curve.",
                "gates": "H5. Pre-registered threshold: violation rate <= 0.05.",
                "evidential_status": "CONFIRMATORY - the author has seen the measured "
                                     "side. Never to be reported as a prediction.",
            },
            "C_PAY2_PROSPECTIVE": {
                "statement": "C_PAY2 restricted to backbones whose Study 6 ladder "
                             "curve did not exist when this rule was frozen, and whose "
                             "predicted margins were therefore unavailable to the "
                             "author. At freeze time that set is exactly {reinvent}, "
                             "plus any backbone later added to the controller grid.",
                "gates": "H5, on the prospective subset only. Same threshold, 0.05.",
                "evidential_status": "PREDICTIVE for the prediction side. Reportable as "
                                     "a prediction. NOT EVALUABLE until reinvent's "
                                     "ladder sweep completes; if it never runs, this "
                                     "criterion is reported as NOT EVALUATED, never as "
                                     "passed.",
            },
            "C_SIGN2": {
                "statement": "Sign agreement between predicted can_pay and measured "
                             "net sign, over admissible selectors only and in-domain "
                             "cells only. Descriptive companion to Study 6's 0.8333, "
                             "which was computed over all policies including the "
                             "hindsight one.",
                "gates": "nothing. Reported for comparison.",
            },
        },

        # ------------------------------------------------------------------
        "declared_modal_outcome": "PAYOFF-BOUND-HOLDS",
        "declared_modal_rationale": (
            "Declared with the measured side already seen, which is why this is "
            "labelled confirmatory and why the rationale is short: the author has read "
            "that 0 of 160 admissible-selector rows in the controller grid have "
            "net_lo > 0, so a violation would require a predicted margin below a "
            "negative net_lo. The honest expectation is therefore a pass, and a pass "
            "carries correspondingly little evidential weight. The prospective "
            "criterion is where the real test lies, and the author declares the same "
            "expectation there without having seen reinvent's predicted margins."
        ),

        "verdicts": {
            "PAYOFF-BOUND-HOLDS": "C_PAY2 violation rate <= 0.05. The Probe-Payoff "
                                  "Inequality is not refuted as an upper bound on "
                                  "admissible selectors. Reported with its "
                                  "confirmatory status attached, and with Study 6's "
                                  "THEORY-FAILS verdict reported alongside it, not "
                                  "in place of it.",
            "PAYOFF-BOUND-FAILS": "C_PAY2 violation rate > 0.05. An admissible "
                                  "selector beat the bound. The inequality is "
                                  "falsified on its own corrected terms, which is a "
                                  "far stronger refutation than Study 6's, and the "
                                  "derivation is reported as refuted.",
            "NOT-EVALUABLE": "No backbone has both controller cells and a Study 6 "
                             "ladder curve, so the bound cannot be computed at all.",
            "REFUSED": "The digest does not match, or an inadmissible policy was "
                       "scored as admissible, or out-of-domain cells were included "
                       "without being reported.",
        },

        # ------------------------------------------------------------------
        "prohibited": [
            "Re-scoring, editing or reinterpreting Study 6's C_PAY, its thresholds, "
            "its verdict or analyze_ladder.py. Study 6's THEORY-FAILS verdict stands.",
            "Editing the admissible or inadmissible policy lists after computing "
            "C_PAY2, or reclassifying any policy to change the result.",
            "Substituting a different ceiling definition, refitting the budget curve, "
            "or letting any controller number enter the prediction side.",
            "Describing C_PAY2 as a blind prediction, or reporting a C_PAY2 pass "
            "without its confirmatory status and without Study 6's verdict beside it.",
            "Reporting C_PAY2_PROSPECTIVE as passed before reinvent's ladder sweep "
            "has actually run.",
            "Re-freezing this file. If the digest stops matching, report the mismatch.",
            "Reporting any number that no command in this repository produced.",
        ],

        "environment_requirement": {
            "pytdc": "1.1.15",
            "rdkit": "2026.09.2",
            "scikit_learn": "1.2.2",
            "note": "Study 7 runs no oracle, so the oracle-version hazards do not "
                    "apply to it directly; they apply to the Study 6 records it reads, "
                    "exactly as documented there.",
        },
    }


def main() -> int:
    argparse.ArgumentParser().parse_args()

    if OUT.exists():
        raise SystemExit(
            f"REFUSED: {OUT.name} already exists. A frozen rule is never regenerated.")

    rule = build_rule()
    digest = hashlib.sha256(canonical_json(rule).encode()).hexdigest()
    out = dict(rule)
    out["_sha256"] = digest
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"  sha256 {digest}")
    print(f"  declared_modal_outcome: {rule['declared_modal_outcome']}")
    print(f"  admissible:   {rule['admissibility']['admissible_policies']}")
    print(f"  inadmissible: {rule['admissibility']['inadmissible_policies']}")
    print("  evidential status: C_PAY2 CONFIRMATORY; "
          "C_PAY2_PROSPECTIVE predictive, not yet evaluable")
    print("\nCommit this file BEFORE running Ladder/analyze_payoff2.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
