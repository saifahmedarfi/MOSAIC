#!/usr/bin/env python
"""Freeze Study 6's rule. Run ONCE, before any Study 6 result exists.

Refuses if the file is already there. A frozen rule is never regenerated: if the
digest stops matching, that is the mechanism working, and the answer is to find
out what changed, not to re-freeze.

    python Ladder/build_prereg.py --seeds 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Ladder" / "preregistration_ladder.json"


def canonical_json(obj) -> str:
    """Byte-for-byte identical to the chain's canonicaliser
    (src/phase1_stats.py, src/phase2_stats.py)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def build_rule(seeds: list[int]) -> dict:
    return {
        "title": "Study 6 - the budget ladder, the Probe-Payoff Inequality, "
                 "and the resolution floor",
        "version": "1.0.0",
        "proposal_section": "none - this study is new. It answers the question every "
                            "prior study in this project deferred: what happens at the "
                            "benchmark's official budget.",

        # ------------------------------------------------------------------
        "status_declaration": (
            "NEW AND PRE-REGISTERED. This study is not part of the Phase 0-3 "
            "falsification chain and cannot overturn any verdict in it. Every prior "
            "study ran at 1,000 oracle calls; PMO's official budget is 10,000. Budget "
            "is on the project's do-not-adjust list, so this is not a re-run of any "
            "existing study at a new budget - it is a separate study with its own "
            "frozen rule, its own criteria and its own verdict. The author has seen "
            "every prior result in this project, including Study 5's headroom ceiling "
            "and the exploratory controller evaluation; the declared modal outcome "
            "below is stated in full knowledge of them, which is why it is declared "
            "rather than left implicit."
        ),

        # ------------------------------------------------------------------
        "hypotheses": {
            "H1_resolution": (
                "There exists an oracle budget B* <= 10,000 at which AUC-top-10 "
                "separates at least one pair of exploration settings, with the 95% "
                "oracle-bootstrap interval of the paired difference excluding zero "
                "after Holm correction."
            ),
            "H2_shape": (
                "The budget-performance curve A(B) for a fixed setting is concave and "
                "is best described, by AICc among {log, power, saturating}, by the "
                "logarithmic form A(B) = alpha + beta*ln(B)."
            ),
            "H3_payoff": (
                "The Probe-Payoff Inequality, evaluated using ONLY the ladder - the "
                "fitted budget curve and the hindsight oracle-best ceiling - predicts "
                "the sign of the net gain measured independently in the controller "
                "study, in at least 80% of that study's grid cells. The inequality is "
                "additionally an UPPER BOUND: the measured net gain of the best policy "
                "in a cell must not significantly exceed the predicted margin "
                "G*(B-p) - D(B,p). A significant violation falsifies the bound, which "
                "is a stronger and more informative test than sign agreement."
            ),
            "H4_ceiling_scaling": (
                "The oracle-best ceiling G*(B) does not increase with budget. If it "
                "decreases while the proportional-probe displacement cost stays "
                "constant (the H2 corollary), then budget-charged selection becomes "
                "HARDER at larger budgets, not easier."
            ),
        },

        # ------------------------------------------------------------------
        "design": {
            "unit_of_analysis": "oracle",
            "oracles": [
                "amlodipine_mpo", "fexofenadine_mpo", "median1", "median2",
                "osimertinib_mpo", "perindopril_mpo", "ranolazine_mpo",
                "sitagliptin_mpo", "zaleplon_mpo",
            ],
            "oracle_provenance": (
                "The nine survivors of the chain's reproduction gate "
                "(Phase 3/phase3_reproduction_gate.json). Fixed here so the ladder is "
                "comparable with Studies 3 and 5. None of the nine is an sklearn-backed "
                "oracle, so the scikit-learn 1.2.2 hazard does not apply to this study; "
                "the environment nonetheless pins 1.2.2."
            ),
            "settings": ["explore_low", "explore_mid", "explore_high"],
            "seeds": seeds,
            "budget_top": 10000,
            "ladder_budgets": [250, 500, 1000, 2000, 5000, 10000],
            "truncation_licence": (
                "Each cell is run ONCE to 10,000 calls and the smaller budgets are "
                "recomputed from the recorded call buffer. tests/test_ladder.py asserts "
                "that AUC-top-10 from a truncated buffer equals AUC-top-10 from an "
                "oracle that really stopped at that budget, to 1e-10. The ladder "
                "budgets are a subset of the controller study's grid budgets "
                "(250, 500, 1000, 2000) extended to PMO's official 10,000, so the H3 "
                "prediction test needs no interpolation at the controller's cells."
            ),
            "primary_metric": "auc_top10",
            "secondary_metrics": ["top10_mean", "top10_diversity", "n_scaffolds",
                                  "yield_rate"],
        },

        # ------------------------------------------------------------------
        "backbones": {
            "all": ["graph_ga", "reinvent", "augmented_memory", "mol_ga", "genetic_gfn"],
            "local": ["graph_ga", "mol_ga", "reinvent", "augmented_memory"],
            "gpu_required": ["genetic_gfn"],
            "note": (
                "Proposal 7.2 named five backbones and the chain ran three. The two it "
                "never added are mol_ga (Tripp & Hernandez-Lobato, arXiv 2310.09267) and "
                "genetic_gfn (Kim et al., NeurIPS 2024). mol_ga is reimplemented in "
                "Ladder/ladder_lib.py and runs on CPU. genetic_gfn trains a GFlowNet and "
                "needs a GPU; it is declared here, before any result, as NOT RUN on this "
                "machine. If it is never run, every criterion below is evaluated on the "
                "backbones that were, and the absence is reported as an absence. A "
                "backbone that fails to run is never silently dropped from a criterion."
            ),
            "exploration_knob": {
                "graph_ga": "mutation_rate in {0.001, 0.01, 0.05}",
                "mol_ga": "crossover_mut_rate in {0.001, 0.01, 0.05} - aligned with graph_ga",
                "reinvent": "sigma in {1000, 500, 128}",
                "augmented_memory": "sigma in {1000, 500, 128}",
                "genetic_gfn": "to be the published exploration knob; NOT RUN here",
            },
        },

        # ------------------------------------------------------------------
        "analysis": {
            "alpha": 0.05,
            "power": 0.80,
            "n_boot": 10000,
            "bootstrap": "resample the oracles with replacement; the oracle is the unit",
            "multiplicity": "Holm, applied within each budget across the three "
                            "setting-pair contrasts and across backbone contrasts",
            "curve_families": ["log", "power", "saturating"],
            "model_selection": "AICc, lowest wins",
            "ceiling_definition": (
                "G*(B) = mean over oracles of [best setting's AUC at B] minus the AUC at "
                "B of the single setting that is best on average across oracles. Both "
                "terms read from the same runs; the first uses hindsight, which is "
                "exactly what makes it a ceiling."
            ),
            "controller_grid_source": "Controller/controller_grid.csv",
        },

        # ------------------------------------------------------------------
        "criteria": {
            "C_RES": {
                "statement": "At each ladder budget, does any setting-pair contrast have "
                             "a 95% oracle-bootstrap CI excluding zero after Holm?",
                "gates": "H1. Reports the smallest resolving budget B*, or NONE.",
            },
            "C_SHAPE": {
                "statement": "Which curve family has the lowest AICc for A(B), per "
                             "backbone, and is the fitted curve concave over the "
                             "measured range?",
                "gates": "H2. The winning family is used for every displacement cost "
                         "computed in C_PAY.",
            },
            "C_PAY": {
                "statement": "Two tests of the Probe-Payoff Inequality against the "
                             "controller study's grid, using only ladder-derived "
                             "quantities. (a) SIGN: agreement between the predicted "
                             "sign of the net gain and the measured sign. (b) BOUND: "
                             "the fraction of cells in which the best policy's net "
                             "lower confidence bound significantly exceeds the "
                             "predicted margin G*(B-p) - D(B,p).",
                "gates": "H3. Pre-registered thresholds: sign agreement >= 0.80, and "
                         "bound violation rate <= 0.05. Failing either sends the "
                         "verdict to THEORY-FAILS.",
            },
            "C_SCALE": {
                "statement": "Sign of the trend in G*(B) across the ladder, by "
                             "oracle-bootstrap CI on the slope.",
                "gates": "H4. Pre-registered direction: non-increasing.",
            },
            "C_FLOOR": {
                "statement": "The resolution floor MDD_floor(n) and the oracle count "
                             "required to detect the observed contrasts. Descriptive; "
                             "gates nothing.",
                "gates": "nothing",
            },
        },

        # ------------------------------------------------------------------
        "declared_modal_outcome": "LADDER-NULL-PERSISTS",
        "declared_modal_rationale": (
            "Studies 3 and 5 found AUC-top-10 unable to separate settings or optimizers "
            "at 1,000 calls, with between-oracle variance dominating between-seed "
            "variance. Top-k optimization curves are generally concave, so a tenfold "
            "budget buys roughly a constant increment in a logarithmic curve while the "
            "between-oracle spread does not shrink. The author therefore expects the "
            "contrasts to remain unresolved at 10,000, the log family to win, the "
            "ceiling to be flat or shrinking, and the inequality to predict the "
            "controller's measured net sign in nearly every cell. Declaring this before "
            "the sweep is what makes a miss informative."
        ),

        "verdicts": {
            "LADDER-NULL-PERSISTS": "C_RES finds no resolving budget up to 10,000. The "
                                    "benchmark's primary metric does not discriminate "
                                    "between exploration settings at any budget the "
                                    "benchmark itself uses.",
            "LADDER-RESOLVES": "C_RES finds a resolving budget B* <= 10,000. The prior "
                               "nulls were a budget artefact, and 1,000 calls was the "
                               "problem. This outcome would weaken the project's "
                               "measurement claim and must be reported as such.",
            "THEORY-FAILS": "C_PAY sign agreement < 0.80, or bound violation rate "
                            "> 0.05. The Probe-Payoff Inequality does not describe the "
                            "controller's measured behaviour. The theory is reported as "
                            "falsified, whatever C_RES says, and the derivation stays in "
                            "the paper with its refutation attached.",
            "REFUSED": "The digest does not match, or the sweep is incomplete and the "
                       "missing cells are not reported as missing.",
        },

        # ------------------------------------------------------------------
        "prohibited": [
            "Changing the oracle set, the seed set, the settings, the ladder budgets, "
            "the alpha, the power, the curve families or the 0.80 agreement threshold "
            "after seeing any number this study produces.",
            "Dropping a backbone from a criterion because it did not run. An absent "
            "backbone is reported as absent.",
            "Re-freezing this file. If the digest stops matching, report the mismatch.",
            "Reporting a budget as 'resolving' on an uncorrected p-value.",
            "Substituting a different ceiling definition to change the C_PAY result.",
            "Fitting the budget curve on the controller study's cells, or otherwise "
            "letting any controller number enter the prediction. C_PAY is a prediction "
            "test only if its inputs come from the ladder alone.",
            "Reporting any number that no command in this repository produced.",
        ],

        "environment_requirement": {
            "pytdc": "1.1.15",
            "rdkit": "2026.09.2",
            "scikit_learn": "1.2.2",
            "note": "PyTDC and rdkit match the versions every prior phase ran on, so the "
                    "ladder is comparable with the chain. The PR #171 isomer-oracle "
                    "divergence documented in docs/NOVELTY_CHECK.md 5.1 applies to this "
                    "study exactly as it applies to the chain: sitagliptin_mpo and "
                    "zaleplon_mpo are post-fix here, as they were there.",
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5,
                    help="number of seeds per cell; seed ids are 0..n-1")
    args = ap.parse_args()

    if OUT.exists():
        raise SystemExit(
            f"REFUSED: {OUT.name} already exists. A frozen rule is never regenerated.")

    rule = build_rule(list(range(args.seeds)))
    digest = hashlib.sha256(canonical_json(rule).encode()).hexdigest()
    out = dict(rule)
    out["_sha256"] = digest
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    n = (len(rule["design"]["oracles"]) * len(rule["backbones"]["local"])
         * len(rule["design"]["settings"]) * len(rule["design"]["seeds"]))
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"  sha256 {digest}")
    print(f"  declared_modal_outcome: {rule['declared_modal_outcome']}")
    print(f"  grid (local backbones): {n} runs at {rule['design']['budget_top']} calls")
    print(f"  ladder budgets: {rule['design']['ladder_budgets']}")
    print("\nCommit this file BEFORE running Ladder/run_ladder.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
