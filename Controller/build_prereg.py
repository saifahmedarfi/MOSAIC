"""Freeze the controller study's rule. Run ONCE, before any result exists."""
import hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from phase1_stats import canonical_json          # the project's own canonicalisation

RULE = {
  "title": "Landscape-Conditional Exploration - the controller (proposal 7.3), evaluated offline",
  "version": "1.0.0",
  "proposal_section": "7.3",
  "status_declaration": (
    "EXPLORATORY. This study is NOT part of the pre-registered falsification chain and does not "
    "and cannot overturn any verdict in it. Proposal 7.3 was gated on a GO that the chain never "
    "produced. The author has already seen Study 5's results, so the hypothesis below was formed "
    "with knowledge of the data. What this freeze buys is narrower but real: the estimand, the "
    "policies, the evaluation protocol and the decision rule cannot drift after this study's own "
    "numbers are seen."
  ),
  "hypothesis": (
    "A landscape-conditional controller, fit on training oracles and applied to a HELD-OUT oracle, "
    "achieves higher mean auc_top10 than the best fixed exploration setting, net of the oracle "
    "calls it spends probing."
  ),
  "why_this_is_not_study_5": (
    "Study 5 measured headroom by choosing a setting PER ORACLE on held-out seeds. That is an "
    "oracle-specific ceiling: it already knows which oracle it is looking at. A controller must do "
    "something strictly harder - generalise a diagnostic->setting map to an oracle it has never "
    "seen. Study 5 bounds the ceiling; this study measures what is actually reachable below it."
  ),
  "data_source": {
    "cells": "Phase 3/phase3_stress_cells.csv",
    "diagnostics": "Phase 3/phase3_stress_diagnostics.csv",
    "probe_cost": "Phase 3/phase3_stress_viability.csv (column 'cost', reused unmodified)",
    "note": (
      "Offline evaluation on Study 5's recorded runs. The design is a complete factorial - all 3 "
      "settings were run for every (oracle, backbone, budget, seed) - so a policy's counterfactual "
      "choice has an exactly recorded outcome. No off-policy correction, no importance weighting, "
      "no bias. No new oracle calls are spent."
    ),
  },
  "evaluation_protocol": {
    "scheme": "leave-one-oracle-out over the 8 oracles; fit on 7, predict the held-out 1",
    "reference_point": {"budget": 1000, "probe_calls": 300},
    "grid_reported": {"budgets": [250, 500, 1000, 2000], "probe_calls": [75, 150, 300, 600]},
    "per_backbone": True,
    "seed_handling": "mean over the 5 recorded seeds within each (oracle, backbone, setting, budget)",
    "n_boot": 10000,
    "bootstrap": "resample the 8 held-out oracles with replacement; the oracle is the unit",
    "alpha": 0.05,
    "multiplicity": "Holm across the controller families within each backbone",
  },
  "policies": {
    "controllers": {
      "knn1": "nearest training oracle in z-scored diagnostic space (euclidean) -> its best setting",
      "tree2": "decision tree, max_depth 2, fit on training oracles' best setting",
      "gini_monotone": "the Phase 0/1 pre-registered rule: high gini -> explore_low, low -> explore_high",
      "cluster_tag": "majority best setting among training oracles sharing the PMO cluster tag",
    },
    "baselines": {
      "fixed_best": "single best setting averaged over TRAINING oracles - the bar a controller must clear",
      "fixed_low": "always explore_low", "fixed_mid": "always explore_mid", "fixed_high": "always explore_high",
      "random": "uniform over the 3 settings, 10000 draws",
      "oracle_best": "best setting for the held-out oracle chosen with full knowledge - ceiling, not achievable",
      "bandit_etc": "explore-then-commit: try all 3 settings at the shortest budget, commit to the winner",
    },
  },
  "features": {
    "used": ["reward_mean","reward_std","reward_skew","reward_kurtosis","gini","dynamic_range",
             "ruggedness_corr","ruggedness_absdelta","basin_width","neighbor_gain"],
    "excluded": ["q50_gap","q75_gap","q90_gap","q99_gap"],
    "exclusion_reason": (
      "Degenerate in Phases 1 and 3: the probe does not return the raw reward vector the quantile "
      "features need. Excluded BEFORE any result is computed, and the exclusion is declared here "
      "rather than discovered later."
    ),
  },
  "criteria": {
    "C_NET": {
      "statement": ("At the reference point, mean over held-out oracles of (controller AUC - "
                    "fixed_best AUC - probe cost) > 0 with a 95% bootstrap CI excluding 0."),
      "passes": "CI lower bound > 0",
    },
    "C_GEN": {
      "statement": "The controller's held-out hit rate exceeds the 1/3 chance rate.",
      "test": "exact binomial over 8 held-out oracles per backbone",
    },
    "C_CEIL": {
      "statement": "Fraction of the oracle_best ceiling the controller captures. Descriptive.",
      "gates": "nothing",
    },
  },
  "verdicts": {
    "CONTROLLER-POSITIVE": "C_NET passes for at least one controller family on at least one backbone.",
    "CONTROLLER-NEGATIVE": "C_NET fails everywhere. The controller does not pay for itself.",
    "CONTROLLER-FREE-POSITIVE": ("C_NET fails, but the controller beats fixed_best BEFORE probe "
                                 "cost. The idea has signal the probe price destroys."),
  },
  "declared_modal_outcome": "CONTROLLER-NEGATIVE",
  "declared_modal_rationale": (
    "Study 5 measured the oracle-specific ceiling at no more than +0.0014 AUC, negative in 7 of 8 "
    "backbone x budget cells, and the pre-registered gini rule hit 0.188 against a 0.333 chance "
    "rate. A controller that must additionally generalise across oracles should do no better. "
    "Declaring the expected answer in advance is what makes a confirming result uninteresting and "
    "a disconfirming one worth attention."
  ),
  "prohibited": [
    "Adding, dropping or re-specifying any controller family, baseline, feature or criterion after "
    "seeing any number this study produces.",
    "Moving the reference point to a cell with a friendlier result.",
    "Reporting a grid cell as the headline when the reference point disagrees.",
    "Presenting any outcome here as evidence for or against the frozen falsification chain.",
  ],
}

digest = hashlib.sha256(canonical_json(RULE).encode()).hexdigest()
out = dict(RULE); out["_sha256"] = digest
p = ROOT / "Controller" / "preregistration_controller.json"
if p.exists():
    raise SystemExit(f"REFUSED: {p.name} already exists. A frozen rule is never regenerated.")
p.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print(f"frozen  {p.relative_to(ROOT)}")
print(f"sha256  {digest}")
print(f"modal   {RULE['declared_modal_outcome']}")
