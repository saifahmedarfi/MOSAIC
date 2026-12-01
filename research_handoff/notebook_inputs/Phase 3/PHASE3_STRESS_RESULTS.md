# Phase 3 — Stress and Generality: Results

**Landscape-Conditional Exploration** · proposal §7.4 · gated on Phase 1's `NULL`

| | |
|---|---|
| **Verdict** | **`NULL-ROBUST`** |
| Decided at | 2026-11-23 20:25:03 |
| Pre-registration | `sha256 e2f86a59369412622d94776aff2621c01bb1bd4d14bdc22b942bdf8822e86c75` (v2.0.0) |
| Diagnostic feature set | `sha256 ddf2761f218a77c2849c64627168a6b26d21b338df5918f2af02203c3cd1263b` (14 features) |
| Declared modal outcome | `NULL-ROBUST` — matched: **True** |
| Runs loaded | **240 / 240** (complete: True) |
| Backbones run | graph_ga, reinvent (declared: graph_ga, reinvent) |
| Execution budget | 2000, analysed at [250, 500, 1000, 2000] |
| Probe lengths | [75, 150, 300, 600] calls |
| Sweep wall time | 297.0 min |

> No confirmed landscape flip at any budget on any backbone, and no confirmed budget shift. Phase 1's null survives the stress axes 7.4 names. Write up C1 as a bounded negative result: the bound is the grid in this pre-registration.

---

## 1. What was asked, and what was measured

Phase 1 returned `NULL` and scoped itself: *"the premise is dead **at this budget**"*. Phases 0–2 all ran at one budget (1000) and one diagnostic-phase length (300 calls), so that null is a null at a point. Proposal §7.4 schedules the sensitivity analysis around it. This phase re-applies Phase 1's **frozen, unmodified** criteria across 4 budgets, 4 probe lengths and 2 backbones, and reports where the null fails to hold.

No threshold here is new. `min_pairs`, the 0.95 replication requirement, α, the BH q, `n_boot`, the primary feature and its direction are all Phase 0/1 frozen values, carried over by reference. A stress test whose own criteria are chosen after seeing the stress is not a stress test.

---

## 2. Gates

| Gate | Result |
|---|---|
| `sklearn_tripwire` | PASS |
| `upstream_chain` | PASS |
| `prereg_ordering` | PASS |
| `truncation_equivalence` | PASS |
| `sweep_complete` | PASS |

Truncation equivalence: prefix `1000/1000` identical, AUC delta `0.000e+00` on `albuterol_similarity/explore_mid/seed0`. This is what licenses reading 4 budgets off one sweep, and it is proved rather than assumed.

---

## 3. S1 — the landscape flip, across budget

Phase 1's Criterion A, unmodified, applied at each budget: the hierarchical bootstrap over oracles-within-cluster, the interaction contrast, the 95% CI **and** the 0.95 replication requirement.

| Backbone | Budget | Pairs confirmed | Pairs tested | Passes (≥2) |
|---|---|---|---|---|
| graph_ga | 250 | 0 | 3 | no |
| graph_ga | 500 | 0 | 4 | no |
| graph_ga | 1000 | 0 | 5 | no |
| graph_ga | 2000 | 0 | 5 | no |
| reinvent | 250 | 0 | 5 | no |
| reinvent | 500 | 0 | 5 | no |
| reinvent | 1000 | 0 | 5 | no |
| reinvent | 2000 | 0 | 5 | no |

Confirmed at: **nowhere in the grid**. The `budget 1000` row is a direct re-test of Phase 1's own design point on this phase's seeds and oracle set, so it doubles as a replication check.

### 3b. Does the exploration–exploitation balance move with budget?

The same estimator with **budget** as the grouping factor.

| Backbone | Pairs confirmed | Pairs tested | Passes (≥1) |
|---|---|---|---|
| graph_ga | 0 | 4 | no |
| reinvent | 0 | 3 | no |

**`Pairs tested = 0` is not a failed test.** `flip_pairs` only forms a pair when the two groups' winning settings differ, so zero pairs means the pooled winner was *identical* at every budget — a stronger statement about budget-invariance than a tested pair that failed to confirm. Zero **confirmed** out of a positive number tested is the weaker reading: a difference existed and did not survive the bootstrap.

This test resamples oracles independently within each budget group although the same oracles appear in all of them — the budgets are truncations of one trace. Ignoring that pairing widens the interval, so the test is **conservative**: it can miss a real budget effect and cannot manufacture one.

### Winning setting per cluster and budget

A blank is an exact tie. `winning_setting` returns `None` rather than taking the first of a tie, because an unconditional argmax manufactures flips out of noise.

| backbone | cluster | 250 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|
| graph_ga | bioactivity | explore_high | explore_low | explore_low | explore_low |
| graph_ga | isomer | explore_high | explore_high | explore_high | explore_high |
| graph_ga | mpo | explore_high | explore_high | explore_mid | explore_mid |
| graph_ga | similarity | explore_mid | explore_low | explore_low | explore_low |
| reinvent | bioactivity | explore_mid | explore_mid | explore_mid | explore_mid |
| reinvent | isomer | explore_high | explore_low | explore_low | explore_low |
| reinvent | mpo | explore_mid | explore_mid | explore_mid | explore_mid |
| reinvent | similarity | explore_low | explore_high | explore_high | explore_high |

---

## 4. S2 — the diagnostic, across probe length

Primary feature `gini`, direction `negative`, α = 0.05, BH q = 0.05 over the other 13 features. Winners taken at B = 1000. n = 8 oracles, so the permutation p-values are **exact** (8! = 40,320), not Monte Carlo.

**4 of the 14 pre-registered features cannot be computed at all: `q50_gap, q75_gap, q90_gap, q99_gap`.** `phase0_lib.compute_diagnostics` does not return the raw reward vector, and `phase1_lib.compute_diagnostics1` leaves the quantile gaps undefined rather than inventing them from the summary statistics it does get. So the BH-FDR family below is over 9 features, not 13. This is inherited from Phase 1, where the same four were degenerate, and it is a defect in the probe rather than a property of the landscapes.

| Backbone | Probe calls | rho | p | Passes | n oracles | Secondary significant |
|---|---|---|---|---|---|---|
| graph_ga | 75 | +0.694 | 0.9714 | no | 8 | — |
| graph_ga | 150 | +0.566 | 0.9310 | no | 8 | — |
| graph_ga | 300 | +0.566 | 0.9310 | no | 8 | — |
| graph_ga | 600 | +0.566 | 0.9310 | no | 8 | — |
| reinvent | 75 | -0.282 | 0.2857 | no | 8 | — |
| reinvent | 150 | -0.282 | 0.2857 | no | 8 | — |
| reinvent | 300 | -0.282 | 0.2857 | no | 8 | — |
| reinvent | 600 | -0.282 | 0.2857 | no | 8 | — |

### Feature rank stability vs the 600-call probe

Even where prediction fails, a feature that reorders the oracles as the probe shortens is measuring sampling noise rather than landscape. **Reported, not thresholded** — no frozen rule defines a stability floor, and inventing one here is prohibited by the pre-registration.

| feature | 75 | 150 | 300 | 600 |
|---|---|---|---|---|
| basin_width | +0.762 | +0.810 | +0.905 | +1.000 |
| dynamic_range | +0.690 | +0.786 | +0.690 | +1.000 |
| gini | +0.952 | +1.000 | +1.000 | +1.000 |
| neighbor_gain | +0.548 | +0.881 | +0.905 | +1.000 |
| reward_kurtosis | +0.905 | +0.976 | +1.000 | +1.000 |
| reward_mean | +0.929 | +1.000 | +1.000 | +1.000 |
| reward_skew | +0.905 | +0.929 | +1.000 | +1.000 |
| reward_std | +0.976 | +0.976 | +0.976 | +1.000 |
| ruggedness_absdelta | +0.524 | +0.810 | +0.976 | +1.000 |
| ruggedness_corr | -0.095 | +0.048 | +0.476 | +1.000 |

---

## 5. S3 — backbone transfer (proposal RQ4 / H4)

Winner agreement across ['graph_ga', 'reinvent']: **0.250** over 8 comparable oracles (chance 0.333).

| oracle | cluster | graph_ga | reinvent | agree | comparable |
|---|---|---|---|---|---|
| albuterol_similarity | similarity | explore_low | explore_high | False | True |
| celecoxib_rediscovery | similarity | explore_low | explore_mid | False | True |
| isomers_c7h8n2o2 | isomer | explore_high | explore_mid | False | True |
| isomers_c9h10n2o2pf2cl | isomer | explore_mid | explore_high | False | True |
| sitagliptin_mpo | mpo | explore_mid | explore_mid | True | True |
| ranolazine_mpo | mpo | explore_high | explore_high | True | True |
| drd2 | bioactivity | explore_low | explore_mid | False | True |
| jnk3 | bioactivity | explore_low | explore_mid | False | True |


Primary feature against each backbone's winners:

| Backbone | n | rho | p |
|---|---|---|---|
| graph_ga | 8 | +0.566 | 0.9310 |
| reinvent | 8 | -0.282 | 0.2857 |

---

## 6. S4 — the viability surface

Criterion C over the budget × probe-length grid. A landscape-conditional controller must **spend** budget measuring the landscape, so the question is whether conditioning gains more than the measurement costs. Headroom is estimated on held-out seeds (choose on four, score on the fifth, rotated) so the winner's curse does not inflate it.

**Viable cells: 0 / 26 evaluable.** Phase 1 evaluated this at the single point (B, k) = (1000, 300).

Net gain (headroom − probe cost):

| backbone | budget | 75 | 150 | 300 | 600 |
|---|---|---|---|---|---|
| graph_ga | 250 | -0.05564 | -0.11815 | n/a | n/a |
| graph_ga | 500 | -0.02564 | -0.05863 | -0.14416 | n/a |
| graph_ga | 1000 | -0.01534 | -0.02833 | -0.05905 | -0.15177 |
| graph_ga | 2000 | -0.01020 | -0.01567 | -0.02741 | -0.05538 |
| reinvent | 250 | -0.02975 | -0.06330 | n/a | n/a |
| reinvent | 500 | -0.03080 | -0.05595 | -0.10906 | n/a |
| reinvent | 1000 | -0.02357 | -0.03991 | -0.07636 | -0.16505 |
| reinvent | 2000 | -0.01814 | -0.02586 | -0.04225 | -0.07955 |


Full grid with intervals:

| backbone | budget | probe_calls | headroom | cost | net | net_lo | net_hi | viable |
|---|---|---|---|---|---|---|---|---|
| graph_ga | 250 | 75 | -0.00217 | +0.05346 | -0.05564 | -0.06052 | -0.05187 | False |
| graph_ga | 250 | 150 | -0.00217 | +0.11598 | -0.11815 | -0.12303 | -0.11439 | False |
| graph_ga | 500 | 75 | +0.00135 | +0.02699 | -0.02564 | -0.02964 | -0.02128 | False |
| graph_ga | 500 | 150 | +0.00135 | +0.05997 | -0.05863 | -0.06263 | -0.05427 | False |
| graph_ga | 500 | 300 | +0.00135 | +0.14551 | -0.14416 | -0.14817 | -0.13981 | False |
| graph_ga | 1000 | 75 | -0.00357 | +0.01177 | -0.01534 | -0.02680 | -0.00457 | False |
| graph_ga | 1000 | 150 | -0.00357 | +0.02477 | -0.02833 | -0.03980 | -0.01757 | False |
| graph_ga | 1000 | 300 | -0.00357 | +0.05549 | -0.05905 | -0.07052 | -0.04829 | False |
| graph_ga | 1000 | 600 | -0.00357 | +0.14820 | -0.15177 | -0.16323 | -0.14100 | False |
| graph_ga | 2000 | 75 | -0.00514 | +0.00506 | -0.01020 | -0.02241 | +0.00282 | False |
| graph_ga | 2000 | 150 | -0.00514 | +0.01053 | -0.01567 | -0.02788 | -0.00265 | False |
| graph_ga | 2000 | 300 | -0.00514 | +0.02228 | -0.02741 | -0.03962 | -0.01440 | False |
| graph_ga | 2000 | 600 | -0.00514 | +0.05024 | -0.05538 | -0.06759 | -0.04236 | False |
| reinvent | 250 | 75 | -0.00175 | +0.02800 | -0.02975 | -0.04045 | -0.01659 | False |
| reinvent | 250 | 150 | -0.00175 | +0.06155 | -0.06330 | -0.07400 | -0.05014 | False |
| reinvent | 500 | 75 | -0.00686 | +0.02394 | -0.03080 | -0.03847 | -0.02250 | False |
| reinvent | 500 | 150 | -0.00686 | +0.04909 | -0.05595 | -0.06362 | -0.04765 | False |
| reinvent | 500 | 300 | -0.00686 | +0.10220 | -0.10906 | -0.11673 | -0.10076 | False |
| reinvent | 1000 | 75 | -0.00854 | +0.01503 | -0.02357 | -0.03401 | -0.01219 | False |
| reinvent | 1000 | 150 | -0.00854 | +0.03138 | -0.03991 | -0.05035 | -0.02854 | False |
| reinvent | 1000 | 300 | -0.00854 | +0.06783 | -0.07636 | -0.08680 | -0.06499 | False |
| reinvent | 1000 | 600 | -0.00854 | +0.15651 | -0.16505 | -0.17549 | -0.15368 | False |
| reinvent | 2000 | 75 | -0.01072 | +0.00742 | -0.01814 | -0.03913 | -0.00201 | False |
| reinvent | 2000 | 150 | -0.01072 | +0.01514 | -0.02586 | -0.04686 | -0.00973 | False |
| reinvent | 2000 | 300 | -0.01072 | +0.03153 | -0.04225 | -0.06325 | -0.02612 | False |
| reinvent | 2000 | 600 | -0.01072 | +0.06883 | -0.07955 | -0.10054 | -0.06342 | False |


An empty viable region is a quantitative bound on the controller's value, which is a stronger statement than "it did not work".

---

## 7. Failure analysis

§7.4's last clause. There is no controller to mispredict — Phase 1 returned `NULL` before one was built — so the object of the analysis is the **rule** a controller would have used.

Winner stability across budget: **10/16** oracles keep the same winning setting at every budget; 0 exact ties in total. An oracle whose best setting changes with budget cannot be served by any budget-agnostic choice, conditional or fixed.

| backbone | oracle | cluster | B250 | B500 | B1000 | B2000 | n_distinct | n_ties | stable |
|---|---|---|---|---|---|---|---|---|---|
| graph_ga | albuterol_similarity | similarity | explore_mid | explore_low | explore_low | explore_low | 2 | 0 | False |
| graph_ga | celecoxib_rediscovery | similarity | explore_low | explore_low | explore_low | explore_low | 1 | 0 | True |
| graph_ga | isomers_c7h8n2o2 | isomer | explore_high | explore_high | explore_high | explore_high | 1 | 0 | True |
| graph_ga | isomers_c9h10n2o2pf2cl | isomer | explore_mid | explore_mid | explore_mid | explore_mid | 1 | 0 | True |
| graph_ga | sitagliptin_mpo | mpo | explore_mid | explore_mid | explore_mid | explore_mid | 1 | 0 | True |
| graph_ga | ranolazine_mpo | mpo | explore_high | explore_high | explore_high | explore_high | 1 | 0 | True |
| graph_ga | drd2 | bioactivity | explore_high | explore_low | explore_low | explore_mid | 3 | 0 | False |
| graph_ga | jnk3 | bioactivity | explore_low | explore_low | explore_low | explore_low | 1 | 0 | True |
| reinvent | albuterol_similarity | similarity | explore_low | explore_high | explore_high | explore_high | 2 | 0 | False |
| reinvent | celecoxib_rediscovery | similarity | explore_mid | explore_mid | explore_mid | explore_mid | 1 | 0 | True |
| reinvent | isomers_c7h8n2o2 | isomer | explore_low | explore_low | explore_mid | explore_mid | 2 | 0 | False |
| reinvent | isomers_c9h10n2o2pf2cl | isomer | explore_high | explore_high | explore_high | explore_low | 2 | 0 | False |
| reinvent | sitagliptin_mpo | mpo | explore_mid | explore_mid | explore_mid | explore_mid | 1 | 0 | True |
| reinvent | ranolazine_mpo | mpo | explore_high | explore_high | explore_high | explore_high | 1 | 0 | True |
| reinvent | drd2 | bioactivity | explore_mid | explore_mid | explore_mid | explore_mid | 1 | 0 | True |
| reinvent | jnk3 | bioactivity | explore_high | explore_mid | explore_mid | explore_mid | 2 | 0 | False |


Following the `gini` rule at B = 1000, k = 300: hit rate **0.188** (chance 0.333), mean AUC forfeited **+0.01053**.

| backbone | oracle | cluster | gini | predicted | observed | hit | auc_predicted | auc_observed | auc_forfeited |
|---|---|---|---|---|---|---|---|---|---|
| graph_ga | albuterol_similarity | similarity | 0.1336 | explore_high | explore_low | False | 0.4433 | 0.4591 | 0.0157 |
| graph_ga | celecoxib_rediscovery | similarity | 0.2440 | explore_high | explore_low | False | 0.3197 | 0.3218 | 0.0021 |
| graph_ga | isomers_c7h8n2o2 | isomer | 0.9802 | explore_low | explore_high | False | 0.6603 | 0.7086 | 0.0483 |
| graph_ga | isomers_c9h10n2o2pf2cl | isomer | 0.9163 | explore_low | explore_mid | False | 0.5199 | 0.5547 | 0.0347 |
| graph_ga | sitagliptin_mpo | mpo | 0.9086 | explore_low | explore_mid | False | 0.2382 | 0.2506 | 0.0123 |
| graph_ga | ranolazine_mpo | mpo | 0.5968 | explore_mid | explore_high | False | 0.5124 | 0.5165 | 0.0041 |
| graph_ga | drd2 | bioactivity | 0.7687 | explore_mid | explore_low | False | 0.6512 | 0.6516 | 0.0004 |
| graph_ga | jnk3 | bioactivity | 0.6280 | explore_mid | explore_low | False | 0.1898 | 0.1997 | 0.0099 |
| reinvent | albuterol_similarity | similarity | 0.1336 | explore_high | explore_high | True | 0.4461 | 0.4461 | 0.0000 |
| reinvent | celecoxib_rediscovery | similarity | 0.2440 | explore_high | explore_mid | False | 0.3320 | 0.3333 | 0.0013 |
| reinvent | isomers_c7h8n2o2 | isomer | 0.9802 | explore_low | explore_mid | False | 0.4944 | 0.4980 | 0.0036 |
| reinvent | isomers_c9h10n2o2pf2cl | isomer | 0.9163 | explore_low | explore_high | False | 0.5105 | 0.5174 | 0.0069 |
| reinvent | sitagliptin_mpo | mpo | 0.9086 | explore_low | explore_mid | False | 0.2129 | 0.2195 | 0.0065 |
| reinvent | ranolazine_mpo | mpo | 0.5968 | explore_mid | explore_high | False | 0.4984 | 0.5209 | 0.0225 |
| reinvent | drd2 | bioactivity | 0.7687 | explore_mid | explore_mid | True | 0.6011 | 0.6011 | 0.0000 |
| reinvent | jnk3 | bioactivity | 0.6280 | explore_mid | explore_mid | True | 0.1980 | 0.1980 | 0.0000 |

---

## 8. Figures

![phase3_stress_auc_by_cluster_graph_ga.png](phase3_stress_auc_by_cluster_graph_ga.png)

![phase3_stress_auc_by_cluster_reinvent.png](phase3_stress_auc_by_cluster_reinvent.png)

![phase3_stress_balance_curve.png](phase3_stress_balance_curve.png)

![phase3_stress_feature_stability.png](phase3_stress_feature_stability.png)

![phase3_stress_transfer.png](phase3_stress_transfer.png)

![phase3_stress_viability_surface.png](phase3_stress_viability_surface.png)


---

## 9. What this phase can and cannot conclude

1. L1 -- the 8 oracles all appeared in Phases 0-2. Nothing here is held out from the project, only from this phase's diagnostic fit.
2. L2 -- budget truncation is exact for AUC but the RUN still terminated at 2000. A generator that adapts its own schedule to a declared budget would not be measurable this way. graph_ga and reinvent do not.
3. L3 -- the budget-flip test ignores the pairing across truncations and is therefore conservative.
4. L4 -- no docking oracle. Proposal 7.4 also names a held-out docking-style oracle; it is not in this grid and is reported as NOT RUN.
5. L5 -- runs are not individually reproducible under a thread pool (Phase 2's finding: set_all_seeds seeds process-global RNGs). Distributional results are sound; cell-level provenance is not.
6. L6 -- four of the fourteen pre-registered diagnostic features (the quantile gaps) cannot be computed, because phase0_lib.compute_diagnostics does not return the raw reward vector phase1_lib.quantile_features needs. The same four were degenerate in Phase 1. The feature list is kept intact and hashed as declared; the four are reported as degenerate every time rather than quietly dropped from the list.

Two more that follow from the result rather than from the design:

- The budget axis spans 250–2000 calls; PMO's own cap is 10,000. Nothing here speaks to the decade above this grid.
- The probe samples from the ChEMBL prior for every backbone. That is what makes it method-agnostic, and it also means S3 tests whether *one* probe transfers — not whether probing in each backbone's own proposal distribution would do better.

---

## Appendix — artifact inventory

| File | Size | sha256 |
|---|---|---|
| `phase3_stress_analysis.json` | 64.5 KB | `969826d8da604019…` |
| `phase3_stress_auc_by_cluster_graph_ga.png` | 112.1 KB | `33afe8d966dd355e…` |
| `phase3_stress_auc_by_cluster_reinvent.png` | 118.3 KB | `7e2ab3d9022c118f…` |
| `phase3_stress_balance_curve.png` | 82.8 KB | `e86abc5973220c90…` |
| `phase3_stress_cells.csv` | 73.3 KB | `9f7007a07c5ad9f6…` |
| `phase3_stress_diagnostics.csv` | 7.5 KB | `6967a31dcf526beb…` |
| `phase3_stress_failure_diagnostic_misses.csv` | 2.3 KB | `e8bda3c64d9bef3c…` |
| `phase3_stress_failure_winner_instability.csv` | 1.5 KB | `e16be8112cf4002f…` |
| `phase3_stress_feature_stability.png` | 84.8 KB | `a0d0052ebb14acc0…` |
| `phase3_stress_stability.csv` | 2.7 KB | `48684581e6c3ccf0…` |
| `phase3_stress_transfer.png` | 53.3 KB | `bca0787998f81595…` |
| `phase3_stress_viability.csv` | 5.3 KB | `e2f064dd1b0c658b…` |
| `phase3_stress_viability_surface.png` | 91.3 KB | `80231c0d0b82ec18…` |
| `phase3_stress_winners.csv` | 1.2 KB | `fd061164cb6ae69f…` |
| `preregistration_phase3.json` | 7.6 KB | `ad370a029de1fb4b…` |
