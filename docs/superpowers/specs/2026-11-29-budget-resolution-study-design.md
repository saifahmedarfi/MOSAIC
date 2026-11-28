# Budget-Resolution Study — design

**Date:** 2026-11-29 · **Status:** awaiting approval · **Decided with:** the project owner

> **Not "Phase 4".** The project has no Phase 4, and the four built phases already diverge from the
> original proposal's §7.2–§7.4 numbering (see `docs/NULL_WRITEUP_OUTLINE.md` §7). This is the
> **Budget-Resolution Study (BRS)**, named for what it measures. Do not renumber it into the phase
> sequence.

---

## 1. Intent, and why now

Every result in this project was produced at **1,000 oracle calls**. PMO's official budget is
**10,000**. Phase 1 returned `NULL`, Phase 2 `REFUSED` with a descriptive branch reading
*"no metric distinguishes these three backbones at 1000 calls"*, and Phase 3 stopped before Stage B
because the effect it sought sat below its resolution floor.

Three phases therefore converge on a suspicion nobody has tested: **that the benchmark itself cannot
see differences between these methods at this budget.** The novelty check
(`docs/NOVELTY_CHECK.md` §2) found this is genuinely open — PMO's own headline is already a
discrimination-null, and no published study reports rank stability across seeds and budgets.

This study measures the benchmark's discriminating power as a function of oracle budget. It is the
project's last experiment.

### 1.1 The correction that shaped this design

**A larger budget does not lower the measurement floor.** The floor is

```
floor(z) = 1.645 · sqrt(2 / (n_seeds · n_oracles))
```

Budget does not appear. So this study cannot be described as "buying a finer ruler". What a larger
budget may do is make the **difference larger**, if methods genuinely separate more when given more
attempts. The hypothesis under test is therefore:

> **Does the separation between backbones, measured in §5.2.1 z-units, grow with oracle budget?**

Any write-up that slips back into "we needed more resolution" is misstating what was run.

## 2. Goals, non-goals, anti-goals

**Goals**

- G1 — Estimate the between-backbone separation, with a confidence interval, for each metric at
  1,000 and at 10,000 oracle calls.
- G2 — Test whether that separation is larger at 10,000 than at 1,000.
- G3 — State, per metric, whether the separation is distinguishable from this study's own floor.
- G4 — Measure whether the TDC PR #171 oracle change moves the measured separation (§6).

**Non-goals**

- NG1 — **Not** a retest of landscape-conditional exploration. `setting` is held fixed. This study
  makes no claim about Phase 0's flip or Phase 1's `NULL`, and cannot overturn either.
- NG2 — Not a method comparison. Which backbone wins is reported but is not a finding; the subject
  is the benchmark's ability to tell them apart.
- NG3 — No new optimizer, metric, or oracle. Everything is reused unchanged from Phases 0–3.

**Anti-goals** — outcomes that make this a failure even if it runs cleanly

- AG1 — Producing a result that reads as "the null was a budget artefact". Budget is on the
  project's do-not-adjust list. If separation does grow at 10,000, the correct conclusion is *"the
  benchmark discriminates at 10,000 and not at 1,000"*, **not** *"the original premise was right
  after all"*. Establishing the latter needs settings varied, which this design does not do.
- AG2 — A criterion that cannot pass at the chosen seed count. Phase 1's Criterion A required 2
  confirmable pairs when only 1 was possible; Phase 2's overlap gate demanded 1e-6 agreement against
  a threaded manifest. **Both were unsatisfiable by construction.** §5.4 states the power of every
  criterion in advance.
- AG3 — Spending 44 hours to learn something already in `Phase 2/phase2_run_manifest.csv`.

## 3. Constraints

| | |
|---|---|
| `scikit-learn` | **exactly 1.2.2**. On ≥1.3 TDC's `drd2`/`jnk3` pickles load without raising and return 0.0 for every molecule. |
| PyTDC | 1.1.15, as every prior phase. Record it this time (Phase 2 §7 omitted it). |
| Frozen, never edited | `Phase 0/`, `Phase 1/`, `src/phase0_*`, `src/phase1_*`, all prior pre-registrations. Additions are legal; modifications fail a guard test. |
| Pre-registration | Must be frozen, hashed and **committed before the first run record exists**. Provenance is proved by commit timestamp, as in every prior phase. |
| Reproducibility | Runs are not individually reproducible: `set_all_seeds` sets process-global RNGs and the sweep runs many-wide. Distributions are valid; single cells are not recoverable. Declare it; do not attempt to fix it here. |
| Hardware | GPU needed (`reinvent`, `augmented_memory` carry a 4.18 M-parameter SMILES RNN, ~1.0–1.5 GB VRAM each). Throughput is set by **core count** — every oracle and all of `graph_ga` is CPU-bound. |
| Metric caveat | AUC-top-10 is not a mean reward; the PMO integral ramps in from `prev = 0`. |

## 4. Approaches considered

Three were put to the owner. All were real; the two not chosen are recorded because the write-up
must say why.

**A — Pure resolution study (CHOSEN).** Hold `setting` fixed, vary `backbone`, climb the budget,
report the separation curve. Cheapest, cleanest framing, and squarely the open question. Produces no
verdict on the original premise — which is the point, not a shortcoming.

**B — Retest the original premise at 10,000.** Vary settings as well, and ask whether the flip
appears. Directly answers "was the null a budget artefact", but re-runs Phase 1's question after a
`NULL`, which is exactly what the pre-registration exists to prevent. Rejected as AG1.

**C — Both, full grid.** One sweep answering both. Rejected: ~55–70 h, and a single
pre-registration carrying two decision rules is where evidence quietly leaks from one to the other.

### 4.1 The seed count, and a corrected recommendation

First recommended 34 seeds, on the grounds that it put the floor at the measured AUC separation.
**That was wrong**: floor 0.1330 against an effect of 0.1334 is effect ≈ floor, i.e. **~50% power —
a coin flip, not an answer.** The same error class as this project's earlier ε_Q = 0.14 ruling.

80% power on a two-sided test needs `floor ≤ effect · 1.645/(1.645+0.8416)` = 0.0883, so **78
seeds**. To pay for them, the two middle budgets were dropped: 1,000 and 10,000 are exactly the
endpoints G2 needs, and 2,500/5,000 only shape the curve between them.

## 5. The design

### 5.1 The sweep

| | |
|---|---|
| Arms | `reinvent`, `augmented_memory`, `graph_ga` (3) |
| `setting` | **fixed at `explore_mid`**, as Phase 2 and Phase 3 |
| Budgets | **1,000** and **10,000** oracle calls (2) |
| Oracles | the 9 that survive Phase 2's reproduction gate: `amlodipine_mpo`, `fexofenadine_mpo`, `median1`, `median2`, `osimertinib_mpo`, `perindopril_mpo`, `ranolazine_mpo`, `sitagliptin_mpo`, `zaleplon_mpo` |
| Seeds | **78** per cell |
| Core runs | 3 × 9 × 78 × 2 = **4,212** |
| PR #171 slice (§6) | 3 × 3 × 78 × 1 = **702** |
| **Total** | **4,914 runs, ~23.9 M oracle calls** |
| Cost | ~177 h at 12 workers; **~44 h wall across 4 nodes** (the sweep is embarrassingly parallel over `(oracle, backbone, seed, budget)`) |

`valsartan_smarts` is excluded — all 27 of its Phase 1 runs scored ~0 (mean 0.00000, max 0.00006).
It is a dead oracle and the reproduction gate already drops it.

### 5.2 Metrics

Reused unchanged from Phase 2/3: `auc_top10` (primary), `hypervolume`, `front_size`, `top10_mean`,
`novelty`, `diversity`.

- **`front_coverage` is excluded.** It is identically `front_size/1000` in all 405 Phase 2 rows —
  verified to max deviation 0. Carrying both inflates the multiple-comparison count with a
  duplicate.
- **`scalarization_loss` is excluded.** It is substantially a function of front cardinality
  (`corr = 0.577` with `front_size`), and an optimizer that *enlarges* the front pushes it **up**,
  so it reads success as failure. Phase 3 excluded it for the same reason.

### 5.3 The measurement

Separation uses the §5.2.1 common unit, unchanged:

```
z(m,o,a) = [X(m,o,a) − mean_a X(m,o,·)] / SD_pool(m,o)
score(m,a) = mean_o z(m,o,a)
separation(m) = max_a score(m,a) − min_a score(m,a)
```

> **z is already in pooled-seed-SD units. A threshold stated in z must never be multiplied by an SD
> again.** The floor 0.0878 and every criterion below are z-units.

Uncertainty comes from the **shared-oracle hierarchical bootstrap**, `n_boot = 10000`: per draw,
resample the oracle list **once** and use that same list for every arm, then resample seeds
independently within each `(oracle, arm)` cell. Resampling oracles independently per arm destroys
the pairing and makes a null true by construction — `phase1_stats.flip_pairs` is the **wrong**
precedent and must not be copied. A reference implementation is in `MOSAIC_workbench.ipynb` §7.

The CI denominator is `n_boot`, **not** the count of draws that scored. A run with missing cells
must not be renormalised into looking decisive; Phase 3's Task 4 shipped that bug once and it
turned a 0.8949 rate into a false 1.0000.

### 5.4 Criteria, with their power stated in advance

Floor at 78 seeds × 9 oracles: **0.0878 z**.

| | criterion | passes when | power, from Phase 2's measured separations |
|---|---|---|---|
| **R** | resolution, per (metric, budget) | bootstrap 95% CI on `separation(m)` excludes the floor 0.0878 | `hypervolume` 0.843 = **9.6× floor** → near 1.00. `auc_top10` 0.133 = **1.5× floor** → ~0.80. Other metrics unmeasured at 1k → **declared unknown**, not assumed. |
| **T** | trend | bootstrap 95% CI on `separation(m, 10000) − separation(m, 1000)` excludes zero | Unknown by construction — this is the quantity the study exists to estimate. No power claim is made, and none should be invented after the fact. |
| **V** | version sensitivity (§6) | CI on the post-fix minus pre-fix separation excludes zero | Unknown. |

**There is no `GO`/`PIVOT` structure, and no composite verdict.** The deliverable is an estimate with
a confidence interval per `(metric, budget)`, plus the trend. "Resolved" is a *label derived from*
the CI, never a gate that decides whether the study succeeded. This is deliberate: a binary makes a
marginal cell look clean, and the 1,000-call AUC cell will be marginal.

### 5.5 Declared modal outcome

Pre-declared so a surprise is visible as a surprise:

> `hypervolume` is resolved at both budgets. `auc_top10` is resolved at 10,000 and marginal at
> 1,000. The trend is **positive but small** — separation grows with budget without the 1,000-call
> result being overturned.

If the outcome matches, say so and that it was predicted. If it does not, that is the finding.

## 6. The PR #171 slice

TDC PR #171 (merged 2022-08-26) added `Chem.AddHs(test_mol)` inside `Isomer_scoring.__call__`,
changing `isomers_c7h8n2o2`, `isomers_c9h10n2o2pf2cl`, `isomers_c11h24`, `sitagliptin_mpo` and
`zaleplon_mpo`. PMO's published numbers came from PyTDC 0.3.6 (pre-fix); every phase here ran 1.1.15
(post-fix). Measured on 2,000 ZINC molecules, the versions agree in aggregate (ρ ≈ 0.98) but
**disagree almost completely over the top-10 molecules AUC-top-10 integrates** (ρ ≈ 0.20,
mean |Δ| ≈ 0.5). Full write-up: `docs/NOVELTY_CHECK.md` §5.1.

Two measurements, deliberately separated:

1. **Free — offline re-scoring.** Re-score every logged molecule from the core sweep with the
   `*_prev` oracles. Costs no runs. Answers: *how far does the measured metric move on identical
   molecules?*
2. **Paid — 702 dedicated runs at 1,000 calls**, on the 3 affected oracles in the surviving set
   (`sitagliptin_mpo`, `zaleplon_mpo`, plus `isomers_c7h8n2o2` re-admitted for this slice only),
   driving the search with `*_prev`. Answers: *does the search itself go somewhere different?*

**What this slice cannot do.** It cannot tell you whether Phase 0's flip survives the fix. That
flip was across **settings**, and this study fixes `setting`. Say so plainly; do not let the slice
be read as settling it. Establishing that needs a separate study with settings varied.

`isomers_c9h10n2o2pf2cl` is not in the surviving set and is not re-admitted — adding an oracle the
reproduction gate excluded, for one slice, would be the kind of set-adjustment the project forbids.

## 7. Pre-registration — what gets frozen, in what order

Frozen in `BRS/preregistration_brs.json`, hashed with SHA-256 over the canonical form, and
**committed before the first run record exists**:

`backbones`, `setting`, `budgets`, `oracles`, `n_seeds`, `seed_ids`, `metrics`,
`metrics_sha256`, `floor`, `floor_formula`, `n_boot`, `alpha`, `criteria` (R, T, V with their
thresholds), `declared_modal_outcome`, `excluded_metrics` with reasons, `prev_slice`,
`power_statement`, `frozen_on`.

The analysis must **refuse to emit any number** when the hash does not verify, exactly as Phases
0–3 do. That refusal mechanism is the project's strongest methodological claim — the literature
proposes pre-registration templates; this enforces one — and it has fired before, in Phase 2.

**Order, non-negotiable:** design approved → pre-registration written and frozen → **owner commits
it** → runner written → sweep. No runner is written before that commit exists.

## 8. What is left to the builder

- Sweep runner structure: follow `scripts/run_sweep_phase2.py`. Resumable, skip completed cells,
  thread-based, `--workers` from cores. Refuse to start unless the pre-registration verifies.
- Slurm submission: extend `tools/slurm_reproduce.sh`; shard over `(budget, oracle)` for 4 nodes.
- Whether `brs_stats.py` re-exports `phase2_stats`'s helpers through a wrapper or imports them
  directly. **Import; never copy; never edit `phase2_stats`.**
- Figure selection and layout.
- Where the 78 seed ids come from — but they are **frozen in the pre-registration**, not chosen at
  run time.
- Checkpointing: 44 h across 4 nodes will be interrupted. Resumability is not optional.

## 9. Limitations to carry into the write-up

1. **L1 — oracle reuse.** The same 9 oracles as every prior phase. PMO offers no held-out set.
2. **L2 — one setting.** `explore_mid` only. Nothing here speaks to the flip across settings.
3. **L3 — runs not individually reproducible.** Process-global RNGs under concurrency.
4. **L4 — two budget points.** The shape between 1,000 and 10,000 is not measured; only the
   endpoints. This was a cost decision, taken to buy power (§4.1), and it is a real limitation.
5. **L5 — the 1,000-call AUC cell is marginal by design** (~80% power against the separation Phase 2
   measured). If the true separation is smaller than 0.133, power is lower than stated.
6. **L6 — PR #171.** Three oracles differ from the published benchmark's. §6 bounds it; it does not
   remove it.
7. **L7 — the floor assumes the Phase 2 separations carry to 10,000 calls.** They may not. The power
   statement in §5.4 is conditional on that and must be reported as conditional.
