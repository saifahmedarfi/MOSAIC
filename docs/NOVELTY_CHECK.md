# Step-0 novelty check

**Done 2026-11-28.** Open since Phase 0, where it was recorded as *"Not done. Literature search;
not a coding task."* This closes that item.

**Method.** Six web searches against the three claims the project could make, plus one on its
methodology. Findings are sorted into the honest categories: *already done*, *done in an adjacent
field*, *partially done*, *genuinely open*, *could not verify*. **Nothing below is cited from
memory** — every claim traces to a search result, and where a result was an abstract, a reference
list or a single secondary source, that is stated. Several items are marked for verification
against primary sources before they appear in a paper.

**Headline:** the project's framing needs to change, one of its studies is largely prior art, its
strongest novel claim is methodological rather than empirical, and the search turned up an
**undisclosed threat to validity** (§5) that is the single most important finding here.

---

## 1. Claim: landscape-conditional exploration — selecting an optimizer's exploration setting from cheap landscape diagnostics

**Status: done in an adjacent field, not in this one.** Per research-ideator's framing this is
often the strongest position: real novelty in the transfer, with a proven method to build on.

Per-instance algorithm selection driven by Exploratory Landscape Analysis (ELA) is an established
subfield of *continuous black-box* optimization, not a gap:

- **Mersmann et al. (2011)** were the first to explicitly develop landscape features for black-box
  optimisation and hence for algorithm selection.
- **Bischl et al. (2012)** presented an initial approach combining ELA and algorithm selection,
  on the BBOB suite.
- Current state-of-the-art automated algorithm selection relies on supervised learning over ELA
  feature sets, predicting the best-performing algorithm per instance.
- Active extensions: **Deep ELA** features combined with classical ones (2024); **MO-ELA** for
  box-constrained continuous multi-objective problems, which explicitly notes the features
  "could support per-instance configuration."

No molecular-optimization instantiation surfaced. **The molecular transfer appears open.**

### 1.1 The finding that should change the paper's framing

Two prior results bear directly on this project's `NULL`:

- *"Recent works question the generalization ability of popular AAS approaches,"* which motivated
  the design of alternative feature sets.
- A paper titled *"Exploratory landscape analysis is strongly sensitive to the sampling strategy."*

The home field has **already documented generalization failures** of landscape-based selection.
That is external corroboration of Phase 1's null, and it is a better framing than surprise:

> Not "landscape-conditional selection unexpectedly failed," but **"the first direct, pre-registered
> test in molecular optimization of a selection paradigm whose generalization is already contested
> in the field that invented it."**

This reframing is both more defensible and more honest. It also pre-empts the reviewer who knows
the ELA literature and would otherwise ask why the null is presented as news.

**To verify before drafting:** read Mersmann 2011, Bischl 2012 and the sampling-strategy paper in
full; the searches returned mostly abstracts, slides and reference lists.

## 2. Claim: the benchmark's resolution limit at a low oracle budget

**Status: partially done, and the most open of the three. Probably the best empirical contribution.**

- PMO's own headline is already a discrimination-null: *most "state-of-the-art" methods fail to
  outperform their predecessors under a limited oracle budget.* PMO evaluated 25 algorithms on 23
  tasks with **5 seeds** at **10,000** calls.
- A 2026 paper on LLM agents at low budgets argues that low-budget claims need **oracle-matched
  trivial search floors** as baselines — the same concern aimed at a different target.
- **No study surfaced that reports rank stability across seeds and budgets directly.**

So "can these methods be distinguished at this budget, and with what resolution" looks genuinely
under-examined. Studies 3 and 4 speak to it.

**Deviation that must be stated plainly:** this project ran **1,000** oracle calls, not PMO's
official 10,000. That is a tenth of the published setting and it changes comparability with PMO's
numbers. It is not unusual — a public reproduction repository notes running 1,000 for the same
reason — but it must be declared, not left for a reviewer to notice.

## 3. Claim: Pareto-front selection beats scalarized selection (Study 4 / Phase 3)

**Status: substantially already done. Treat Study 4 as a resolution measurement, not a comparison.**

- The 2023 *Patterns* review on computer-aided multi-objective optimization in small-molecule
  discovery already states that Pareto ranking — specifically non-dominated sorting — **replaces**
  a scalarized sum as the selection criterion, and that a scalarized problem yields only one point
  on the front. It reports that, by hypervolume, two multi-objective GA variants both beat a
  weighted-sum baseline (neither NSGA variant clearly winning).
- A 2025 study found Expected Hypervolume Improvement **consistently outperforms** fixed-weight
  scalarized EI on front coverage, convergence speed and chemical diversity — Bayesian
  optimization, so indirect evidence for a GA.
- A 2026 *Journal of Cheminformatics* paper reports hypervolume staying near zero under Chebyshev
  scalarization, and argues static weights bias search toward a narrow region of the front.

**Consequence for this project.** Study 4 was re-testing a direction the literature already
reports, and its pilot could not resolve it (δ_P = 0.019 against a 0.14 floor). Two honest
readings, and the paper should say which it takes:

1. The design lacked the resolution to see an effect prior work says is there — a statement about
   the apparatus, which is consistent with Study 3 and is the defensible reading.
2. The effect is smaller in this GA-at-1,000-calls regime than the BO and fine-tuning literature
   suggests — interesting, but **unclaimable** from 3 oracles and an exploratory pilot.

Take reading 1. Reading 2 needs the Stage B sweep that the stop condition correctly refused.

## 4. Claim: hash-enforced pre-registration as ML methodology

**Status: partially done — and this project's implementation goes further than the literature's. Likely its strongest novel claim.**

- **Hofman et al.** propose a lightweight pre-registration template for predictive modeling,
  fixing question, variables, data, metrics and baselines before the test set is used. Participants
  reported that comparing a paper to its pre-registration reveals null results that would otherwise
  go unreported. The authors note pre-registration cannot fully prevent data-dependent decisions.
- **Søgaard et al.** give a two-sided discussion for NLP: null findings get the same publication
  odds when studies are judged before results exist, but pre-registration may bias toward
  confirmatory work and could amplify publication bias.
- Position papers argue for embracing negative results and for **results-blind review**; another
  documents HARKing in deep learning.
- A **pre-registered negative result** exists in the LLM-compression literature — a direct format
  precedent worth reading for structure.

**The gap.** The literature proposes *templates and norms*. It did not surface an implementation
where the analysis code **mechanically refuses to emit a verdict** when the frozen rule's hash does
not match — enforcement rather than good intentions. This project has that, and it *fired*: Phase 2
returned `REFUSED` and the refusal was obeyed rather than worked around.

Lead the methods section with this. It is the one contribution no null result can weaken.

**Caveat:** all sources here are preprints and position papers. Treat as informed opinion. I did
not find a systematic survey of enforcement mechanisms, so the gap claim is "did not surface,"
**not** "does not exist."

---

## 5. Undisclosed threat to validity, found during this check

> [!CAUTION]
> **The project's isomer oracles are not the ones PMO's published numbers were produced on, and
> this is nowhere disclosed in the repository.**

**The mechanism.** An arXiv appendix reports that from **PyTDC 0.3.7 onward**, a bug fix
(**TDC PR #171**) changed the **Isomers**, **Sitagliptin MPO** and **Zaleplon MPO** oracles. The
original PMO benchmark was run on **PyTDC 0.3.6**, so its reported numbers depend on that version.
The same source compared 10k ZINC molecules between 1.1.14 and 0.3.6 and found **no discrepancies
for the other oracles** — the change is specific to those three.

**This project ran PyTDC 1.1.15** (`Phase 0/PHASE0_RESULTS.md:295`,
`Phase 1/PHASE1_RESULTS.md:419`), i.e. the post-PR-#171 oracles.

**Why it lands exactly on the load-bearing result:**

- Phase 0's `PARTIAL` rested on **2 pairs, in 1 of 3 backbones, both sharing the `isomer` cluster**
  (`src/phase1_source.py:15`, which already calls this "Thin").
- Phase 1's verdict consequence is explicitly *"The flip does not generalise beyond Phase 0's
  **isomer-driven** pairs."*
- Phase 3's L5 records that for `sitagliptin_mpo` and `zaleplon_mpo` one component is
  `_isomer(...)` (`src/phase3_source.py:679`) — and both are in the 9-oracle surviving set.

So the single signal the project ever found sits precisely on the oracle family whose
implementation changed relative to the benchmark the project positions itself against.

**Not disclosed.** A grep for `0.3.6`, `0.3.7`, `PR #171` and equivalents across every `.md` and
`.py` returns nothing. Phase 0 discusses PyTDC ≥0.4 *installation* problems, which is a different
issue.

**What this does and does not do.** It does **not** invalidate any run: every run is internally
consistent and every comparison in the project is within-project, against its own oracles. What it
affects is (a) comparability with PMO's published numbers, and (b) how much weight Phase 0's flip
can carry, since that flip may be partly specific to the post-fix isomer oracles.

### 5.1 VERIFIED AND MEASURED, 2026-11-29

**The PR, from the primary source.** `gh api repos/mims-harvard/TDC/pulls/171`: merged
**2022-08-26T18:49:41Z**, 4 files changed, title *"fix two bugs in zaleplon_mpo: 1. addH (add
hydrogen atom when evaluating isomer function); 2. smiles2formula"*. The diff adds
`test_mol2 = Chem.AddHs(test_mol)` inside `Isomer_scoring.__call__` (`oracle.py`, +116/−2) and
preserves the old behaviour as `Isomer_scoring_prev`, `isomers_c*_prev`, `sitagliptin_mpo_prev`
and `zaleplon_mpo_prev`. Only `sitagliptin_mpo_prev` and `zaleplon_mpo_prev` were registered in
`metadata.py`; the `isomers_c*_prev` objects are module attributes only.

**Both versions are callable from one modern install**, so PyTDC 0.3.6 never needs to exist. Run
`tools/check_isomer_oracle_versions.py` and `tools/stratified_oracle_divergence.py`.

**Measured on ZINC-250k** (the project's own starting pool; random sample, seed 0, n=2000,
PyTDC 1.1.15). Full output: `Phase 3/isomer_oracle_version_check-zinc-stratified.json`.

| oracle | overall ρ | **top-10 ρ** | **top-10 mean &#124;Δ&#124;** | top-10 frac differ |
|---|---:|---:|---:|---:|
| `isomers_c7h8n2o2` | 0.993 | **0.185** | **0.458** | 1.00 |
| `isomers_c9h10n2o2pf2cl` | 0.972 | **0.211** | **0.585** | 1.00 |
| `sitagliptin_mpo` | 1.000 | — | 0.000 | 0.00 |
| `zaleplon_mpo` | 1.000 | — | 0.000 | 0.00 |

**Read the top-10 column, not the overall one.** ~96% of ZINC molecules score below 0.2 on these
oracles and are rank-stable among themselves, which inflates the aggregate ρ to 0.99 and makes the
change look cosmetic. It is not. The project's primary metric is **AUC-top-10**, which integrates
the top ten molecules — and there the two versions disagree on **every** molecule by about half the
score range, with almost no rank agreement. In the mid strata (0.2–0.4) ρ goes **negative**
(−0.153 and −0.176): the two versions order those molecules in close to opposite sequence. An
optimizer climbs into exactly that regime.

**What this establishes.**

1. **Internal validity is intact.** Every arm in every phase used the same post-fix oracles, so
   every within-project comparison is sound. No verdict changes.
2. **Comparability with PMO's published table is void for these oracles.** PMO ran 0.3.6. In the
   top-10 regime its isomer numbers and this project's are not measuring the same function.
3. **Phase 0's flip is specific to the post-fix oracle definitions.** It was observed on
   `isomers_c7h8n2o2` (`explore_low`) vs `isomers_c9h10n2o2pf2cl` (`explore_mid`) — both affected.
   Whether that flip exists under the pre-fix oracles is **unknown and untested**; establishing it
   would mean re-running Phase 0's sweep against the `_prev` oracles, which is a new study with its
   own pre-registration, not a re-analysis.
4. `sitagliptin_mpo` and `zaleplon_mpo` show **zero** divergence on 2000 ZINC molecules and on the
   20-molecule probe set. Their isomer components sit at ~1e-5 and ~9e-4 here, so the geometric
   mean collapses identically both ways. Molecules an optimizer drove toward those target formulas
   are not represented in ZINC, so this is evidence about the starting pool, not about the
   optimized population.

**The honest sentence for the paper:** *"Three of the project's oracles are affected by TDC PR #171.
On the ZINC starting pool the post- and pre-fix isomer oracles agree in aggregate (ρ ≈ 0.98) but
disagree almost completely over the top-10 molecules the primary metric integrates (ρ ≈ 0.20,
mean |Δ| ≈ 0.5). All within-project comparisons used the post-fix oracles and are unaffected;
comparisons with PMO's published isomer results are not valid, and the Phase 0 flip is reported as
specific to the post-fix oracle definitions."*

---

## 5A. Claim: AUC-top-10 cannot separate these methods, while a diversity metric can

**Checked 2026-11-29, after the re-analysis made this the paper's headline.**
**Status: the direction is prior art; the statistical claim is open.**

### The nearest prior work, and it is close

**Thomas, O'Boyle, Bender & de Graaf, "Re-evaluating sample efficiency in de novo molecule
generation"** (arXiv:2212.01385, Dec 2022) adapts PMO's metric precisely because the plain top-10
cut is inadequate. It proposes three variants:

- **AUC Top-10 (Filtered)** — a property constraint: molecules beyond 4 SD of the training data's
  molecular weight or LogP are filtered out.
- **AUC Top-10 (Diverse)** — *"Gao et al. rationalise the selection of the highest-ranking ten
  molecules…"*, so the authors instead select **ten diverse molecules iteratively**, a molecule
  being added only if it is dissimilar enough to those already chosen.
- **AUC Top-10 (Combined)** — both together.

Its headline: accounting for molecular weight, LogP and *"the diversity of chemistry proposed,
re-orders the ranking of generative models."*

So **the idea that AUC-top-10 is an insufficient discriminator, and that diversity is the thing it
misses, is established.** Any write-up that presents that as new will be corrected on sight. Cite
this paper prominently and position against it, not around it.

### What it does not do — verified by exhaustive search of the full text

Searching the extracted text for `discriminat`, `indistinguish`, `statistical signific`,
`confidence interval`, `error bar`, `p-value` and `seeds` returns **zero relevant hits** (the one
`standard deviation` match is the molecular-weight filter). The paper reports **point-estimate
rankings with no stated uncertainty of any kind** — no intervals, no tests, no seed count, no
multiplicity control.

And it uses diversity **inside** the metric, as a selection filter for which ten molecules enter the
AUC. It never treats diversity as a **separate metric compared across methods with uncertainty.**

### Where that leaves this project's claim

| | Thomas et al. 2022 | this project |
|---|---|---|
| finding | the ranking **re-orders** under diversity-aware metrics | the ranking on `auc_top10` is **not statistically distinguishable at all**, while a standalone `diversity` metric is |
| uncertainty | none reported | shared-oracle hierarchical bootstrap, 95% CIs, Holm over 12 contrasts |
| diversity used as | a filter *within* AUC-top-10 | an independent metric, contrasted across arms |
| seeds | not stated | 15 |

**The contribution is the statistics, not the direction.** Phrase it that way.

There is also a sharp implication for their result, which should be made **fairly and carefully,
not as a gotcha**: if `auc_top10` contrasts between these methods are statistically
indistinguishable — and on these 9 oracles and 15 seeds, all three are, with CIs ±0.5–0.6 z against
effects ≤0.13 z — then a **re-ordering** of point-estimate ranks is substantially what one would
expect from noise. Their conclusion that diversity-aware metrics change the ranking may hold for
reasons stronger than theirs: the ranking was never stable to begin with. That is a contribution to
their argument, not a refutation of it, and it is worth a paragraph rather than a footnote.

**Caveat on this check.** One paper, read in full; the searches above were not exhaustive over the
literature. A claim of "nobody has reported statistical indistinguishability on PMO" rests on
"did not surface", **not** on "does not exist". State it that way.

## 6. Summary

| claim | status | consequence |
|---|---|---|
| Landscape-conditional exploration selection | adjacent field, established since 2011; molecular transfer open | reframe: first direct test in molecular optimization of a contested paradigm |
| Benchmark resolution at low budget | partially done; rank stability under-examined | **best empirical contribution**; declare the 1,000 vs 10,000 deviation |
| Pareto vs scalarized selection | substantially prior art | demote Study 4 to a resolution measurement |
| Hash-**enforced** pre-registration | norms proposed, enforcement not surfaced | **strongest novel claim**; lead methods with it |
| PyTDC isomer oracle change | **verified + measured** (§5.1) | PMO comparability void for these oracles; Phase 0's flip is post-fix-specific |
| AUC can't separate / diversity can | direction is prior art (Thomas et al. 2022); **statistics are open** (§5A) | the contribution is the CIs and multiplicity control, not the idea |

**Net.** Nothing here kills the paper. Two things shift: the empirical contribution moves from
"landscape selection fails" to "this benchmark cannot resolve it at this budget," and the
methodological contribution is promoted from supporting material to a headline. One study loses
most of its claim to novelty, and one new threat needs verifying.

## 5.2 MEASURED ON OPTIMIZER-PRODUCED MOLECULES, 2026-11-29

`docs/RUN_LIST.md` Block 1b asked the Windows box for the molecules Phase 0's runs produced, so
the PR-#171 divergence could be measured on the population that actually drove the flip. **Those
run records are gitignored and are not on this machine, so the original molecules cannot be
recovered.** What the question is really about, though, is a *mechanism* — an optimizer climbs
into the score regime where the two oracle versions disagree — and that is testable with fresh
optimizer populations generated under Phase 0's own configuration.

`tools/generate_optimizer_population.py` ran `graph_ga` at Phase 0's budget (1,000 calls) on both
pre-registered isomer oracles, at `explore_low` and `explore_mid`, seeds 0–2, and pooled every
molecule scored: **9,305 unique molecules**, of which **1,944 score above 0.4**. ZINC, by contrast,
puts ~96% of its mass below 0.2. The optimizer went exactly where the mechanism said it would.

Divergence on that population (`Phase 3/isomer_oracle_version_check-optimizer-population.json`):

| oracle | ZINC overall ρ | **optimizer overall ρ** | optimizer frac differ | optimizer mean &#124;Δ&#124; | **top-10 ρ** |
|---|---:|---:|---:|---:|---:|
| `isomers_c7h8n2o2` | 0.993 | **0.769** | 0.896 | 0.139 | **−0.408** |
| `isomers_c9h10n2o2pf2cl` | 0.972 | **0.701** | 0.976 | 0.147 | 0.191 |

**This is substantially worse than the ZINC measurement, and it is the measurement that counts.**
On ZINC the aggregate Spearman was 0.993/0.972, which reads as "ranking preserved, threat
cosmetic". On the molecules an optimizer actually produces it is 0.769/0.701, with ~90–98% of
molecules scoring differently between the two oracle versions. For `isomers_c7h8n2o2` the top-10
Spearman is **−0.408**: over the ten molecules AUC-top-10 integrates, the two versions order them
in close to *opposite* sequence.

Note also the mid-score strata, where the optimizer spends most of its time: ρ = −0.014 (0.2–0.4)
and 0.088 (0.4–0.6) for `c7h8n2o2`. The two versions are essentially uncorrelated there.

**What this does and does not change.** It does not invalidate a single run: every comparison in
this project is within-project, against one fixed oracle version. What it does is retire the
"cosmetic" reading. The honest statement for the paper is now stronger and more specific:

> Phase 0's isomer-cluster scores are **version-contingent**, and the flip must be reported as
> specific to the post-PR-#171 oracles. Comparability with PMO's published numbers is void for
> these oracles, not merely uncertain.

**Caveat, stated plainly:** these are *fresh* runs, not Phase 0's. They share Phase 0's backbone,
budget, settings and oracles, but not its molecules. They are evidence about the mechanism and the
regime, and they are not a reconstruction of Phase 0's population. `Phase 3/optimizer_population_provenance.json`
records that distinction.

---

## 6. Study 6: the budget ladder, checked 2026-11-29

Four searches against the claims Study 6 would make. Same honesty categories.

### 6.1 Claim: charging the selector's probe to the same budget it is scored on

**Status: already done, and recently.** This framing is *not* novel and the paper must not claim it.

- **"On the Influence of the Feature Computation Budget on Per-Instance Algorithm Selection for
  Black-Box Optimization"** (arXiv 2605.04954) argues that for a fair comparison the selected
  algorithm's budget should be reduced by what feature computation consumed — exactly the
  accounting this project uses. It reports that per-instance selection stayed *reliable* even when
  **25% of the budget** went to feature computation.
- A general algorithm-selection overview states the informal rule: feature cost should not exceed
  the gain from selection.
- Per-run selection work notes the overhead is significant because the initial sample used to
  extract features is usually not reused by the chosen algorithm.

**The interesting part is the disagreement, not the framing.** That paper found selection survives
a 25% probe in continuous black-box optimization; this project measured the opposite sign in
molecular optimization, where the probe cost exceeded the gross gain by roughly an order of
magnitude. A cross-domain contradiction is a real finding, and it is the honest way to position
§5c — not as "we invented budget-charged selection".

### 6.2 Claim: a closed-form break-even condition for budget-charged selection

**Status: genuinely open, as far as four searches reach.** This is Study 6's strongest theoretical
claim.

The search for a canonical break-even formula returned none. The only explicit break-even
calculation found was an *amortized* one from the coreset literature — the number of repeated runs
needed to recover a one-time construction cost — which is a different quantity: it applies to
amortization across runs, not to a per-instance split of one shared budget. The only break-even
statement for the per-instance case was the informal "cost should not exceed gain".

What the Probe-Payoff Inequality adds over that informal rule is the part that makes it usable:

1. it decomposes the net gain into a gross term and a **displacement** term `D(B,p) = A(B)−A(B−p)`,
   which is a property of the budget curve and nothing else;
2. it bounds the gross term by the **hindsight ceiling** `G*`, giving a condition that forbids a
   win for *every* selector rather than for one particular selector — so a direction can be ruled
   out before a model is built;
3. it derives the budget dependence from the curve's shape: under `A(B)=α+β·ln B`, a
   **proportional** probe costs `β·ln(1/(1-ρ))` at every budget, so scaling the budget never
   rescues selection, while an **absolute** probe decays as `β·p/B`.

Point 3 is the one that contradicts the field's working assumption ("it will pay off at the real
budget"). None of the searched sources derives it.

**Caveat:** "did not surface in four searches" is not "does not exist". The claim in the paper
should be the narrow one — no closed-form condition surfaced for the same-budget per-instance case
— and should cite 2605.04954 as the nearest prior art.

### 6.3 Claim: the shape of the AUC-top-10 budget curve

**Status: not measured anywhere that surfaced.** Searches returned adjacent results only:
diminishing returns in *model size* for molecular language models; a log-linear scaling law for
test-time training in drug design; a single-agent saturation point at 40,000. **No source measures
the concavity of AUC-top-10 against oracle budget directly.** Study 6's ladder does, which is why
C_SHAPE is worth reporting on its own.

### 6.4 Claim: the resolution floor, and whether PMO's leaderboard gaps are significant

**Status: partially done for ML benchmarks generally; open for PMO specifically.**

- **Bouthillier et al., "Accounting for Variance in Machine Learning Benchmarks"** is the direct
  prior art for variance decomposition in benchmarking and must be cited. Minimum-detectable-effect
  reasoning is well established: MDE falls with sample size and rises with variance, and clustered
  observations inflate it through an intraclass-correlation term.
- Several 2026 preprints apply MDE reasoning to LLM benchmarks — sampling more responses per
  question cut one MDE from 13.2% to 7.5%; small benchmarks cannot resolve small differences
  (4.3 pts for HumanEval at n=164 vs 0.5 pts for full MMLU).
- **For PMO specifically: nothing surfaced.** No source quantifies rank stability across seeds on
  the official leaderboard, and none tests whether leaderboard gaps survive multiple-comparison
  correction.

So the general method is prior art and must be credited; the **instantiation** — that a
fixed-oracle-budget benchmark has a floor set by its *task count* rather than its seed count, and
what that floor is for PMO — is open. The sharp, citable form is the limit: as seeds → ∞,
`MDD → (z+z)·σ_oracle/√n`. The standard response to a noisy benchmark result, "run more seeds",
**cannot** work below that floor. That turns this project's existing empirical observation into a
design rule.

### 6.5 Claim: a benchmark budget below a backbone's initialization cost cannot identify that backbone's own hyperparameters

Checked 2026-11-30, after the finding surfaced in `mol_ga`'s sweep (§5e.7 of the draft).

**Status: PARTIALLY ANTICIPATED. The accounting is known; the identifiability consequence is not,
and the collision with the field's standard budget is not.** Three strands of prior work come close
and the claim must be stated against them, not over them.

1. **The `B − B₀` accounting is established in evolutionary computation.** A 2025 paper on
   population initialization treats the initializer and the search as drawing from one shared pool
   of function evaluations, so the initializer's spend directly reduces what search can use, and
   notes that under limited evaluations the goal is "a high-quality initial population with a small
   number of FEs." That is the same arithmetic. It is framed as an *efficiency* problem — how to
   initialize well cheaply — not as a *measurement* problem.
2. **"The initial population matters, and PMO work overlooks it" is already published.** The
   MOLLM / ExLLM line of work states plainly that the initial population plays a critical role in
   the final outcome of genetic-based algorithms under a fixed budget and that most prior studies
   have overlooked its significance; it varies the *content* of the start (top-100, bottom-100,
   random ZINC-250K). It also notes that REINVENT, DyMol and Genetic-GFN cannot have their initial
   population set at all, which makes cross-method comparison uneven. **Any claim that this project
   discovered that initialization matters would be false.**
3. **Prescreening cost is already flagged as an accounting hole.** EW-SFT initializes from the 40
   highest-scoring ZINC-250K molecules and explicitly *excludes* the 250k×23 prescreening
   evaluations from the reported budget; Graph-GRPO notes prescreening consumes 250k oracle calls
   and reports a cold-start setting separately for that reason. So the community already knows
   pre-search oracle spend can distort a budget.

**What no source we found states.** Those three say initialization is costly, consequential, and
awkwardly accounted. None draws the identifiability conclusion: that when `B ≤ B₀` the backbone's
own hyperparameter settings produce **bit-identical runs**, so a comparison at that budget carries
*zero* information about them rather than merely noisy information — and that no amount of seeds,
oracles or statistical care can recover any, because there is no signal to recover. We also found
no source that checks the field's reported budgets against the backbones' initialization sizes, and
that check is what makes this bite: `mol_ga`'s start is 500 and a large part of the molecular
optimization literature, including this project's own earlier phases, reports results at 1,000.

**The defensible form of the claim**, and the one the draft uses:

> Initialization cost `B₀` is a *resolution floor* and not only an efficiency cost. Below `B₀` a
> backbone's exploration settings are unidentifiable by construction; above it the benchmark
> measures `B − B₀` calls of search while reporting `B`. The floor is computable from a
> configuration file before any run, and we verified it at the record level rather than inferring
> it: `mol_ga`'s three settings emit identical SMILES in identical order through index 499 and
> first differ at index 500; `graph_ga`'s, with a population of 100, first differ at index 112.

The verification at record level is the part that is cheap to do and that we have not seen done.
The arithmetic is not ours; the consequence for *measurement*, and the demonstration, are.


---

## Sources

- [Automated Algorithm Selection: Survey and Perspectives](https://arxiv.org/html/1811.11597.pdf)
- [Algorithm Selection Based on Exploratory Landscape Analysis and Cost-Sensitive Learning](https://www.statistik.tu-dortmund.de/~bischl/mypapers/algorithm_selection_based_on_exploratory_landscape_analysis_and_cost_sensitive_learning.pdf)
- [Automated Algorithm Selection on Continuous Black-Box Problems By Combining ELA and Machine Learning](https://arxiv.org/pdf/1711.08921)
- [Synergies of Deep and Classical Exploratory Landscape Features for Automated Algorithm Selection](https://link.springer.com/chapter/10.1007/978-3-031-75623-8_29)
- [MO-ELA: Rigorously Expanding Exploratory Landscape Features for Automated Algorithm Selection in Continuous Multi-Objective Optimisation](https://arxiv.org/pdf/2602.00098)
- [Exploratory landscape analysis (overview slides)](https://pages.mini.pw.edu.pl/~mandziukj/2021-11-17.pdf)
- [Sample Efficiency Matters: A Benchmark for Practical Molecular Optimization (PMO)](https://proceedings.neurips.cc/paper_files/paper/2022/file/8644353f7d307baaf29bc1e56fe8e0ec-Paper-Datasets_and_Benchmarks.pdf)
- [PMO on arXiv](https://arxiv.org/abs/2206.12411)
- [What Are LLM Agents Actually Learning on Low-Budget Molecular Optimization Benchmarks?](https://arxiv.org/pdf/2611.08522)
- [A Genetic Algorithm for Navigating Synthesizable Molecular Spaces](https://arxiv.org/html/2509.20719v1) — the PyTDC PR #171 / Isomers finding
- [pmo-experiments (reproduction at 1,000 calls)](https://github.com/nkwork9999/pmo-experiments)
- [Computer-Aided Multi-Objective Optimization in Small Molecule Discovery (Patterns, 2023)](https://www.cell.com/patterns/fulltext/S2666-3899(23)00001-6)
- [Bayesian Optimization for Molecules Should Be Pareto-Aware](https://arxiv.org/html/2507.13704v2)
- [The impact of reward scalarization and weight scheduling on optimization dynamics in multi-objective molecular design](https://link.springer.com/article/10.1186/s13321-026-01273-8)
- [Pre-registration for Predictive Modeling (Hofman et al.)](https://arxiv.org/pdf/2311.18807)
- [A Two-Sided Discussion of Preregistration of NLP Research](https://arxiv.org/abs/2302.10086)
- [Position: Embracing Negative Results in Machine Learning](https://arxiv.org/pdf/2406.03980)
- [HARK Side of Deep Learning](https://arxiv.org/pdf/1904.07633)
- [Pre-registered tests of solid-state-physics-inspired LLM compression: a cluster-level negative result](https://arxiv.org/pdf/2609.34292)
- [Re-evaluating sample efficiency in de novo molecule generation (Thomas et al. 2022)](https://arxiv.org/pdf/2212.01385) — the nearest prior art for §5A
- [Genetic-guided GFlowNets for Sample Efficient Molecular Optimization](https://proceedings.neurips.cc/paper_files/paper/2024/file/4b25c000967af9036fb9b207b198a626-Paper-Conference.pdf)
- [On the Influence of the Feature Computation Budget on Per-Instance Algorithm Selection for Black-Box Optimization](https://arxiv.org/html/2605.04954) — nearest prior art for Study 6's budget accounting
- [Per-run Algorithm Selection with Warm-starting using Trajectory-based Features](https://arxiv.org/html/2204.09483v2)
- [Accounting for Variance in Machine Learning Benchmarks (Bouthillier et al.)](https://www.researchgate.net/publication/349787257_Accounting_for_Variance_in_Machine_Learning_Benchmarks) — prior art for the variance decomposition
- [Are Coreset Selection Methods Worth Their Cost?](https://arxiv.org/pdf/2609.22894) — the amortized break-even, a different quantity
- [Genetic algorithms are strong baselines for molecule generation (mol_ga)](https://arxiv.org/pdf/2310.09267)
- [AustinT/mol_ga reference implementation (MIT)](https://github.com/AustinT/mol_ga)
- [hyeonahkimm/genetic_gfn reference implementation](https://github.com/hyeonahkimm/genetic_gfn)
- [Test-Time Training Scaling Laws for Chemical Exploration in Drug Design](https://arxiv.org/html/2501.19153)
- [A Large Scale Investigation of Scaling Limits in Chemical Language Models (NovoMolGen)](https://arxiv.org/html/2508.13408)
- [A Novel Population Initialization Method via Adaptive Experience Transfer for General-Purpose Binary Evolutionary Optimization](https://arxiv.org/pdf/2512.00341) — the shared-budget `B − B₀` accounting, framed as efficiency
- [MOLLM / ExLLM: Multi-Objective LLM for Molecular Design](https://arxiv.org/html/2502.12845v1) — states the initial population is critical and overlooked in PMO work; nearest prior art for §6.5
- [Elite-Weighted Supervised Fine-tuning for Goal-Directed Molecular Optimization](https://arxiv.org/html/2609.00189) — excludes 250k×23 prescreening calls from the reported budget
- [Graph-GRPO: Training Graph Flow Models with Reinforcement Learning](https://arxiv.org/pdf/2603.10395) — reports a cold-start setting because prescreening consumes 250k oracle calls
- [Initial Population for Genetic Algorithms: A Metric Approach](https://www.researchgate.net/publication/220862320_Initial_Population_for_Genetic_Algorithms_A_Metric_Approach) — the classical initial-population size/diversity trade-off
