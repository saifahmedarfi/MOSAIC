# A pre-registered test of landscape-conditional exploration in molecular optimization, and what the benchmark could not see

**DRAFT — 2026-11-29.** Author block and venue deliberately omitted: this repository is public.
Every number traces to `MOSAIC_final_analysis.ipynb` or a committed artefact; §9 is the provenance
table. Nothing here is a number no command produced.

---

## Abstract

Methods for sample-efficient molecular optimization are ranked by AUC-top-10 at a fixed oracle
budget, and the best exploration setting is widely assumed to depend on the task's fitness
landscape. We tested that assumption under decision rules frozen as JSON with SHA-256 digests and
committed before any run existed: seven pre-registered studies, 1,536 optimization runs. It did not
survive — a pilot's winning-setting flip did not generalise to 23 oracles, and at 1,000 calls
AUC-top-10 separates no pair of three standard optimizers while a diversity metric separates them
decisively.

The budget is why. Across two backbones and 250–10,000 calls, **resolving power is not monotone in
budget** and **neither backbone separates any setting at 1,000 calls** — the budget every earlier
study here, and much of the field, reports. The winner also *changes rank with budget* on both, at a
crossing point that differs between them: the least exploratory setting is marginally best at the low
end and worst by 0.098 AUC at 10,000. The sought-after rank flip is real, but driven by budget, not
landscape. A second floor needs no statistics: a backbone whose initialization spends 500 oracle
calls produces *identical* molecules under every setting below that budget, so at 1,000 calls half
its reported budget was never search. Settings also differ **10.26×** in wall-clock at identical
oracle budget, a cost the metric does not charge.

We also derive a condition under which no budget-charged selector can profit, and report that its own
pre-registered test was **unsatisfiable by construction** — the third such criterion in this project.
That recurrence is our main methodological claim: freezing a criterion prevents drift but never shows
it is passable, so pre-registrations need a satisfiability check before they are frozen.

---

## 1 Introduction

Since the PMO benchmark, sample efficiency has been the organising concern in de novo molecular
design: methods are compared at a fixed, small oracle budget, and ranked by AUC-top-10. Alongside
that convention sits an assumption that is rarely stated and, to our knowledge, never tested
directly — that **which exploration setting wins depends on the landscape of the task**, so a cheap
up-front diagnostic could pick the setting before the budget is spent.

The assumption is attractive because the analogous idea is well established elsewhere. In
continuous black-box optimization, per-instance algorithm selection driven by exploratory landscape
analysis (ELA) has been developed since Mersmann et al. (2011) and Bischl et al. (2012), and is an
active subfield. What is less often carried across is that **the same literature has documented
generalization failures of that paradigm**, and that ELA features are known to be sensitive to the
sampling strategy used to compute them.

This paper reports a direct, pre-registered test of the molecular instantiation. We state the
result plainly: we did not find it. We then ask the sharper question the failure provokes — not
"why doesn't it work" but **"could this benchmark have shown us if it did?"** — and answer it from
data already collected.

**Contributions.**

1. A five-study pre-registered falsification of landscape-conditional exploration, with the rule
   hash-verified and committed before any run, and the ordering provable from commit timestamps.
2. Evidence that **AUC-top-10 does not discriminate** between three standard optimizers at 1,000
   oracle calls, while a diversity metric does — with intervals and multiplicity control, which the
   nearest prior work does not report.
3. A variance decomposition showing the limiting uncertainty is **between oracles**, so the standard
   remedy of adding seeds cannot help; demonstrated by killing a designed 44-cluster-hour study at
   review.
4. A reproducibility finding: an upstream oracle bug fix (TDC PR #171) leaves rank correlation at
   ρ≈0.98 over the chemical bulk but ρ≈0.20 over the top ten — exactly the molecules AUC-top-10
   integrates.
5. A working demonstration that **enforced** pre-registration — analysis code that refuses to emit a
   verdict on hash mismatch — catches errors that pre-registration as a norm does not.

## 2 Related work

**Landscape-driven algorithm selection.** ELA-based per-instance selection in continuous black-box
optimization is mature, with supervised models predicting the best algorithm from landscape
features. We adopt its framing and its caution: recent work questions the generalization of these
approaches, which motivated alternative feature sets. Our result is the molecular instantiation of a
concern already live in the originating field.

**Benchmark adequacy.** The closest prior work is Thomas et al. (2022), *Re-evaluating sample
efficiency in de novo molecule generation*, which adapts PMO's metric precisely because the plain
top-10 cut is inadequate, proposing AUC-top-10 (Filtered), (Diverse) and (Combined) variants. Its
headline is that accounting for molecular weight, LogP and "the diversity of chemistry proposed,
re-orders the ranking of generative models."

**We are not claiming priority on that direction.** The idea that AUC-top-10 under-discriminates and
that diversity is what it misses is theirs. Our contribution is the statistics they do not report:
that paper gives point-estimate rankings with no stated uncertainty — no intervals, no tests, no
seed count, no multiplicity control — and uses diversity as a *filter inside* the metric rather than
as a separate metric compared across methods. Our finding also strengthens theirs by a route they
did not take: if AUC-top-10 contrasts are statistically indistinguishable, then a **re-ordering** of
point-estimate ranks is close to what noise alone predicts, so their conclusion may hold for a
firmer reason than they gave.

**Pre-registration in machine learning.** Templates and norms have been proposed, alongside
results-blind review and documentation of HARKing. What we did not find is an implementation in
which the analysis **mechanically refuses** to produce a verdict when the frozen rule's digest does
not verify. That mechanism, and the fact that it fired, is §7.

## 3 Method

**Backbones and settings.** Three optimizers — a SMILES RNN with experience replay
(`augmented_memory`), the same backbone without it (`reinvent`), and a graph genetic algorithm
(`graph_ga`) — each with low / mid / high exploration settings. Oracles are PMO property functions.

**Pre-registration.** Before any run, each study's decision rule was serialised canonically, hashed
with SHA-256, written to disk and committed. The analysis recomputes the digest and **returns
`REFUSED` rather than a verdict** on mismatch. Ordering is verifiable from commit timestamps: in the
second study, the pre-registration was committed at 14:24:28 and the first sweep record written at
14:24:37, nine seconds later.

**The common unit.** Metrics are incommensurable in raw units, so each is converted to a pooled
across-seed standard deviation scale:

    z(m,o,a) = [X(m,o,a) − mean_a X(m,o,·)] / SD_pool(m,o),    score(m,a) = mean_o z(m,o,a)

Each arm is centred on the mean **across arms** within an (metric, oracle) cell and divided by the
across-seed SD of that cell pooled over arms. Output is already in SD units; a threshold stated in z
is never rescaled.

**Uncertainty.** A shared-oracle hierarchical bootstrap: per draw the **oracle list is resampled
once and used for every arm**, then seeds are resampled independently within each (oracle, arm)
cell. Resampling oracles independently per arm destroys the pairing and makes a null true by
construction — a mistake present in an earlier internal implementation, which we flag because it is
easy to make. The confidence-interval denominator is the number of bootstrap draws, not the number
that scored; renormalising on scored draws turns a missing-data run into a decisive one.

## 4 The seven studies

| study | question | verdict | runs |
|---|---|---|---|
| 1 | does the winning setting flip across landscape clusters? | `PARTIAL` | 216/216 |
| 2 | does the flip generalise at 23 oracles? | **`NULL`** | 405/405 |
| 3 | is the null a measurement ceiling? | `REFUSED` | 405/405 |
| 4 | does a second metric break the ceiling? | **no verdict** | 0 |
| 5 | does the null hold across budget and probe length? | **`NULL-ROBUST`** | 240/240 |
| 6 | what happens at the benchmark's own 10,000-call budget? (§5e) | **`THEORY-FAILS`** | 270/270 |
| 7 | does the inequality bound *admissible* selectors? (§5e.5) | `PAYOFF-BOUND-HOLDS` | 0 — re-analysis |

Studies 6 and 7 are not part of the Studies 1–4 falsification chain and cannot overturn any verdict
in it; both say so in their own frozen rules. Study 6 exists because budget is on the project's
do-not-adjust list, so asking what happens at 10,000 calls required a new study rather than a
re-run. Study 7 exists because Study 6's own bound test turned out unsatisfiable by construction
(§5e.4); it corrects the test in a separately frozen rule and is explicitly confirmatory, not blind.
Study 6 reports two of five backbones at the time of writing, both genetic algorithms; §9.17 is
the limitation this creates.

These are *our* numbers, not the proposal's. The repository directories carry an earlier,
colliding numbering; the mapping, and what each study does and does not satisfy, is this:

| study | repo directory | proposal section | satisfied? |
|---|---|---|---|
| 1 | `Phase 0/` | the pre-registered falsification | yes |
| 2 | `Phase 1/` | §7.2 (23 oracles) | partly — the two additional backbones were never added |
| 3 | `Phase 2/` | — | not in the proposal; metric sensitivity |
| 4 | `Phase 3/` | — | not in the proposal; Pareto-front selection |
| 5 | `Phase 3/` (stress) | **§7.4** (transfer, sensitivity) | yes, except the docking oracle, reported NOT RUN |
| — | — | **§7.3, the controller** | not built inside the chain — gated on a `GO` that never came. Built and measured as exploratory work in §5c |

Two separate studies carry the name "Phase 3" in the repository: the Pareto-selection study
(Study 4) and the stress-and-generality study (Study 5). They have different pre-registrations,
different criteria and different outcomes, and we keep them apart throughout.

We state §7.3 plainly because it was the proposal's actual thesis. No controller was built
*inside the chain*, because the chain never produced the `GO` that gated it. Study 5 bounds what
one could have been worth (§5b), and §5c then builds one and measures it directly. That follow-up
is explicitly outside the pre-registered chain and overturns nothing in it.

**Study 1** found a flip, but in one backbone and on two oracles that shared a single landscape
cluster. Its own write-up calls this thin.

**Study 2** tested it at scale and returned `NULL`, with the pre-registered consequence: *"The flip
does not generalise beyond Study 1's isomer-driven pairs. The premise is dead at this budget."* We
disclose that **its Criterion A could not have passed**: the rule required two confirmable cluster
pairs and the confirmation set admitted at most one. That failure is a design artefact and carries
no evidence. **Criterion B — whether any cheap diagnostic tracks the winner — failed on its own
terms with the full oracle set, and that failure is informative.** We keep the two separate.

**Study 3** asked whether the null was a measurement ceiling. Its verdict is `REFUSED`: a gate
requiring agreement with Study 2's manifest to within 1e-6 failed on 63 of 63 cells (maximum
deviation 0.0389), because that manifest was itself produced by a concurrent run whose seeding is
process-global. The gate was unsatisfiable by construction — the second such criterion — and the
refusal was obeyed rather than worked around.

**Study 4** proposed hypervolume as the discriminating metric. Its pilot returned `UNRESOLVABLE`:
the candidate margin, 0.019 z, fell below the design's 0.14 z resolution limit, so a stop condition
fired and an 810-run sweep was never spent. Both numbers are read directly from
`Phase 3/phase3_pilot.json`, whose digest matches its report's inventory. **We disclose that this
study's pre-registration was never frozen** (`status: unfrozen`, `sha256: null`): the 0.14 threshold
was fixed in its design document rather than in a committed rule, and its own report says so. The
stop condition was therefore honoured by the author, not enforced by the mechanism — unlike Study 3's
refusal. We count it as discipline, not as enforcement.

**Study 5** took the one objection Study 2's null invites — *"dead **at this budget**"* — and tested
it. Re-applying Phase 1's frozen, unmodified criteria across 4 budgets (250–2,000), 4 probe lengths
(75–600 calls) and 2 backbones, 240 runs in 297 minutes, it returned **`NULL-ROBUST`**, its declared
modal outcome. The landscape flip is confirmed **nowhere in the grid**: 0 pairs confirmed in all 8
backbone × budget cells. Its five gates all passed, including a truncation-equivalence proof (AUC
delta 0.000) that licenses reading four budgets off one sweep rather than assuming it.

## 5 What the benchmark can and cannot resolve

*(Exploratory. The statistic was chosen after seeing the data; it reaches no verdict and does not
overturn Study 3's `REFUSED`.)*

On Study 3's 405 runs — 9 oracles × 3 backbones × 15 seeds, exploration setting fixed — we compute
all twelve pairwise arm contrasts, Holm-corrected. Three of the seven pre-registered metrics are
excluded for verified defects: `front_coverage` is identically `front_size/1000` (maximum deviation
0.0); `novelty` is degenerate, with 376 of 405 runs at exactly 1.0 and zero pooled SD on 8 of 9
oracles; `scalarization_loss` rises when the Pareto front grows, so it reads success as failure.

| metric | contrasts with CI excluding 0 | surviving Holm | widest half-width |
|---|:---:|:---:|---:|
| **`auc_top10`** | **0 / 3** | **0 / 3** | 0.63 z |
| `hypervolume` | 1 / 3 | 0 / 3 | 0.71 z |
| `front_size` | 0 / 3 | 0 / 3 | 0.52 z |
| **`diversity`** | **2 / 3** | **2 / 3** | 0.73 z |

All three AUC-top-10 contrasts are ≤0.13 z. The two surviving diversity contrasts are +1.35 z
(`augmented_memory` over `graph_ga`, Holm p = 0.010) and −1.20 z (`graph_ga` under `reinvent`, Holm
p = 0.011); both are large, consistently signed across oracles, and not degeneracy artefacts.

> **At 1,000 oracle calls the metric the field ranks methods by cannot distinguish them, while a
> population-diversity metric distinguishes them decisively. The methods differ; AUC-top-10 does not
> see it.**

`hypervolume`'s single contrast (+0.84, raw p = 0.006) does **not** survive correction (p = 0.060).
We flag this because Study 4 was premised on hypervolume being the discriminating metric.

![Twelve pairwise contrasts with bootstrap confidence intervals, against the resolution floor](../figures_final/fig1_resolution_forest.png)

**Figure 1.** All twelve contrasts, with shared-oracle bootstrap intervals. Every `auc_top10`
interval spans zero; the two surviving `diversity` contrasts do not.

## 5b What a landscape-conditional controller would have been worth

§7.3 proposed a controller that reads a cheap diagnostic and picks an exploration setting. It was
never built. Study 5 measures the ceiling on what it could have achieved, which settles the question
more firmly than building one would have.

A controller must **spend** oracle budget measuring the landscape before it can condition on it. So
the quantity that matters is not whether conditioning helps, but whether it helps more than the
probe costs. Study 5 evaluates exactly that over the budget × probe-length grid, estimating headroom
on held-out seeds — choose the setting on four, score it on the fifth, rotated — so the winner's
curse cannot inflate it.

**Viable cells: 0 of 26.** Net gain is negative in every cell, and in 25 of 26 the whole interval
lies below zero.

| backbone | B = 250 | 500 | 1000 | 2000 |
|---|---:|---:|---:|---:|
| `graph_ga` (probe 75) | −0.056 | −0.026 | −0.015 | −0.010 |
| `reinvent` (probe 75) | −0.030 | −0.031 | −0.024 | −0.018 |

![Headroom before probe cost, and net gain after the cheapest probe, by budget](../figures_final/fig4_controller_bound.png)

**Figure 4.** Left: the ceiling on landscape-conditional choice if the diagnostic were free. Right:
net gain after paying for the cheapest probe available. Both panels sit below zero almost
everywhere.

The deeper point is in the headroom term, before any probe is paid for. Across all eight
backbone × budget cells the headroom from perfect landscape-conditional choice never exceeds
**+0.0014 AUC**, and in seven of eight it is **negative**. A controller given its diagnostic *for
free* would still not have won. The probe cost merely makes the loss unambiguous.

Three further measurements point the same way:

- **The diagnostic does not predict the winner.** The pre-registered primary feature `gini` gives
  ρ = +0.57 (p = 0.93) on `graph_ga` and ρ = −0.28 (p = 0.29) on `reinvent`, **identically at all
  four probe lengths** — a longer probe buys no signal. With n = 8 oracles these permutation
  p-values are exact (8! = 40,320), not Monte Carlo.
- **Following the rule is worse than guessing.** The `gini` rule's hit rate is **0.188 against a
  chance rate of 0.333**, forfeiting 0.0105 AUC on average.
- **The winner does not transfer between backbones.** Agreement is **0.250, also below chance**, so
  a setting tuned on one backbone is not merely useless elsewhere but mildly misleading.

And the premise fails even for a budget-*agnostic* rule: only 10 of 16 oracles keep the same winning
setting across all four budgets. An oracle whose best setting moves with budget cannot be served by
any fixed or conditional choice that ignores budget.

*(Study 5's criteria are Phase 1's, frozen and unmodified, carried over by reference — `min_pairs`,
the 0.95 replication requirement, α, the BH q, `n_boot`, the primary feature and its direction. A
stress test whose thresholds are chosen after seeing the stress is not a stress test.)*

## 5c The controller, built and measured

*(Exploratory, outside the pre-registered chain, against a rule frozen and committed before any
result existed — `sha256 33d74be5…`. It reaches its own verdict and overturns nothing above.)*

§5b bounds the controller from above. This builds it. Four controller families — nearest training
oracle in diagnostic space, a depth-2 tree, the project's pre-registered `gini` rule, and a
cluster-tag vote — are fit on seven oracles and applied to the eighth, rotated over all eight, for
both backbones. Against them: each fixed setting, the best fixed setting chosen on the training
oracles, a uniform-random policy, an online explore-then-commit bandit, and the unachievable
per-oracle ceiling.

The evaluation is **exact rather than estimated**. Study 5's design is a complete factorial — all
three settings were run for every (oracle, backbone, budget, seed) — so a policy's counterfactual
choice has a recorded outcome. No off-policy correction, no simulation, and no new oracle calls.

![Gross and net controller performance, and the budget trend](../figures_final/fig5_controller.png)

**Figure 5.** Left: at the reference point, each policy's gain over the best fixed setting with the
probe free (dot) and net of it (×). Right: the best net gain at the cheapest probe, against budget.

**The controller works, and cannot be afforded.** Conditioning beats the best fixed setting by
+0.0009 to +0.0088 AUC when the diagnostic is free, and in **40 of 160** grid cells that gross gain
has an interval separated from zero. The probe costs 0.055 and 0.068 at the reference point. Net of
it, **0 of 160 cells** clear zero. The prize is real and the price is about ten times larger.

Three things in the detail matter more than the headline:

- **An online bandit beats every landscape-conditional controller.** On `graph_ga` it gains +0.0088
  gross with 6/8 hits, the best of any policy, using no landscape features at all — it simply tries
  the three settings briefly on the task in front of it. The promising direction is adapting
  *online from the optimization*, not paying separately to characterise the landscape first.
- **The project's own pre-registered `gini` rule is the worst controller on `graph_ga`** — 1/8 hits,
  negative even before the probe is paid for. The diagnostic the proposal named is the one that
  fails hardest, consistent with §5b measuring it below chance.
- **The ceiling is tiny.** Perfect per-oracle choice, unachievable, is worth only +0.0102 and
  +0.0083 over a single fixed setting. Every policy competes for about one AUC point in a hundred.

The net penalty does shrink as budget grows — `graph_ga`'s best net runs −0.047 (B=250) to −0.0019
(B=2,000) at the cheapest probe, since a fixed probe amortises over a longer run. We do not
extrapolate past the grid, and the grid stops at 2,000 against PMO's cap of 10,000. That is the one
direction in which this answer could change.

We declared `CONTROLLER-NEGATIVE` in advance and the result was `CONTROLLER-FREE-POSITIVE`. **The
prediction missed**, and we report the miss rather than rounding toward it.

## 5d The Probe-Payoff Inequality

§5c measured one controller on one grid. The obvious objection is that a better controller, or a
bigger budget, would change the answer. This section derives the condition under which **no**
controller can change it, and §5e tests that condition against a budget ladder run to PMO's
official 10,000 oracle calls.

### 5d.1 The decomposition

Fix a budget `B`. A *selector* is any procedure that spends `p` oracle calls on a probe, reads
something off it, chooses a setting, and optimizes with the remaining `B − p`. The probe is paid in
the **same currency** the method is scored in. This is what separates the molecular-optimization
setting from per-instance algorithm selection in continuous black-box optimization, where feature
cost is usually wall-clock and the evaluation budget is untouched. (It is not unprecedented:
[2605.04954] deducts feature cost from the same budget and finds selection survives a probe worth
25% of it — the opposite sign to our §5c, which is itself a finding.)

Write `A_fix(B)` for the expected score of the best single fixed setting and `A_sel(B)` for the
selector's, both at optimization budget `B`. Then, identically,

> `Net(B,p) = A_sel(B−p) − A_fix(B) = G(B−p) − D(B,p)`

where `G(B′) = A_sel(B′) − A_fix(B′)` is the **gross gain** at the budget actually available for
optimization, and

> `D(B,p) = A_fix(B) − A_fix(B−p) ≥ 0`

is the **displacement cost**: the score given up by handing `p` calls to the probe instead of the
optimizer. So a selector pays if and only if `G(B−p) > D(B,p)`.

### 5d.2 The condition that binds every selector

Let `G*(B)` be the **hindsight ceiling** — the gain from choosing the best setting *per oracle*
knowing the answer in advance. Every selector obeys `G ≤ G*`, since no rule beats knowing. Hence:

> **(PPI)** If `G*(B−p) ≤ D(B,p)`, then no selector whatsoever can pay at `(B,p)` — however it is
> built, whatever features it reads, however much data it is trained on.

The content is in what the two sides require. `D` is a property of the **budget curve of one fixed
setting**. `G*` is read off the **same factorial sweep** with hindsight. Neither needs a selector to
exist. A direction can therefore be ruled out at the cost of a ladder sweep, *before* anyone builds
a model — which is the opposite of the field's usual order of operations.

The inequality is **necessary, not sufficient**. `G* > D` does not promise a win; it says only that
the ceiling leaves room for one.

### 5d.3 Why a larger budget need not help

Suppose the budget curve is logarithmic, `A(B) = α + β·ln B`. Then `D(B,p) = β·ln(B/(B−p))`, and the
two natural probe policies behave in opposite ways:

| probe policy | displacement cost | behaviour as `B` grows |
|---|---|---|
| absolute, `p` fixed | `≈ β·p/B` | **falls**, as `1/B` |
| proportional, `p = ρB` | `β·ln(1/(1−ρ))` | **constant at every budget** |

Characterising a landscape requires a fixed *fraction* of a run, not a fixed number of calls, since
what a probe can resolve scales with how far the optimizer has travelled. Under log growth, then,
the standard hope — *"it will pay off at the real budget"* — is **false by construction**. Scaling
`B` leaves the proportional probe's price exactly where it was. The only escape is for `G*` to widen
with budget, and §5e measures whether it does.

Note also that `β` cancels: dividing through, a proportional probe can pay only if the ceiling,
expressed in units of the curve's own log-slope, exceeds `ln(1/(1−ρ))`.

This also explains, rather than explains away, the one loose end in §5c: `graph_ga`'s net penalty
did shrink from −0.047 at `B`=250 to −0.0019 at `B`=2,000. That grid held the probe at a **fixed
number of calls**, which is precisely the case the table above says decays as `β·p/B`. It is the
absolute-probe row, not evidence that selection becomes viable.

### 5d.4 The resolution floor

The same apparatus gives the benchmark-design result. With `n` oracles, `m` seeds, and the oracle as
the unit of analysis, the variance of a paired contrast is `(σ²_O + σ²_S/m)/n`, so

> `MDD(n,m) = (z_{1−α/2} + z_{1−γ})·√((σ²_O + σ²_S/m)/n)`,  and  `MDD_floor(n) = (z_{1−α/2} + z_{1−γ})·σ_O/√n`

the second being the `m → ∞` limit. **No number of seeds detects a difference below
`MDD_floor(n)`**; seeds buy down only the `σ²_S/m` term. A fixed-budget benchmark's resolution is
set by how many *tasks* it carries, not how many times each is repeated — so the standard response
to a noisy benchmark result, *run more seeds*, cannot work below the floor. Inverting gives the
oracle count a claimed gap would need: `n_required(δ) = ((z+z)·σ_O/δ)²`.

This turns §6's empirical observation into a design rule, and it is why the abandoned
seed-scaling study of §6 could not have succeeded even if it had been run.

Variance decomposition for ML benchmarks is not new — Bouthillier et al. is the direct prior art,
and minimum-detectable-effect reasoning is standard. What is new here is the instantiation: the
floor of a *fixed-oracle-budget* benchmark, and its consequence for the seeds-versus-tasks choice
that every such benchmark makes implicitly.

## 5e The budget ladder, and what it did to the theory

§5d derived a condition and predicted its own test would pass. The test was pre-registered
(`Ladder/preregistration_ladder.json`, `sha256 5d915ce6f39bd20b…`, committed before any run
existed) and it **failed**. The verdict is `THEORY-FAILS`, it is reported here as such, and the
derivation in §5d stays with its refutation attached, exactly as the frozen rule requires.

### 5e.1 What was run

Two sweeps, `graph_ga` and `mol_ga`, each 9 oracles × 3 settings × 5 seeds, every run taken once to
10,000 oracle calls, with the six ladder budgets `{250, 500, 1000, 2000, 5000, 10000}` recomputed
from the recorded call buffer. **270 records, 270 ok, 0 errors, 144.0 CPU-hours** (90.0 for
`graph_ga`, 54.0 for `mol_ga`). The truncation licence is load-bearing and is tested:
`tests/test_ladder.py` asserts that AUC-top-10 read off a truncated buffer equals AUC-top-10 from a
run that really stopped at that budget, to `1e-10`, at five budgets and three values of `top_n`.
Without it the study costs six times as much.

Three of the five backbones named in the proposal are absent. `reinvent` was running when this was
written and `augmented_memory` is queued behind it (≈7 h each, unattended); `genetic_gfn` needs a
GPU and was declared NOT RUN before any result existed. Every criterion below is evaluated on the
backbones that ran, and the absences are reported as absences, never averaged away. **Two
backbones, both of them genetic algorithms, is the main limitation of this section**: the two
language-model backbones are exactly the ones that would test whether what follows is a property of
budgets or a property of GAs.

### 5e.2 C_RES: the rank flip replicates, and 1,000 calls resolves nothing on either backbone

`graph_ga`:

| contrast | B=250 | B=500 | B=1000 | B=2000 | B=5000 | B=10000 |
|---|---:|---:|---:|---:|---:|---:|
| low − mid | **+0.00059** | +0.00029 | −0.00052 | −0.00170 | −0.02167 | **−0.06661** |
| low − high | −0.00121 | −0.00295 | −0.00361 | −0.00399 | −0.02395 | **−0.09838** |
| mid − high | −0.00180 | −0.00324 | −0.00308 | −0.00229 | −0.00228 | −0.03177 |
| **any contrast resolved** | no | **yes** | no | no | **yes** | **yes** |

`mol_ga`:

| contrast | B=250 | B=500 | B=1000 | B=2000 | B=5000 | B=10000 |
|---|---:|---:|---:|---:|---:|---:|
| low − mid | 0 | 0 | **+0.00093** | +0.0000044 | −0.00213 | **−0.01314** |
| low − high | 0 | 0 | −0.00084 | −0.00254 | −0.00887 | **−0.02433** |
| mid − high | 0 | 0 | −0.00178 | −0.00254 | −0.00674 | −0.01119 |
| **any contrast resolved** | — | — | no | no | no | **yes** |

The zeros in `mol_ga`'s first two columns are exact, not rounded, and §5e.7 explains why; those six
contrasts are degenerate and are excluded from every statistic below rather than scored as nulls.

**The sign of `low − mid` flips on both backbones.** On `graph_ga`, `explore_low` is marginally the
*better* setting at 250 calls (+0.00059) and decisively the *worse* one at 10,000 (−0.06661), with
the crossing between 500 and 1,000. On `mol_ga` the same contrast is positive at 1,000 (+0.00093)
and negative at 10,000 (−0.01314), and its crossing is later: at `B=2000` the mean is `+0.0000044`,
which places the zero essentially at that budget. So the flip replicates, and **the budget at which
it happens is a property of the backbone, not a constant.** This is a rank flip — the phenomenon the
project set out to find — but with respect to **budget**, not landscape. The proposal looked for it
in the wrong variable.

**Neither backbone resolves anything at 1,000 oracle calls, the budget every prior study in this
project used, and the budget most of the field reports.** `graph_ga` resolves at 500, fails at 1,000
and 2,000, and resolves again at 5,000 and 10,000; `mol_ga` resolves only at 10,000. Resolution is
therefore not monotone in budget on `graph_ga`, and on `mol_ga` the whole lower ladder is unresolved.
The failure at 1,000–2,000 is not noise: it is where `low − mid` passes through zero on both
backbones, so the contrast is genuinely near-null there. The frozen rule anticipated this and
required it be reported plainly: a resolving budget `B* ≤ 10,000` means the earlier nulls were *in
part* a budget artefact, and that weakens the measurement claim those studies support.

Three qualifications keep this from being oversold.

First, `graph_ga`'s resolution at `B=500` is statistical, not practical: the effect it resolves is
`0.003` AUC, three tenths of one percent, which no one would act on. The resolution at 10,000 is a
`0.098` AUC gap, 30× larger, and that one is real.

Second, the bootstrap CI and the power-based floor disagree, and the floor is stricter everywhere.
At 10,000 on `graph_ga`, `low−high` (0.09838) and `low−mid` (0.06661) exceed their MDDs (0.07628,
0.04446), but `mid−high` (0.03177) does **not** clear its MDD of 0.03692 despite a CI excluding
zero. On `mol_ga` *nothing* clears the floor at any budget: its two CI-resolved contrasts at 10,000,
−0.01314 and −0.02433, sit below MDDs of 0.01676 and 0.02743. Across the ladder only **2 of the 30
non-degenerate contrasts** clear the design MDD, and both are `graph_ga` at 10,000. The honest
summary is that this study is adequately powered for the single largest gap and underpowered for
everything else.

Third, both backbones here are genetic algorithms. The flip may be a GA phenomenon rather than a
budget phenomenon, and `reinvent` is the test that would tell them apart.

### 5e.3 C_SHAPE: the budget curve is logarithmic on both backbones

AICc over `{log, power, saturating}` selects **log** at every budget on both backbones — twelve
model selections, twelve times the same family — and

> `graph_ga:  A(B) = −0.04872 + 0.06759·ln B`
> `mol_ga:    A(B) = −0.15355 + 0.08293·ln B`

fitting measured means `{0.3257, 0.3742, 0.4172, 0.4597, 0.5239, 0.5792}` and `{0.3122, 0.3459,
0.4172, 0.4887, 0.5587, 0.6025}` respectively. The two curves cross at 1,000 calls almost exactly
(0.41719 against 0.41721), which is a coincidence of this oracle set and is reported only so that it
is not mistaken for a result. `mol_ga` starts lower and climbs faster: `β = 0.08293` against
`0.06759`, consistent with a backbone that spends its first 500 calls not searching at all (§5e.7).

The single best fixed setting is `explore_high` at every budget on `graph_ga`, and at every budget
from 1,000 up on `mol_ga`; below that `mol_ga`'s three settings are identical, so the reported
"best" there is an arbitrary tie-break and not a change of regime. The §5d displacement cost is
therefore computed against a stable bar wherever the bar is defined at all.

**This is the one prediction of §5d that the data confirmed, and it now has a replication.** It is
what makes the proportional-probe corollary bite: with `β` of this size, a probe of a fixed
*fraction* ρ of the budget costs `β·ln(1/(1−ρ))` — identical at 250 calls and at 10,000.

### 5e.4 C_PAY: the pre-registered bound test was unsatisfiable, and the verdict stands

C_PAY has two parts. The **sign** test passed: agreement 0.8333 against a declared threshold of
0.80. The **bound** test failed with a violation rate of **1.000** against a threshold of 0.05, and
that failure is what produced `THEORY-FAILS`.

The bound test cannot be passed by any data. Its pre-registered wording scores *"the best policy's
net lower confidence bound"* against the predicted margin `G*(B−p) − D(B,p)`, taking the best
policy as the argmax of measured net over the policies in the controller grid. One of those
policies, `oracle_best`, has probe cost **0.000000** — it is handed the answer rather than probing
for it — and it is consequently the argmax in **32 of 32 cells**. Its net therefore *is* the
hindsight ceiling `G*(B)`. The test reduces to asking whether `G*(B) > G*(B−p) − D(B,p)`: the
ceiling against itself minus a strictly positive cost. For any positive ceiling and any positive
displacement it is true. The criterion was unsatisfiable the day it was frozen.

We do not leave this as an argument. `tests/test_payoff2.py` §3 proves it constructively: over
**1,748** randomly drawn `(B, p, G*)` cells with a non-decreasing ceiling, the hindsight policy
violates the bound in **every single one**, and the displacement cost is strictly positive in all
21 in-domain cells of the controller grid (minimum `0.000509`). The pass region was empty at freeze
time, so `THEORY-FAILS` was **guaranteed rather than measured** — which is precisely why it cannot
be read as evidence against the inequality.

This is the same class of defect as the Phase 2 gate (§4), which was also unsatisfiable by
construction and also returned a refusal that was obeyed. That it happened three times, in a project
built around pre-registration, is the most useful methodological finding here; §7.1 proposes the
check that would have caught it and §9.1 treats it as a threat to validity rather than a footnote.

Three further cells were scored with an infinite displacement cost, at `p ≥ B`, where `A(B−p)` is
undefined. Those are a domain violation of the inequality, not evidence about it.

### 5e.5 Study 7: the corrected test holds, and is confirmatory rather than predictive

The five policies in the grid that actually probe — `knn1`, `tree2`, `gini_monotone`,
`cluster_tag`, `bandit_etc` — behave as §5d predicts. Across all 160 of their rows, the maximum net
gain is `+0.003475`, **not one** has a lower confidence bound above zero, and restricted to
admissible selectors the sign agreement rises from 0.8333 to **1.0000**. The 16 disagreeing cells
in C_PAY were all the hindsight policy winning a cell the inequality says no *selector* can win.

Because this correction was identified after seeing the result it would change, it was not applied
to C_PAY. Study 6's verdict stands. Instead the corrected test was frozen as a separate study
(`Ladder/preregistration_payoff2.json`, `sha256 2e3e491dfc4c56f6…`, committed before it was run),
with the admissible and inadmissible policy lists fixed by name and an operational admissibility
check (`cost > 0` on every row) that refuses if the lists and the grid disagree. Its verdict is
`PAYOFF-BOUND-HOLDS`: **0 of 13** in-domain cells violate the bound.

**That rule declares its own weakness in writing, and this paper repeats it.** The measured side of
the comparison had already been seen when the rule was frozen, so C_PAY2 is **confirmatory, not a
blind prediction**, and a pass carries correspondingly little evidential weight. The genuinely
predictive test is `C_PAY2_PROSPECTIVE`, which covers `reinvent` — whose ladder curve, and hence
whose predicted margins, did not exist at freeze time. It is reported as **NOT EVALUATED** and will
stay that way until `reinvent`'s sweep runs. The inequality's status is therefore: *refuted on its
own pre-registered terms, not refuted under a correction written down after the fact, and not yet
tested prospectively at all.*

### 5e.6 C_SCALE: the ceiling does not fall, and on one backbone it significantly rises

H4 declared the hindsight ceiling `G*(B)` non-increasing in budget. It is not, on either backbone,
and `mol_ga` contradicts it significantly.

| backbone | `G*` at 250 | `G*` at 10,000 | slope per log-budget | bootstrap CI | excludes 0 |
|---|---:|---:|---:|---|:--:|
| `graph_ga` | 0.000309 | 0.002650 | +0.000618 | `[−0.000125, +0.001586]` | no |
| `mol_ga` | **0.000000** | 0.003680 | **+0.001518** | `[+0.000246, +0.003171]` | **yes** |

On `graph_ga` the direction is contradicted but the rise is not significant. On `mol_ga` it is: the
interval excludes zero, so the ceiling demonstrably grows with budget. C_SCALE fails on both.

`mol_ga`'s ceiling is **exactly 0.000000** at 250 and 500 calls. That is not a small measurement —
it is the arithmetic consequence of §5e.7: when the three settings produce identical molecules,
the best per-oracle setting choice cannot beat the single best fixed setting by any margin at all.
At those budgets the Probe-Payoff Inequality's premise `G*(B−p) ≤ D(B,p)` holds **by construction
and with no statistics**, because the left side is zero and displacement is strictly positive. It is
the only part of this project where the inequality is satisfied provably rather than measurably, and
it is satisfied for a reason that makes it uninteresting: there was nothing to win.

A significantly rising ceiling also removes the sharpest form of the §5d argument. If `G*` had
fallen while proportional displacement stayed flat, budget-charged selection would become strictly
harder with scale. On these data it rises, so the correct statement is weaker and more awkward for
the theory: **a larger budget does not make a proportional probe cheaper, but it does enlarge the
prize.** Whether the prize outgrows the probe is exactly what C_PAY2_PROSPECTIVE will decide, and it
has not been evaluated.

### 5e.7 A second resolution floor, from initialization rather than from noise

§5d.4 derived a floor set by *noise*: below `MDD(n,m)` a difference cannot be distinguished from
sampling variation. `mol_ga` exposes a second floor, set by *initialization*, which is harder and
needs no statistics at all.

`mol_ga` draws a **starting population of 500 molecules** and scores it before any crossover or
mutation occurs. Its one exploration knob, `crossover_mut_rate`, acts only on offspring. So for the
first 500 oracle calls the three settings are not similar — they are the same run. We verified this
at the record level rather than inferring it from the configuration: for a fixed oracle and seed,
the call buffers of `explore_low`, `explore_mid` and `explore_high` contain **identical SMILES in
identical order through index 499, and first differ at index 500**. `graph_ga`, whose population is
100, first differs at index **112**.

The consequence is a floor that can be computed from a config file before anything runs:

> **A benchmark at budget `B` cannot distinguish settings of a backbone whose initialization
> consumes `B₀` oracle calls when `B ≤ B₀`, and it measures only `B − B₀` calls of search when
> `B > B₀`.**

At PMO's standard 10,000 this costs `mol_ga` 5% of its budget and is a rounding error. **At the
1,000 calls that this project's own earlier phases used, and that a large part of the field
reports, it costs `mol_ga` half.** A result reported as "1,000 oracle calls" is, for that backbone,
500 calls of search preceded by 500 calls of library scoring, and the two are not interchangeable.
For `graph_ga` the same correction is 10% at 1,000 calls and negligible at 10,000.

This is not a defect of either optimizer; both initializations are the ones their authors specify,
and `mol_ga`'s 500 is the value the Genetic-GFN authors report selecting for PMO. It is a defect of
comparing optimizers at a budget nobody checked against their initialization sizes. It also means
the "dead zone" of §5e.2 has two separate causes stacked at the same place — a near-null effect and
an unspent search budget — and that a study reporting a null at 1,000 calls cannot tell them apart.

**What is and is not new here.** The arithmetic is not ours, and the claim must be stated against
the prior work rather than over it. That an initializer and a search draw from one shared pool of
function evaluations, so that spending on the first reduces the second, is established in
evolutionary computation. That the initial population is consequential for molecular optimization
under a fixed budget, and that PMO-era work has overlooked it, is stated explicitly in the MOLLM /
ExLLM line of work, which varies the *content* of the start (top-100, bottom-100, random ZINC-250K)
and notes that several standard baselines do not permit their initial population to be set at all.
That pre-search oracle spend distorts a reported budget is already flagged: EW-SFT excludes its
250k×23 prescreening evaluations from the reported budget, and Graph-GRPO reports a cold-start
setting separately for the same reason. **Anyone claiming to have discovered that initialization
matters would be wrong.**

What we have not found stated is the *identifiability* consequence. Those results treat
initialization as an efficiency cost and a confound. The observation here is that below `B₀` it is
neither: the settings do not perform similarly, they perform *identically*, so a comparison at that
budget carries **zero** information about them rather than noisy information — and no number of
seeds, oracles or corrections can recover signal that was never generated. Nor have we found anyone
checking reported budgets against backbone initialization sizes, which is the step that makes this
bite: `mol_ga` starts with 500, and a large part of this literature — including this project's own
earlier phases — reports at 1,000. `docs/NOVELTY_CHECK.md` §6.5 records this assessment and its
sources.

We report this as an unanticipated finding and not as a pre-registered one: no criterion covers it,
nothing was adjusted to accommodate it, and it was found because the analysis refused to compute an
MDD for a zero-variance contrast instead of returning one.

### 5e.8 An unanticipated result: settings are not equal-cost in compute

Nothing in the rule predicted this either, and it was found while scheduling the sweep. At a
*fixed* 10,000 oracle calls, the settings cost radically different amounts of wall-clock — and the
two backbones are blind to the benchmark's accounting in different ways:

| backbone | setting | median per run | mean | median yield rate | median proposals |
|---|---|---:|---:|---:|---:|
| `graph_ga` | `explore_high` | 347 s | 873 s | 0.2577 | 38,800 |
| `graph_ga` | `explore_mid` | 1,249 s | 2,401 s | 0.0965 | 103,600 |
| `graph_ga` | `explore_low` | **3,562 s** | 3,926 s | **0.0162** | **600,396** |
| `mol_ga` | `explore_high` | 734 s | 1,121 s | 0.0128 | 781,719 |
| `mol_ga` | `explore_mid` | 967 s | 1,413 s | 0.0105 | 952,187 |
| `mol_ga` | `explore_low` | 1,111 s | 1,788 s | 0.0076 | 1,323,761 |

On `graph_ga`, `explore_low` costs **10.26× the median wall-clock** of `explore_high` to spend the
same oracle budget, because at a yield rate of 0.0162 it must generate roughly 600,000 proposals to
buy 10,000 newly-scored molecules: a converged population re-proposes what it has already scored.
On `mol_ga` the spread across settings is only **1.51×**, but the *level* is far worse — every
setting generates between 780,000 and 1.3 million proposals for the same 10,000 charged calls, so
it pays 78–132 uncounted proposals per counted call regardless of how it is configured.
`yield_rate` is a pre-registered secondary metric, so both enter the record without any rule change.

The implication is for benchmark design, not for the optimizers. PMO charges oracle calls and
nothing else, on the reasonable premise that the oracle dominates cost. `graph_ga`'s settings differ
by an order of magnitude in the cost the metric does **not** charge, and the cheapest setting is
also the best one — so the benchmark's accounting flatters `explore_high` twice while reporting only
one of the two advantages. `mol_ga` instead pays a uniformly large uncounted cost, which the metric
is equally blind to but which does not distort the comparison *between its own settings*. A
benchmark whose budget is denominated in a single resource is blind to substitution into the
resources it does not count, and whether that blindness biases a comparison or merely hides a cost
depends on the backbone.

### 5e.9 What this section changes

Three of the four declared predictions missed. The contrasts resolved where the rule said they would
not; the ceiling rose where the rule said it would not, significantly on `mol_ga`; and the bound
test failed — though for a reason that says nothing about the inequality, since its pass region was
empty before any data existed (§5e.4). Only the logarithmic curve shape was predicted correctly, and
that one now has a replication: twelve AICc model selections across two backbones, twelve times
`log`.

What survives as positive contribution is narrower than §5d hoped and firmer than one sweep could
have established:

1. **A measured budget-curve shape for AUC-top-10**, `A(B) = α + β·ln B`, replicated on two
   backbones, which no source we found reports — and the resolution floor of §5d.4 that it implies.
2. **A budget-dependent rank flip**, replicated, with a crossing point that moves with the backbone.
   The ordering of an optimizer's own hyperparameters is not a fact about the optimizer; it is a fact
   about the optimizer *at a budget*.
3. **Two independent reasons a comparison at 1,000 oracle calls can be empty**: a near-null effect
   (§5e.2) and an initialization that has consumed half the budget (§5e.7). A study reporting a null
   there cannot distinguish them, and this project's own earlier phases are among those studies.
4. **A methodological finding with three instances**: a pre-registered criterion can be
   unsatisfiable at freeze time, and enforcement will then report a guaranteed verdict as a measured
   one (§5e.4, §7.1).

The Probe-Payoff Inequality itself is not established. Its pre-registered test was unsatisfiable;
its corrected form is unrefuted but confirmatory; and its one genuinely prospective test,
C_PAY2_PROSPECTIVE, is still **NOT EVALUATED** and will stay so until `reinvent`'s ladder sweep
completes. Claiming more than that would be exactly the overstatement this project exists to avoid.

## 6 Why adding seeds cannot help

The natural response is more seeds. It does not work, and the reason is measurable.

Decomposing the per-oracle contrast: for `auc_top10` the standard deviation across the nine oracles
is **0.97**, against **0.37** of pure seed noise at fifteen seeds — roughly 86% of the variance is
between-oracle heterogeneity, which the shared-oracle bootstrap correctly carries and which **no
seed count reduces**. Projecting, raising 15 seeds to 78 narrows the standard error of the
nine-oracle mean by about **6%**, for roughly 4,914 runs and 44 cluster-hours.

We established this by designing that study and then **abandoning it at review**, before any run and
before its pre-registration was frozen. The review also found the design's resolution floor
mis-specified in two independent ways: it omitted the between-oracle term above, and it applied a
critical value derived for a named pairwise difference to a max-minus-min range over three arms,
giving a simulated **false-positive rate of 22.5% where it implied 5%** — identically at 15 and 78
seeds, hence structural. The two errors push in opposite directions and do not cancel.

![Between-oracle standard deviation against seed noise, per metric](../figures_final/fig2_variance_decomposition.png)

**Figure 2.** Between-oracle heterogeneity against pure seed noise. For `auc_top10` the former is
2.7× the latter, and only the latter falls with more seeds.

**The only lever that narrows these intervals is more oracles.** PMO offers 23; these studies used
nine. The other candidate levers have now been tested and do not work: seeds cannot touch the
between-oracle term, and Study 5 varied the oracle **budget** eightfold (250 → 2,000) and the probe
length eightfold (75 → 600) without the null breaking anywhere in the grid.

## 7 Enforcement, not intention

Three mechanisms fired during this work, each catching something a human reviewer might not:

1. **The digest check** returned `REFUSED` in Study 3 rather than a verdict, when a gate could not
   be satisfied.
2. **A stop condition** halted Study 4 before an 810-run sweep whose effect was below its own
   resolution limit. We are careful here: that study's pre-registration was never frozen, so the
   threshold was honoured by the author rather than enforced by the mechanism. It belongs in the
   column headed *discipline*, and we separate it from items 1 and 3.
3. **A design review** killed the 4,914-run follow-up before its rule was frozen.

We also report, rather than quietly fix, four defects the process surfaced in our own work: three
criteria that could not pass by construction, a degenerate metric whose apparent effect came from a
single oracle, and a retracted novelty claim that had been computed over a denominator of one.

This is the paper's most transferable claim. Pre-registration proposed as a norm relies on the
author's discipline at exactly the moment discipline is hardest. Pre-registration **enforced in
code** does not.

### 7.1 What enforcement does not do: the satisfiability gap

Three times in this project a criterion was frozen, committed, digest-checked — and could not be
passed by any data. Study 2's Criterion A, Study 3's overlap gate, and Study 6's C_PAY bound test
(§5e.4). The machinery behaved correctly every time: it refused, or it returned the failing verdict,
and we obeyed. But *correct refusal is not the same as a usable test*, and all three were caught
only when real data arrived — after 405, 405 and 135 runs respectively.

The failure mode is specific and, we think, general to pre-registration. Freezing a rule removes the
author's freedom to move it **after** seeing data. It does nothing about an error made **before**:
a criterion whose pass region is empty is frozen just as firmly as a good one, and the digest will
certify it faithfully. Study 6's case is the clearest. Its bound test compared the hindsight ceiling
`G*` against `G*(B−p) − D(B,p)` because a zero-cost hindsight policy was eligible to be scored as
the "best policy" — so the test asked whether a quantity exceeds itself minus a positive number. No
experiment could have said otherwise.

We therefore propose that a pre-registration carry a **satisfiability check**, performed and recorded
*before* freezing, consisting of three steps that cost minutes against the hours the criterion
gates:

1. **Exhibit a passing dataset.** Construct, synthetically, data on which every criterion passes. A
   criterion for which no such dataset can be written down is unsatisfiable, and this is a
   constructive proof rather than an argument. Study 6's rehearsal did this for the *pipeline* but
   not for the *criteria*, which is exactly the gap.
2. **Exhibit a failing dataset.** The converse protects against the opposite defect — a criterion
   that cannot fail is equally uninformative, and we did not check for it either.
3. **Enumerate what is eligible.** Every criterion that selects an extremum ("the best policy", "the
   largest contrast") must name the set it selects over, by name, in the frozen rule. All three of
   our defects involved an eligibility set that was left implicit and turned out to contain
   something that trivially won or trivially lost.

Study 7 is the first rule in this project written this way, and `tests/test_payoff2.py` is the check
itself rather than a description of one. Its five sections exhibit a dataset on which C_PAY2 passes
(§1), a dataset on which C_PAY2 fails (§2, so the criterion is falsifiable — a property Study 6
never verified for C_PAY), the constructive proof that Study 6's bound test could not be passed
(§3), the agreement of the frozen eligibility lists with the operational test on the real grid (§4),
and the exclusion rather than mis-scoring of out-of-domain cells (§5). Twenty-two assertions, all
passing, and three of the five sections exist only because §7.1 says they should.

We offer this as the practical lesson, and note that we arrived at it by making the mistake three
times rather than by foresight.

## 8 An upstream oracle change that moves only what the metric reads

Three of our oracles were altered by TDC PR #171 (merged 2022-08-26), which added explicit hydrogens
before the isomer formula comparison and preserved the prior behaviour under separate names. PMO's
published numbers predate the fix; our runs postdate it.

Scoring 2,000 ZINC molecules with both versions: aggregate Spearman correlation is 0.99 and 0.97 for
the two oracles that carried Study 1's flip — reassuring, and misleading. Restricted to the **top
ten molecules AUC-top-10 actually integrates**, the versions differ on 100% of molecules, with mean
absolute difference 0.46 and 0.59 and Spearman **0.19 and 0.21**. The aggregate is dominated by the
~96% of ZINC that scores near zero on these oracles and is rank-stable among itself.

![Pre- and post-PR-171 agreement, aggregate against top-ten](../figures_final/fig3_pr171_divergence.png)

**Figure 3.** The same two oracles, scored both ways. Aggregate rank agreement is near-perfect;
agreement over the top ten molecules the metric integrates is not.

All within-study comparisons used the same post-fix oracles and are unaffected. Comparability with
the published benchmark, for these oracles, is not. And **Study 1's flip was observed on exactly
this oracle pair**, so it must be reported as specific to the post-fix definitions; whether it
survives the pre-fix ones is untested.

## 9 Threats to validity

1. **Three criteria were unsatisfiable by construction** (Study 2's Criterion A, Study 3's overlap
   gate, Study 6's C_PAY bound test — §5e.4). Part of the null is a design artefact. Criterion B's
   failure is not, and we separate them. That this recurred three times, in a project whose whole
   method is pre-registration, is the single most important methodological lesson here: freezing a
   criterion prevents drift but does nothing to establish that the criterion *can* be satisfied.
   A pre-registration needs a satisfiability check before it is frozen, not after; §7.1 sets out
   the one we now propose. None of the three was caught by review; all three were caught only when
   real data arrived, after 405, 405 and 135 runs respectively.
2. **§5 is post hoc.** Statistic and exclusions chosen after seeing the data.
3. **Wide intervals.** Fifteen seeds; half-widths 0.52–0.73 z. A CI containing zero is not evidence
   of no difference.
4. **Oracle reuse.** No held-out oracle set exists in PMO.
5. **One exploration setting** in §5–6.
6. **Three oracles differ from the published benchmark's** (§8).
7. **Runs are not individually reproducible.** All studies ran twelve concurrent optimizations in
   one interpreter with process-global seeding. Distributions are valid and every bootstrap over
   seeds is sound; a single run's recorded value is not recoverable.
8. **AUC-top-10 is not a mean reward.** The integral ramps in from zero; a constant-0.42 run scores
   0.4179.
9. **Environment fragility.** One dependency version silently zeroes two bioactivity oracles; a
   tripwire is required.
10. **Study 4's pre-registration was never frozen** (§4). Its stop condition is author discipline,
    not enforcement.
11. **Study 5's docking oracle was not run.** §7.4 names a held-out docking-style oracle; it is
    absent from the grid and its own report declares it NOT RUN. The sensitivity result is bounded
    by the oracle families actually swept.
12. **Four of Study 5's fourteen pre-registered diagnostic features cannot be computed**
    (`q50_gap`, `q75_gap`, `q90_gap`, `q99_gap`), because the probe does not return the raw reward
    vector the quantile features need. They are reported as degenerate at every probe length rather
    than dropped, so the BH family is over nine features, not thirteen. This is a defect in the
    probe, not a property of the landscapes.
13. **Study 5's budget axis spans 250–2,000 calls.** PMO's own cap is 10,000, and the
    `NULL-ROBUST` verdict is bounded by its grid. §5e now covers 250–10,000 for two backbones, and
    finds the decade above Study 5's grid is where the contrasts become resolvable — so Study 5's
    null should be read as bounded by budget, not as a statement about the benchmark at its own cap.
14. **Study 5's internal rule digest is not reproducible** from this repository: the code defining
    its rule is absent, so the rule text cannot be checked against its own `_sha256`. The rule
    file and all 15 data artefacts do match the hashes in the report's inventory.
15. **§5c is exploratory and was not blind.** Its rule was frozen and committed before any of its
    results existed, which prevents drift afterwards, but the author had already seen Study 5 when
    writing it. It reaches its own verdict and bears on nothing in the chain.
16. **§5c rests on eight oracles evaluated offline.** The map is fit on seven and tested on one,
    eight times; with n = 8 a single oracle moves the intervals. Its probe cost is Study 5's model
    reused, interpolated off the measured grid and flagged where so.
17. **§5e is two backbones, and both are genetic algorithms.** `graph_ga` and `mol_ga`. The
    proposal named five; `reinvent` was running at writing and `augmented_memory` is queued behind
    it, and `genetic_gfn` needs a GPU and was declared NOT RUN before any result existed. The
    replication across `graph_ga` and `mol_ga` rules out a single-run artefact, but **not** the
    possibility that the budget-dependent rank flip of §5e.2 is a property of population-based
    search rather than of the benchmark. `reinvent` and `augmented_memory` are language-model
    backbones with no population to converge, and they are the two that would separate those
    readings. Until one lands, every claim in §5e should be read as "on genetic algorithms".
18. **§5e's resolution result is underpowered for all but one contrast.** Only 2 of the 30
    non-degenerate ladder
    contrasts clear their design MDD. The bootstrap CI and the power-based floor disagree at
    `B=10,000` on `mid−high`, where the CI excludes zero but the effect sits below the MDD. We
    report both and treat the floor as authoritative.
19. **Study 7 is confirmatory, not blind.** Its rule was frozen and committed before it ran, but
    after the author had seen the measured side of the comparison it scores, including that no
    admissible selector in the grid has a net lower bound above zero. The rule says so in its own
    `blindness_declaration` and the analysis stamps `CONFIRMATORY` on every report of C_PAY2. The
    prospective criterion `C_PAY2_PROSPECTIVE` is the real test and is **NOT EVALUATED**.
20. **The controller grid underlying C_PAY and C_PAY2 covers two backbones at four budgets**
    (250–2,000), and only `graph_ga` has a ladder curve to predict with. Thirteen in-domain cells
    is a small test, and three further cells were out of the inequality's domain at `p ≥ B`.
21. **The root `preregistration.json` was committed late.** Phase 0's frozen rule recomputes to its
    stored digest, so its bytes are intact, but it entered version control long after Phase 0's
    sweeps ran. Its pre-registration therefore rests on author discipline for the interval before
    that commit, like Study 4's.
22. **The initialization floor of §5e.7 is a post-hoc finding, and its generality is unverified.**
    No frozen criterion covers it; it surfaced because `analyze_ladder.py` refused to compute an MDD
    for a zero-variance contrast instead of returning one. The mechanism is verified at the record
    level for both backbones that ran — identical SMILES through index 499 on `mol_ga`, first
    divergence at index 112 on `graph_ga` — so it is not an inference from the configuration files.
    But both are population-based. The two language-model backbones have no starting population in
    this sense, and whether an analogous pre-search phase (prior sampling, warm-up steps) consumes
    oracle calls the same way is **not** established here. The general claim is therefore stated as
    a property of initialization cost `B₀`, and only measured where `B₀` is a population size.

## 10 Conclusion

We tested a widely held assumption directly and did not find it. More usefully, we found that the
instrument the field uses to rank methods does not discriminate between them at the budget the field
uses, while a metric it does not rank by discriminates clearly — and that the limiting uncertainty
lives between tasks, where the usual remedy of more random seeds cannot reach.

We then built the controller the premise was meant to justify and measured it. It works, by about
one AUC point in a hundred, and the probe that feeds it costs ten times that. A negative result
about an idea nobody built is weak; a measured price on an idea that does work is not. The policy
that did best used no landscape features at all — it tried the settings on the task in front of it.

The practical recommendations are narrow and concrete. Report intervals, not ranks. Expect
between-task heterogeneity to dominate, and spend on tasks rather than seeds. Pin oracle versions
and state them. **Before choosing a budget, check it against every backbone's initialization cost:
one of the two we ran spends 500 of its first 1,000 oracle calls scoring a library, and below that
budget its exploration settings are not merely indistinguishable but identical** — a check that
costs a glance at a config file and that we did not think to make until the data forced it. If you
want to adapt exploration, adapt it online from the run rather than paying a separate budget to
characterise the landscape first. And where a result must be trusted, make the pre-registration
refuse, rather than asking the author to.

---

### Provenance

Every number above is reproduced from committed artefacts. §5–§6 are reproduced by
`MOSAIC_final_analysis.ipynb`. Study 4's pilot numbers are read from `Phase 3/phase3_pilot.json`
and Study 5's from `Phase 3/phase3_stress_viability.csv`,
`phase3_stress_failure_diagnostic_misses.csv` and `phase3_stress_failure_winner_instability.csv`,
all of which match the hashes their reports' inventories give. §5c is reproduced by `Controller/run_controller_eval.py` and
`run_controller_grid.py`, which verify the frozen rule's digest and refuse on mismatch; its full
write-up is `Controller/CONTROLLER_RESULTS.md`. The earlier PDF transcription
(`Phase 3/PHASE3_RESULTS-TRANSCRIBED.md`) is retained only as a record; nothing depends on it. Supporting records: `docs/NOVELTY_CHECK.md` (literature
and the PR #171 verification), `BRS/BUILDER_CHECK_FINDINGS.md` (the abandoned study),
`Phase 2/PHASE2_RESOLUTION_REANALYSIS.md` (§5).

### Open before submission

- ~~Retrieve Study 4's run artefacts.~~ Done — all verified against their inventory. The three
  pilot logs are still missing; nothing in the paper depends on them.
- Run the PR #171 comparison on optimizer-produced molecules, not only the ZINC starting pool.
- Regenerate Study 3's PDF from its corrected source.
- ~~Decide study numbering.~~ Resolved: Study 1–4, with the proposal mapping table in §4.
- ~~Cut the abstract.~~ Done — 285 words, and the §8 oracle-change claim moved to the body. It
  grew from 261 when §5e.7's finding was added; trim again if the venue's limit requires it.
- **Finish the ladder's backbones.** `graph_ga` and `mol_ga` are complete (270/270). `reinvent` is
  running and `augmented_memory` is queued behind it (≈7 h each, unattended); `genetic_gfn` needs a
  GPU (`Ladder/remote/`). Both remaining local backbones are language models, which is what threat
  17 turns on. `Ladder/analyze_ladder.py` re-runs automatically as each lands — the completeness
  guard excludes a partial backbone rather than averaging it.
- **Evaluate `C_PAY2_PROSPECTIVE`.** It is the only predictive test of the Probe-Payoff Inequality
  and it needs `reinvent`'s ladder curve. Until then the inequality is refuted on its original terms
  and untested on its corrected ones, and §5e.5 says so.
- **Decide whether the budget-dependent rank flip is the paper's lead.** It is a positive,
  mechanistically explained result (§5e.2, with the yield rates of §5e.8 and the initialization
  floor of §5e.7) in a paper otherwise built from nulls, and it reframes the contribution from "the
  benchmark cannot see" to "the benchmark's resolving power is non-monotone in budget, and the
  field's chosen budget sits in a blind spot." It has now replicated on a second backbone, which is
  what it needed to lead. The remaining objection is threat 17: both backbones are GAs. If
  `reinvent` shows the flip too, this leads the paper; if it does not, the finding is about
  population-based search and must be framed that way.
- ~~Add the satisfiability check to the method.~~ Done — §7.1, with the three-step check and the
  admission that we reached it by making the mistake three times rather than by foresight.
