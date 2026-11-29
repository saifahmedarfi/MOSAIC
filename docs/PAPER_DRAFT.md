# A pre-registered test of landscape-conditional exploration in molecular optimization, and what the benchmark could not see

**DRAFT — 2026-11-29.** Author block and venue deliberately omitted: this repository is public.
Every number traces to `MOSAIC_final_analysis.ipynb` or a committed artefact; §9 is the provenance
table. Nothing here is a number no command produced.

---

## Abstract

Methods for sample-efficient molecular optimization are routinely ranked by the area under the
top-10 curve (AUC-top-10) at a fixed oracle budget, and it is widely assumed that the best
exploration setting depends on the fitness landscape of the task. We tested that assumption
directly, under a decision rule frozen as JSON with a SHA-256 digest and committed before any run
existed, across four studies and 1,026 optimization runs. The assumption did not survive: the
winning-setting flip observed in a pilot did not generalise (`NULL`), and a follow-up asking whether
the null was a measurement artefact returned no verdict because its own gate was unsatisfiable
(`REFUSED`). A third follow-up halted before its sweep when the effect it sought fell below its
resolution limit.

Re-analysing the 405 runs of the second follow-up with signed pairwise contrasts and a
shared-oracle hierarchical bootstrap, we find that **at 1,000 oracle calls AUC-top-10 cannot
separate any pair of three standard optimizers** — all three contrasts ≤0.13 z against 95%
intervals of ±0.5–0.6 z — **while a population-diversity metric separates them decisively**, two of
three contrasts surviving Holm correction across all twelve comparisons. The dominant uncertainty is
between oracles, not between seeds: adding seeds cannot resolve the question, and we show this by
abandoning a designed 4,914-run study at review rather than running it. We also document that three
of the benchmark's oracles were silently changed by an upstream bug fix, in a way that barely
perturbs the bulk of chemical space while almost completely reordering the top ten molecules the
primary metric integrates.

We report these as negative and methodological results. Our strongest claim is not about molecular
optimization but about measurement: the metric the field ranks by does not discriminate at the
budget the field uses, and a pre-registration that *mechanically refuses* a verdict catches this
where good intentions do not.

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

1. A four-study pre-registered falsification of landscape-conditional exploration, with the rule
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

## 4 The four studies

| study | question | verdict | runs |
|---|---|---|---|
| 1 | does the winning setting flip across landscape clusters? | `PARTIAL` | 216/216 |
| 2 | does the flip generalise at 23 oracles? | **`NULL`** | 405/405 |
| 3 | is the null a measurement ceiling? | `REFUSED` | 405/405 |
| 4 | does a second metric break the ceiling? | **no verdict** | 0 |

These are *our* numbers, not the proposal's. The repository directories carry an earlier,
colliding numbering; the mapping, and what each study does and does not satisfy, is this:

| study | repo directory | proposal section | satisfied? |
|---|---|---|---|
| 1 | `Phase 0/` | the pre-registered falsification | yes |
| 2 | `Phase 1/` | §7.2 (23 oracles) | partly — the two additional backbones were never added |
| 3 | `Phase 2/` | — | not in the proposal; metric sensitivity |
| 4 | `Phase 3/` | — | not in the proposal; Pareto-front selection |
| — | — | **§7.3, the controller** | **never built** — it was gated on a `GO` that never came |
| — | — | §7.4 (transfer, docking, sensitivity) | never built |

We state this plainly because §7.3 was the proposal's actual thesis. The verdict chain closed it
off before it could be opened, and nothing below should be read as evidence about a controller.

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
the candidate margin, 0.019 z, fell below the design's 0.14 z resolution limit, so a pre-registered
stop condition fired and an 810-run sweep was never spent.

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
nine.

## 7 Enforcement, not intention

Three mechanisms fired during this work, each catching something a human reviewer might not:

1. **The digest check** returned `REFUSED` in Study 3 rather than a verdict, when a gate could not
   be satisfied.
2. **A pre-registered stop condition** halted Study 4 before an 810-run sweep whose effect was below
   its own resolution limit.
3. **A design review** killed the 4,914-run follow-up before its rule was frozen.

We also report, rather than quietly fix, three defects the process surfaced in our own work: two
criteria that could not pass by construction, a degenerate metric whose apparent effect came from a
single oracle, and a retracted novelty claim that had been computed over a denominator of one.

This is the paper's most transferable claim. Pre-registration proposed as a norm relies on the
author's discipline at exactly the moment discipline is hardest. Pre-registration **enforced in
code** does not.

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

1. **Two criteria were unsatisfiable by construction** (Study 2's Criterion A, Study 3's overlap
   gate). Part of the null is a design artefact. Criterion B's failure is not, and we separate them.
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
10. **Study 4's figures are transcribed** from a generated report whose source artefacts are not in
    the public repository.

## 10 Conclusion

We tested a widely held assumption directly and did not find it. More usefully, we found that the
instrument the field uses to rank methods does not discriminate between them at the budget the field
uses, while a metric it does not rank by discriminates clearly — and that the limiting uncertainty
lives between tasks, where the usual remedy of more random seeds cannot reach.

The practical recommendations are narrow and concrete. Report intervals, not ranks. Expect
between-task heterogeneity to dominate, and spend on tasks rather than seeds. Pin oracle versions
and state them. And where a result must be trusted, make the pre-registration refuse, rather than
asking the author to.

---

### Provenance

Every number above is reproduced by `MOSAIC_final_analysis.ipynb` from committed artefacts, except
Study 4's, which are transcribed from a PDF whose sources are not in the repository
(`Phase 3/PHASE3_RESULTS-TRANSCRIBED.md`). Supporting records: `docs/NOVELTY_CHECK.md` (literature
and the PR #171 verification), `BRS/BUILDER_CHECK_FINDINGS.md` (the abandoned study),
`Phase 2/PHASE2_RESOLUTION_REANALYSIS.md` (§5).

### Open before submission

- Retrieve Study 4's eight run artefacts; until then §4's last row is not independently verifiable.
- Run the PR #171 comparison on optimizer-produced molecules, not only the ZINC starting pool.
- Regenerate Study 3's PDF from its corrected source.
- ~~Decide study numbering.~~ Resolved: Study 1–4, with the proposal mapping table in §4.
