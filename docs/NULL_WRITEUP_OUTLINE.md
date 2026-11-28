# Writing up the null — working outline

**Status:** planning document, 2026-11-28. Not a draft, not a result. Nothing here is
pre-registered and nothing here changes any frozen rule.

**Why this exists.** `Phase 1/phase1_verdict.json`, decided 2026-11-20 18:29:54 on a complete
405/405 sweep, carries this consequence verbatim:

> The flip does not generalise beyond Phase 0's isomer-driven pairs. The premise is dead at this
> budget; write up the null.

That instruction is the outstanding deliverable. Two further phases were built after it; neither
overturned it. This outline is how to execute it.

---

## 1. The claim the paper makes

**One line.** Landscape-conditional exploration — choosing a molecular optimizer's exploration
setting from a cheap up-front read of the fitness landscape — does not produce a measurable
advantage at a 1,000-call oracle budget, and the benchmark's own resolution at that budget is a
substantial part of the reason.

Stated so it can be attacked: the dependence the field has assumed since PMO was tested directly,
under a rule frozen before any result existed, and did not hold.

**Revised after the novelty check (2026-11-28).** Two shifts, both from
[`docs/NOVELTY_CHECK.md`](NOVELTY_CHECK.md):

- **Do not frame the null as a surprise.** ELA-driven per-instance algorithm selection has existed
  in continuous black-box optimization since Mersmann et al. (2011), and its *generalization is
  already contested there*. The honest framing is "the first direct, pre-registered test in
  molecular optimization of a selection paradigm whose generalization is already questioned in the
  field that invented it." This is more defensible and pre-empts the reviewer who knows that
  literature.
- **The lead contribution is the resolution finding plus the methodology**, not the failure of
  landscape selection. "This benchmark cannot resolve the effect at this budget" is the open
  question; hash-*enforced* pre-registration that mechanically refuses a verdict is the part the
  literature proposes but does not implement.

**What the paper is not.** It is not a claim that the dependence does not exist. It is a claim
about what is detectable at this budget, on these oracles, with this apparatus. Keeping those two
apart is the whole credibility of the piece.

## 2. Why it is worth publishing

The field has assumed this dependence since PMO without testing it directly. A pre-registered
negative result on an assumption that nobody has checked is a contribution, and the apparatus here
is unusually well-defended for a null:

- a decision rule frozen as JSON + SHA-256 **before** any run existed, verifiable from commit
  timestamps rather than asserted (Phase 1: prereg commit `858229b` at 14:24:28, first sweep write
  at 14:24:37 — nine seconds later)
- the refusal mechanism **fired and was obeyed** rather than worked around (Phase 2 returned
  `REFUSED`; its descriptive branch was recorded, explicitly *not* adopted)
- two criteria later found unsatisfiable by construction were **disclosed, not quietly dropped**
- a stop condition fired before spending a sweep that could not have resolved anything (Phase 3)

Most negative results cannot show any of that. Lead with it.

## 3. The evidence chain

Four studies. **Rename them in the paper** — see §7, naming hazard.

| | question | outcome | runs |
|---|---|---|---|
| Study 1 (built as Phase 0) | does the winning setting flip across landscape clusters? | `PARTIAL` — flip real, diagnostics miss it | 216 planned, 8 oracles, 4 clusters |
| Study 2 (built as Phase 1) | does the flip generalise at scale? | **`NULL`** | 405/405 ok |
| Study 3 (built as Phase 2) | is the null a measurement ceiling? | `REFUSED`; descriptive branch `BENCHMARK-INSENSITIVE` | 405, 180.4 min |
| Study 4 (built as Phase 3) | does a second metric break the ceiling? | no verdict; effect below resolution floor | 0 (stop fired) |

**The spine of the argument** is Studies 2→3→4, with a sharper endpoint from the 2026-11-29
re-analysis ([`PHASE2_RESOLUTION_REANALYSIS.md`](../Phase%202/PHASE2_RESOLUTION_REANALYSIS.md)):
the effect is absent (2), a second metric lands below the testable floor (4), and on Study 3's own
405 runs **none of the three `auc_top10` contrasts separates any pair of backbones** (all ≤0.13 z
against ±0.5–0.6 z intervals) **while two `diversity` contrasts survive Holm correction** (+1.35 z
and −1.20 z).

That pair of facts is the strongest single sentence the paper has:

> At 1,000 oracle calls the metric the field ranks methods by cannot distinguish them, while a
> population-diversity metric distinguishes them decisively. The methods differ; AUC-top-10 does
> not see it.

It is **exploratory and post hoc** — say so every time it appears — and it partly contradicts Study
3's own recorded descriptive branch ("no metric distinguishes these three backbones"), which used a
different statistic. Report both; do not prefer the newer one for being newer.

Be precise about the strength of that convergence. Study 3's `BENCHMARK-INSENSITIVE` was recorded
and **not adopted** as a verdict; Study 4's pilot was 3 oracles and explicitly "not an estimate of
the effect." Two corroborating signals, neither a verdict. Say so in the text — a reviewer who
finds that nuance before you do will discount the whole paper.

## 4. Proposed structure

1. **Introduction** — the assumed dependence; that it is untested; what a pre-registered test buys.
2. **Related work** — *blocked on the novelty check, §6.*
3. **The pre-registered design** — the rule, the hash, the timestamp ordering, the refusal
   mechanism. This section is the paper's main methodological contribution; give it room.
4. **Study 1 — falsification.** `PARTIAL`. Criterion A's hierarchical bootstrap is deliberately
   biased toward PIVOT (seed-only resampling confirmed 5/40 pure-noise trials; hierarchical 0/40).
5. **Study 2 — confirmation at scale.** `NULL`. Criteria A, B, C fail; D flips. The headline.
6. **Study 3 — is it a ceiling?** `REFUSED`: the Phase 1 overlap gate failed, 0 of 63 cells within
   the 1e-6 tolerance. Reproduction gate passed 9/9. Descriptive branch, clearly labelled.
7. **Study 4 — a second metric.** `delta_P = 0.019` against a floor of 0.14. The stop condition
   firing is the result.
8. **Threats to validity** — §5. Do not bury this.
9. **What would change the answer** — §8.
10. **Conclusion.**

## 5. Threats to validity — disclose all of these

Every item is already documented in the repository. A null paper that hides its design defects
earns a rejection it deserves; one that enumerates them is hard to attack.

**Criteria that could not pass by construction** — the two most serious:

1. **Study 2's Criterion A.** `testable_clusters_in_confirmation_set: 2`,
   `max_possible_confirmed_pairs: 1`, `min_pairs_required: 2`. One possible, two required. Part of
   the `NULL` is therefore a design artefact, not evidence about nature. **Criterion B failed on
   its own terms with the full oracle set, and that failure is informative** — the load-bearing
   claim was genuinely tested. Make that distinction explicitly; it is the difference between an
   honest null and an overclaimed one.
2. **Study 3's overlap gate is permanently unsatisfiable.** It demands agreement to 1e-6 against a
   Phase 1 manifest that was itself produced by a 12-worker threaded run, so the tolerance can
   never be met. Observed divergence 0.0389.

**Measurement and apparatus:**

3. **Individual runs are not reproducible from their seed.** All phases ran 12 concurrent
   optimizations in one interpreter and `set_all_seeds` sets process-global RNGs. Distributional
   results are unaffected — every seed is an honest independent draw and every bootstrap over
   seeds is valid — but a single run's recorded value cannot be recovered. See the two
   `ADDENDUM-2026-11-22-reproducibility.md` files.
4. **AUC-top-10 is not a mean reward.** The PMO integral starts from `prev = 0`, so a constant-0.42
   run scores 0.4179. Never describe absolute AUC values as mean rewards.
5. **`front_coverage` is collinear with `front_size`** — identically `front_size/1000` in all 405
   Study 3 rows. The BH correction was *not* re-run, because re-running it would have been editing
   the rule after seeing the result. State that choice.
6. **A novelty claim was retracted.** Study 3's write-up originally reported 9-of-9 oracles; 8 were
   exact ties excluded from the denominator, making it 1-of-1. Corrected in place. Reporting this
   is a feature, not an embarrassment — but the stale `Phase 2/PHASE2_RESULTS.pdf` still contains
   the retracted version (§6).
7. **`valsartan_smarts` is a dead oracle** — all 27 runs scored exactly 0.0000.
8. **Oracle reuse (L1).** All 9 oracles appeared in every phase. PMO offers no held-out set.
9. **Environment fragility.** `scikit-learn` must be exactly 1.2.2; on ≥1.3 TDC's `drd2`/`jnk3`
   pickles load without raising and return 0.0 for every molecule. `environment.yml` is generated
   from a frozen source, so regenerating it reintroduces the hazard.
10. **Study 4's pilot** — 3 oracles, `exploratory: True`, not an effect estimate.
11. **The isomer oracles are not the published benchmark's** — found 2026-11-28, previously
    undisclosed. PyTDC PR #171 (0.3.7 onward) changed the Isomers, Sitagliptin MPO and Zaleplon
    MPO oracles; PMO's published numbers came from 0.3.6; this project ran **1.1.15**. Study 1's
    flip rested on 2 pairs **both in the isomer cluster**, and Study 2's null is explicitly about
    "isomer-driven pairs". So the one positive signal the project found sits on the oracle family
    that changed. It invalidates nothing — every comparison is within-project — but it bounds
    comparability with PMO and limits how much weight Study 1's flip can carry.
    **VERIFIED AND MEASURED 2026-11-29.** PR #171 merged 2022-08-26; it adds `Chem.AddHs` inside
    `Isomer_scoring.__call__` and keeps the old behaviour as `*_prev`, callable from one modern
    install. Measured on 2000 ZINC-250k molecules (seed 0, PyTDC 1.1.15): aggregate Spearman is a
    reassuring 0.993 / 0.972, but that is an artifact of ~96% of ZINC scoring below 0.2. Over the
    **top-10 molecules AUC-top-10 actually integrates**, the versions differ on 100% of molecules,
    mean |Δ| **0.458** and **0.585**, Spearman **0.185** and **0.211** — and in the 0.2–0.4 stratum
    Spearman is **negative**. Internal comparisons are unaffected; comparability with PMO's
    published isomer numbers is void; Phase 0's flip must be reported as specific to the post-fix
    oracle definitions. Full write-up: [`docs/NOVELTY_CHECK.md`](NOVELTY_CHECK.md) §5.1.

## 6. Open items that gate drafting

1. ~~Step-0 novelty check~~ — **DONE 2026-11-28**, see
   [`docs/NOVELTY_CHECK.md`](NOVELTY_CHECK.md). It changed the framing (§1), demoted Study 4 (§3),
   promoted the methodology to a headline claim (§2), and surfaced a new threat (§5, item 11).
   Related work (§4.2) is now writable. **Its one open action: verify TDC PR #171 directly.**
2. **Pull the eight Study 4 artefacts off the run machine** — listed in
   `Phase 3/PHASE3_RESULTS-TRANSCRIBED.md` §9. Until they are here, Study 4 is unverifiable and
   cannot be cited in a paper.
2b. ~~A budget-ladder experiment (1k→10k)~~ — **designed, reviewed and ABANDONED 2026-11-29, before
   any run; its pre-registration was never frozen.** The builder check found the proposed floor
   mis-specified (22.5% false-positive rate where it implied 5%), the power claim attached to the
   wrong test (~0 power, not 0.80, for `auc_top10`), and decisively that **between-oracle variance
   is ~86% of the total and no seed count reduces it** — 78 seeds would have bought ~6% over data
   already on disk. The question was then answered from the existing 405 runs at zero compute.
   Record: [`BRS/BUILDER_CHECK_FINDINGS.md`](../BRS/BUILDER_CHECK_FINDINGS.md). **This belongs in
   the paper**: a study stopped by its own design review before spending 44 cluster-hours is
   evidence the method works.
3. **Regenerate `Phase 2/PHASE2_RESULTS.pdf`** from the corrected markdown. The current PDF still
   asserts the retracted novelty claim and is untracked for that reason.
4. **Decide the naming** — §7.
5. **Identity and venue references** remain in `Phase 0/landscape_phase0.ipynb` (author, department,
   target venue, plus ~12 further venue mentions). The repository is public. Decide this before it
   matters; do not record venue targets in committed files.

## 7. Naming hazard — resolve before drafting

The built phases are **not** the proposal's phases. The proposal (GUIDE.md §7.2–§7.4) defines:

| proposal | content | status |
|---|---|---|
| §7.2 Phase 1 | all 23 oracles, add Genetic-GFN and Mol GA | gated on `GO` — never opened |
| §7.3 Phase 2 | **the controller and its ablations** | gated on `GO` — never built |
| §7.4 Phase 3 | transfer, docking oracle, sensitivity | never built |

What was built under those numbers was characterisation, metric sensitivity, and Pareto-front
selection. The numbering collides with the proposal's while the content differs, and §7.3 — the
controller, the proposal's actual thesis — does not exist in any form.

A paper that calls its studies "Phase 2" and "Phase 3" will be read against the proposal's Phase 2
and Phase 3 and will look like a bait-and-switch. **Renumber as Study 1–4, and include a short
table mapping each study to the proposal section it does and does not satisfy.** Owning the
divergence in a table is far cheaper than having a reviewer find it.

Note also that `GUIDE.md:51` still reads *"Phase 0 is complete. Phases 1–3 are deliberately not
built"* — stale. Fix it when the guide is next touched (it is a generated-adjacent doc; check the
guard rules first).

## 8. What would change the answer

A null is stronger when it says what would overturn it. Each of these is a real follow-up, and
naming them pre-empts "but did you try…":

- **More oracles — not more seeds, and not more budget.** The 2026-11-29 re-analysis measured the
  per-oracle contrast SD at 0.972 for `auc_top10` against 0.365 of seed noise: between-oracle
  heterogeneity is ~86% of the variance and seeds do not touch it. The only lever that narrows these
  intervals is a larger oracle set — PMO has 23, these studies used 9. **This supersedes the earlier
  "larger budget" suggestion**, which the abandoned ladder design showed cannot work: the floor has
  no budget term, so a bigger budget cannot lower it.
- **A satisfiable Criterion A.** ≥3 testable clusters in the confirmation set, so the criterion can
  confirm the 2 pairs it demands.
- **Held-out oracles.** Requires going outside PMO.
- **Single-threaded seeding**, if per-run reproducibility is ever needed. Not needed for any
  distributional claim made here.
- **More seeds, for Study 4 specifically** — but note the arithmetic: resolving δ_P = 0.019 needs
  ≈1,666 seeds per cell, ≈44,975 runs. This is the one follow-up the evidence says *not* to run.

## 9. Assets already in hand

- Study 2: 8 figures (`phase1_*.png` — AUC spread, Criterion B primary, diagnostics by cluster,
  economics, per-oracle, setting-by-cluster, training curves/dynamics), `phase1_tables.json`,
  `phase1_run_manifest.csv`, `phase1_training_history.csv`, `phase1_verdict.json`
- Study 3: `PHASE2_RESULTS.md` (corrected), `phase2_overlap_gate.json`
- Study 4: the transcription in `Phase 3/PHASE3_RESULTS-TRANSCRIBED.md`; originals pending
- Reproducibility: two addendum files, Phase 0 and Phase 1
- Provenance: frozen pre-registrations with hashes and commit timestamps for every phase

## 10. Recommended order of work

1. ~~Step-0 novelty check.~~ Done — [`docs/NOVELTY_CHECK.md`](NOVELTY_CHECK.md).
2. ~~Verify TDC PR #171.~~ Done — verified against the TDC repository and measured on ZINC-250k
   (§5 item 11). What remains is the same check on the molecules your runs produced, which needs
   the run records: `RUN_LIST.md` Block 1b.
3. Pull the Study 4 artefacts; verify the transcription against them.
4. Regenerate the Study 3 PDF.
5. Draft §3 (the pre-registered design) — it is the most defensible section and the one least
   dependent on the novelty check.
6. Draft Studies 2→3→4 as the spine.
7. Write threats to validity in full before writing the introduction. The introduction's claims
   should be bounded by what that section admits.
