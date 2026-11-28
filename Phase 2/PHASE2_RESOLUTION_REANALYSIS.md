# What the benchmark can and cannot resolve at 1,000 oracle calls

**A post-hoc re-analysis of Phase 2's existing 405 runs. 2026-11-29. No new compute.**

> [!IMPORTANT]
> ## This is exploratory. It reaches no verdict, and it overturns nothing.
>
> **Not pre-registered.** Phase 2's rule was frozen before its runs existed; this statistic was
> chosen *after* seeing the data and is therefore exploratory by construction. It carries none of
> the pre-registration's authority and must never be cited as though it did.
>
> **Phase 2's verdict remains `REFUSED`** — the Phase 1 overlap gate failed, 0 of 63 cells inside
> the 1e-6 tolerance. Nothing here changes that, and nothing here is a verdict of any kind.
>
> It exists because a planned 4,914-run sweep was designed to answer this question and then
> abandoned: the proposed design's own measurement floor was mis-specified, and the variance that
> dominates the estimate is **between oracles**, which more seeds cannot reduce. The question was
> already answerable from data on disk. See [`BRS/BUILDER_CHECK_FINDINGS.md`](../BRS/BUILDER_CHECK_FINDINGS.md).

## The question

At 1,000 oracle calls, with `setting` held at `explore_mid`, **can the benchmark tell these three
optimizers apart at all — and on which metrics?**

## Method

Phase 2's 405 ok runs: 9 oracles × 3 backbones × 15 seeds.

Separation is measured in the §5.2.1 common unit,
`z(m,o,a) = [X − mean_a X] / SD_pool(m,o)`, `score(m,a) = mean_o z`.

Uncertainty comes from the **shared-oracle hierarchical bootstrap**, `n_boot = 10000`: per draw the
oracle list is resampled **once** and used for both arms, then seeds are resampled independently
within each `(oracle, arm)` cell. Resampling oracles per arm would destroy the pairing and make a
null true by construction. The CI denominator is `n_boot`, not the number of draws that scored
(every contrast below scored 1.000). Twelve contrasts, **Holm-corrected**.

### Two deliberate departures from the abandoned design

1. **Signed pairwise contrasts, not `max − min`.** A range statistic over three arms is always ≥ 0,
   so it has no clean null; simulation put the false-positive rate of the proposed floor at **22.5%
   where it implied 5%**, identically at 15 and 78 seeds. Pairwise contrasts test against zero
   properly.
2. **Three of Phase 2's seven pre-registered metrics are excluded**, each for a verified defect:

| excluded | why |
|---|---|
| `front_coverage` | identically `front_size/1000`, max deviation **0.0** across all 405 rows — a duplicate |
| `novelty` | **degenerate**: 376/405 runs are exactly 1.0 and `SD_pool == 0` on **8 of 9** oracles, so its apparent separation came from `median1` alone |
| `scalarization_loss` | rises when the front *grows* (`corr 0.577` with `front_size`) — it reads success as failure |

`diversity` was checked for the same degeneracy and is sound: 405/405 distinct values, no zero
`SD_pool`, all 9 oracles contribute a finite z, 7 of 9 agreeing in sign.

## Result

| metric | contrast | z | 95% CI | excludes 0 | p (Holm) |
|---|---|---:|---|:---:|---:|
| **`auc_top10`** | am − gga | +0.054 | [−0.429, +0.597] | no | 1.000 |
| **`auc_top10`** | am − rein | +0.128 | [−0.503, +0.747] | no | 1.000 |
| **`auc_top10`** | gga − rein | +0.074 | [−0.539, +0.584] | no | 1.000 |
| `hypervolume` | am − gga | +0.840 | [+0.219, +1.472] | yes | 0.060 |
| `hypervolume` | am − rein | +0.559 | [−0.150, +1.263] | no | 1.000 |
| `hypervolume` | gga − rein | −0.280 | [−0.722, +0.113] | no | 1.000 |
| `front_size` | am − gga | −0.243 | [−0.781, +0.258] | no | 1.000 |
| `front_size` | am − rein | −0.419 | [−0.895, +0.017] | no | 0.556 |
| `front_size` | gga − rein | −0.176 | [−0.601, +0.246] | no | 1.000 |
| **`diversity`** | am − gga | **+1.349** | **[+0.595, +2.046]** | **yes** | **0.010** |
| `diversity` | am − rein | +0.146 | [−0.460, +0.680] | no | 1.000 |
| **`diversity`** | gga − rein | **−1.201** | **[−1.915, −0.458]** | **yes** | **0.011** |

*(am = `augmented_memory`, gga = `graph_ga`, rein = `reinvent`)*

## What it says

**The primary metric cannot separate any pair of these optimizers at 1,000 calls.** All three
`auc_top10` contrasts are small (0.05–0.13 z) against confidence intervals ±0.5–0.6 z wide. Not one
comes close.

**But the optimizers demonstrably do differ.** Two `diversity` contrasts survive Holm correction
across all twelve comparisons: `augmented_memory` produces more diverse populations than `graph_ga`
(+1.35 z), and `graph_ga` less than `reinvent` (−1.20 z). These are large, consistently signed, and
not a degeneracy artefact.

So the honest headline is **not** "the benchmark is blind." It is sharper:

> At 1,000 oracle calls, the metric the field ranks methods by cannot distinguish them, while a
> population-diversity metric distinguishes them decisively. The methods differ; AUC-top-10 does
> not see it.

`hypervolume`'s one contrast (+0.840, p = 0.006 raw) does **not** survive correction (p = 0.060). It
is suggestive, not established — and worth saying so, because the abandoned study was premised on
hypervolume being the discriminating metric.

## Relation to Phase 2's recorded descriptive branch

Phase 2 recorded, as a pre-declared modal outcome and explicitly **not adopted**:

> *No metric distinguishes these three backbones at 1000 calls.*

**This re-analysis does not support that as stated** — `diversity` distinguishes them after
correction. But the two are not directly comparable: Phase 2's branch came from feeding its five
frozen criteria to `phase2_verdict`, a different statistic with different thresholds, and its
verdict was `REFUSED` so the branch was never adopted. Both are descriptive. Neither is a verdict.
The disagreement is a reason to report both, not to prefer this one because it is newer.

## Limitations

1. **Post hoc.** The statistic and the metric exclusions were chosen after seeing the data.
2. **15 seeds**, so the intervals are wide — halfwidths 0.52–0.73 z. **A CI that includes zero is
   not evidence of no difference**, only of no detected one.
3. **Between-oracle variance dominates** and no seed count reduces it: the per-oracle contrast SD is
   0.972 for `auc_top10` against 0.365 of seed noise, roughly 86% of the total. The only lever that
   narrows these intervals is **more oracles**.
4. **One setting.** `explore_mid` only. Nothing here speaks to Phase 0's flip across settings.
5. **Three oracles differ from the published benchmark's.** TDC PR #171 changed
   `sitagliptin_mpo` and `zaleplon_mpo` (both in this set) plus the isomer oracles. See
   [`docs/NOVELTY_CHECK.md`](../docs/NOVELTY_CHECK.md) §5.1.
6. **AUC-top-10 is not a mean reward.** The PMO integral ramps in from `prev = 0`.
7. **Runs are not individually reproducible** from their seed; distributions are valid, single cells
   are not recoverable.

Raw output: `Phase 2/phase2_resolution_reanalysis.json`.
