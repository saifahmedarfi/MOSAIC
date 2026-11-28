# Builder check, 2026-11-29 — the BRS design was REJECTED before freezing

A fresh reviewer read `docs/superpowers/specs/2026-11-29-budget-resolution-study-design.md` as the
builder would. **The pre-registration was never committed, and must not be.** The draft is kept as
`preregistration_brs.REJECTED-DRAFT.json` with its hash stripped so it cannot pass a verify.

Every number the design *stated* was verified correct to the digit — the measured separations
(auc_top10 0.133403, hypervolume 0.842641), the floor values, the run counts (4,212 + 702 = 4,914),
the 23,868,000 call total, and the ~177 h / ~44 h cost. The design's problem is not its arithmetic.
It is that **the arithmetic answers the wrong questions.**

## The five defects, all independently re-verified

### 1. Criterion R has ~0 power for `auc_top10`, not the 0.80 the design claims

§4.1 computed power for *"the point estimate exceeds the floor"*. §5.4 then attached that number to
Criterion R, which is written as *"the bootstrap 95% CI excludes the floor"*. **Different tests, and
the second is far stricter.**

With SE = `sqrt(2/(78·9))` = 0.053376, R passes when `sep − 1.96·SE > 0.0878`, i.e. `sep > 0.1924`.
At the measured effect 0.1334 that is **power ≈ 0.13**, and the reviewer's bootstrap simulation of
the actual §5.3 scheme gave **0.000**. Eighty percent power for R as written needs ≈247 seeds.

This is the **third** unsatisfiable-or-near-unsatisfiable criterion in this project, after Phase 1's
Criterion A (2 pairs required, 1 possible) and Phase 2's overlap gate (1e-6 against a threaded
manifest). §5.4 existed specifically to prevent this and did not.

### 2. The floor omits the variance that dominates, and seeds cannot reduce it

`1.645·sqrt(2/(n_seeds·n_oracles))` assumes seed noise is the only noise. Measured on Phase 2's
405 runs, the per-oracle contrast SD is far larger than seed noise:

| metric | SD across the 9 oracles | pure seed noise at 15 seeds |
|---|---:|---:|
| `auc_top10` | **0.9723** | 0.3651 |
| `hypervolume` | **1.0888** | 0.3651 |

Between-oracle heterogeneity is ~86% of the total variance, §5.3's bootstrap resamples the oracle
list so it **does** capture it, and **it does not shrink with seeds.** Going from 15 to 78 seeds
narrows the CI by roughly 6%.

**Consequence: the 44-hour sweep buys almost nothing for the AUC question.** On the existing 15-seed
data the reviewer measured `auc_top10` separation 0.3706, 95% CI **[0.0687, 0.7994]** — lower bound
below the floor, so "not resolved", and 63 more seeds per cell will not move that. The only lever
that reduces between-oracle SE is **more oracles**, which the frozen set of 9 forbids.

### 3. The floor is not a 95% critical value for the statistic it judges

`separation(m)` is `max_a − min_a` over **three** arms — an order statistic with a wider null than
the named pairwise difference the formula is derived for. Simulating the formula's own null model
(3 arms, 9 oracles, pure seed noise, 200,000 draws):

```
n=15: floor=0.20022 | null p95=0.28451 | P(null range > floor) = 0.2259
n=78: floor=0.08780 | null p95=0.12497 | P(null range > floor) = 0.2254
```

**A 22.5% false-positive rate where the floor implies 5%.** Scale-invariant across n, so it is a
structural mis-specification, not a seed-count artifact. The correct 95% point under the formula's
own assumptions is ≈2.34 SE, not 1.645 SE.

Defects 2 and 3 push the floor wrong in *opposite* directions and do not cancel.

### 4. `novelty` is degenerate

376 of 405 runs have `novelty == 1.0` exactly, and `SD_pool(novelty, o) == 0` for **8 of the 9
oracles** — only `median1` is non-zero (0.013732). So `z = 0/0 = NaN` for eight oracles, pandas
silently skips them, and the apparent 2.04 z separation is **`median1` alone**. This is the
`front_coverage` defect in a new costume, and `src/phase3_stats.py:91`'s `check_collinear` already
documents the case. The design never said it would run that check before hashing the metric list.

Also: `corr(auc_top10, top10_mean) = 0.980`, `corr(auc_top10, hypervolume) = 0.953`. Three of six
metrics are near-duplicates, which undercuts §5.2's stated reason for dropping `front_coverage`.

### 5. Two provenance claims are false, and the `_prev` slice is misaimed

- **`excluded: {}`** in `Phase 2/phase2_reproduction_gate.json`. The gate excluded *nothing*; the 9
  oracles were pre-registered before it ran. The design cites the gate as authority for dropping
  `valsartan_smarts`, which it never did. Phase 1 is the real provenance.
- **`top10_mean` was never a pre-registered metric** — absent from Phase 2's list and from
  `src/phase3_stats.py:50`. The design's NG3 claims "no new metric … everything is reused
  unchanged". That is false.
- **The paid slice spends 468 of its 702 runs on `sitagliptin_mpo` and `zaleplon_mpo`, both of which
  measure `n_differ: 0`, `mean_abs_diff: 0.0`, `spearman: 1.0`.** And Criterion V is not computable
  for `isomers_c7h8n2o2` at all, because that oracle has no post-fix arm in the core sweep.
- §6 re-admits `isomers_c7h8n2o2` while refusing `isomers_c9h10n2o2pf2cl` as a forbidden
  set-adjustment. Both sit outside the 9, excluded by the same route, and the refused one has the
  *larger* divergence (ρ 0.211 vs 0.185). A reviewer will read that as picking the convenient one.

## Two further issues worth carrying into any redesign

- **One run is projected at 30 hours.** Phase 2's slowest run took 10,815.7 s at 1,000 calls
  (`reinvent`/`amlodipine_mpo`/seed 5, and only 17 steps — it was thrashing). Linear ×10 gives 30 h
  against `tools/slurm_reproduce.sh`'s `--time=12:00:00`, and §8's resumability is *cell-level*, so
  a killed 30-hour run restarts from zero. Mid-run checkpointing or a per-run time cap is needed.
- **A positive trend would be uninterpretable as specified.** `separation` divides by `SD_pool`
  computed *within* each budget. If 10,000-call runs have lower across-seed variance — plausible,
  since the AUC integral averages over 10× more calls — then z-separation rises with budget at
  *identical raw differences*. Criterion T cannot distinguish that from the §1.1 mechanism, and it
  would read in the write-up as the thing AG1 forbids. Any redesign must commit to reporting
  raw-unit separation and `SD_pool` per budget alongside the z-separation.

## Status

- `preregistration_brs.REJECTED-DRAFT.json` — hash stripped, cannot be verified, must not be frozen.
- `brs_stats.py`, `run_sweep_brs.py` — written and smoke-tested, but they encode the rejected rule's
  floor, metric list and slice. **Do not run them.** They refuse to start without a frozen rule,
  which is currently the correct behaviour.
- `docs/superpowers/specs/2026-11-29-budget-resolution-study-design.md` — superseded. Not committed
  as final.
- Existing test suite: **passed, exit 0**, before any of this was written.
