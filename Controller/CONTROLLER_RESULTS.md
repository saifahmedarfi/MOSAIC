# The controller (proposal §7.3) — results

**Exploratory.** Outside the pre-registered falsification chain. Nothing here overturns, supports or
qualifies any verdict in it. §7.3 was gated on a `GO` the chain never produced; this builds the
controller anyway and measures it.

| | |
|---|---|
| **Verdict** | **`CONTROLLER-FREE-POSITIVE`** |
| Declared modal outcome | `CONTROLLER-NEGATIVE` — **matched: False** |
| Frozen rule | `sha256 33d74be5dee9026f…`, committed before any result existed |
| Evaluation | leave-one-oracle-out, n = 8 oracles, 2 backbones |
| Reference point | budget 1,000, probe 300 calls |
| New oracle calls spent | **0** |

> The controller works, a little, and cannot be afforded. Conditioning on the landscape beats the
> best fixed setting by **+0.001 to +0.006 AUC** when the diagnostic is free. The probe that
> supplies the diagnostic costs **+0.055 to +0.068 AUC**. The idea is real and the price is about
> ten times the prize.

---

## 1 Why this is not Study 5 over again

Study 5 measured *headroom*: the best setting chosen **per oracle**, scored on held-out seeds. That
already knows which oracle it is looking at, so it is a ceiling, not a policy.

A controller has to do something strictly harder — fit a diagnostic → setting map on some oracles
and apply it to an oracle it has **never seen**. Evaluation here is leave-one-oracle-out over all
eight. Study 5 bounded the ceiling; this measures what is reachable underneath it.

## 2 Why the evaluation is exact

Study 5's design is a complete factorial: all three settings were run for every
(oracle, backbone, budget, seed). So when a policy picks a setting for a held-out oracle, the
outcome it would have obtained **is a recorded number**, not an estimate. There is no off-policy
correction, no importance weighting and no simulation anywhere in this study, and it consumes no
new oracle calls.

## 3 The reference point

Probe cost is Study 5's own `cost` column, reused unmodified.

### `graph_ga` — probe cost 0.05549; ceiling above `fixed_best` +0.01024

| policy | AUC | gross, vs `fixed_best` | net of probe | 95% CI (net) | hits |
|---|---:|---:|---:|---|:---:|
| `bandit_etc` | 0.4564 | **+0.00884** | −0.04665 | [−0.05160, −0.04096] | **6/8** |
| `cluster_tag` | 0.4524 | +0.00481 | −0.05068 | [−0.05488, −0.04545] | 4/8 |
| `tree2` | 0.4495 | +0.00197 | −0.05352 | [−0.06045, −0.04659] | 3/8 |
| `knn1` | 0.4484 | +0.00088 | −0.05461 | [−0.06358, −0.04659] | 3/8 |
| `gini_monotone` | 0.4424 | −0.00520 | −0.06069 | [−0.06954, −0.05317] | 1/8 |
| `fixed_best` | 0.4476 | — | — | — | — |
| `oracle_best` *(ceiling)* | 0.4578 | +0.01024 | — | [+0.00545, +0.01558] | — |

### `reinvent` — probe cost 0.06783; ceiling above `fixed_best` +0.00828

| policy | AUC | gross, vs `fixed_best` | net of probe | 95% CI (net) | hits |
|---|---:|---:|---:|---|:---:|
| `knn1` | 0.4148 | **+0.00632** | −0.06151 | [−0.06815, −0.05290] | **6/8** |
| `gini_monotone` | 0.4145 | +0.00600 | −0.06183 | [−0.06905, −0.05359] | 4/8 |
| `bandit_etc` | 0.4111 | +0.00267 | −0.06516 | [−0.07917, −0.05289] | 5/8 |
| `tree2` | 0.3959 | −0.01256 | −0.08039 | [−0.11365, −0.05954] | 4/8 |
| `cluster_tag` | 0.3894 | −0.01908 | −0.08691 | [−0.11734, −0.06799] | 2/8 |
| `fixed_best` | 0.4085 | — | — | — | — |
| `oracle_best` *(ceiling)* | 0.4168 | +0.00828 | — | [+0.00180, +0.01662] | — |

## 4 The whole grid

160 cells — 2 backbones × 4 budgets × 4 probe lengths × 5 policies.

| | |
|---|---:|
| cells with net gain > 0 (point estimate) | **1** |
| cells whose net CI clears 0 | **0** |
| cells with gross gain > 0 | 96 |
| cells whose **gross** CI clears 0 | **40** |
| best net cell anywhere | +0.00347 (`bandit_etc`, `reinvent`, B=500, k=75) — CI includes 0 |
| best gross cell anywhere | +0.02742 (`bandit_etc`, `reinvent`, B=500) |

Forty cells of genuine, interval-separated gross signal, and not one cell where it survives the
probe. That is the finding.

## 5 Four things worth saying out loud

**The online bandit beats every diagnostic controller** on `graph_ga` (+0.00884 gross, 6/8 hits) and
holds the single best net cell. It uses no landscape features at all — it just tries the three
settings briefly on the task in front of it. If anything here is worth pursuing, it is adapting
*online from the optimisation itself*, not paying separately to characterise the landscape first.
The guide recommended adding this baseline; it was right to.

**The pre-registered `gini` rule is the worst controller on `graph_ga`** — 1/8 hits, and negative
even before the probe is paid for. The project's own declared diagnostic is the one that fails
hardest, which is consistent with Study 5 measuring it below chance.

**The ceiling itself is tiny.** `oracle_best` — perfect per-oracle choice, unachievable — is only
+0.0102 and +0.0083 above a single fixed setting. Every controller is competing for a prize of
about one AUC point in a hundred.

**The penalty shrinks with budget.** At the cheapest probe, `graph_ga`'s best net goes
−0.0466 (B=250) → −0.0178 (500) → −0.0029 (1k) → **−0.0019 (2k)**, because a fixed probe amortises
over a longer run. Extrapolating that trend past the grid is *not* a result and we do not claim one:
the grid stops at 2,000 and PMO's own cap is 10,000. But it is the one direction in which this
answer could change, and it is the honest thing to point a future reader at.

## 6 The declared outcome was wrong

The rule declared `CONTROLLER-NEGATIVE` before the run, reasoning from Study 5's headroom and the
`gini` rule's below-chance hit rate. The result is `CONTROLLER-FREE-POSITIVE`: the controllers do
beat the best fixed setting before probe cost, which the declaration did not anticipate.

The practical conclusion is unchanged — the controller still cannot pay for itself in any of 160
cells. But the declaration was made in advance and it missed, and the honest thing is to say so
rather than round the result toward the prediction.

We note a weakness in our own rule: `CONTROLLER-FREE-POSITIVE` as written requires only a positive
point estimate, not a separated interval, which is a weaker bar than it should have set. On
checking, the verdict clears the stronger bar anyway. Two policies have gross intervals separated
from zero **at the reference point itself**:

| | gross | 95% CI |
|---|---:|---|
| `graph_ga` · `bandit_etc` | +0.00884 | [+0.00389, +0.01453] |
| `graph_ga` · `cluster_tag` | +0.00481 | [+0.00061, +0.01004] |

(The other eight reference-point intervals include zero, and `reinvent` · `cluster_tag` is
separated on the *negative* side.) So the gross signal is not an artefact of a lenient rule: it is
present, interval-separated, at the pre-specified reference point, and in 40 of 160 grid cells.

## 7 Limits

1. **Eight oracles, offline.** The map is fit on seven and tested on one, eight times. With n = 8 the
   intervals are wide and a single oracle moves them.
2. **Probe cost is Study 5's model**, reused rather than re-derived. Off the measured grid it is
   interpolated, and those cells are flagged `cost_exact = False` in `controller_grid.csv`.
3. **`bandit_etc` is explore-then-commit at the shortest recorded budget**, licensed by Study 5's
   truncation-equivalence proof. A bandit that re-allocates continuously is not measurable from
   these artefacts.
4. **The author had seen Study 5's results** before writing this rule. Freezing the rule constrains
   drift after *this* study's numbers appear; it does not make the study blind, and §1 of the rule
   says so.
5. **Four of the fourteen diagnostic features are unavailable** (the quantile gaps), excluded in the
   rule rather than dropped afterwards.

## 8 Reproduce

```bash
python Controller/run_controller_eval.py     # reference point, verdict
python Controller/run_controller_grid.py     # all 160 cells
python Controller/make_figure.py             # figures_final/fig5_controller.png
```

Each verifies the frozen rule's digest first and refuses on mismatch.
