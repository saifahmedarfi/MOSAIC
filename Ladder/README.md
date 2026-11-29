# Study 6 — the budget ladder

Every earlier study in this project ran at **1,000 oracle calls**. PMO's official
budget is **10,000**. Budget is on the project's do-not-adjust list, so this is
not a re-run of anything: it is a separate study with its own frozen rule, its
own criteria and its own verdict, and it **cannot overturn anything** in the
Phase 0–3 chain.

## What is new here, beyond a bigger budget

Three things, in order of how much they matter.

### 1. The Probe-Payoff Inequality

A selector that spends `p` of its `B` oracle calls on a probe does not just need
to be right — it has to be right enough to pay for the calls it spent. Split the
net gain:

```
Net(B,p) =  A_sel(B-p) - A_fix(B)
         = [A_sel(B-p) - A_fix(B-p)]  -  [A_fix(B) - A_fix(B-p)]
            \______ gross gain _____/     \___ displacement D ___/
```

No selector can beat the **hindsight ceiling** `G*` — the gain from choosing the
best setting per oracle knowing the answer in advance. So:

> **If `G*(B-p) ≤ D(B,p)`, no selector can pay at that budget — however it is
> built, and whatever features it reads.**

Both sides come from a ladder sweep. **Neither needs a selector to exist.** That
is the useful part: an entire research direction can be ruled out before anyone
trains a model.

### 2. The shape corollary — why a bigger budget may not rescue anything

If the budget curve is logarithmic, `A(B) = α + β·ln B`, then
`D(B,p) = β·ln(B/(B-p))`, and the two kinds of probe behave in **opposite** ways:

| probe | displacement cost | as B grows |
|---|---|---|
| absolute, `p` fixed | `≈ β·p/B` | gets cheaper |
| **proportional, `p = ρB`** | **`β·ln(1/(1-ρ))`** | **constant — never cheaper** |

Characterising a landscape needs a fixed *fraction* of the run, not a fixed
number of calls. So under log growth the usual hope — *"it will pay off at the
real budget"* — is **false by construction**. The only escape is for the ceiling
`G*` to widen with budget, which C_SCALE measures.

### 3. The resolution floor

With `n` oracles and `m` seeds, the minimum detectable difference is

```
MDD(n,m) = (z_{1-α/2} + z_{power}) · sqrt( (σ²_oracle + σ²_seed/m) / n )
```

Let `m → ∞`:

```
MDD_floor(n) = (z_{1-α/2} + z_{power}) · σ_oracle / sqrt(n)
```

**No number of seeds detects a difference below that floor.** Seeds only buy down
the `σ²_seed/m` term. A benchmark's resolution is set by how many *tasks* it has,
not how many times each is repeated — so the standard answer to a noisy result,
*"run more seeds"*, cannot work. This turns the chain's empirical observation
(paper §6) into a design rule.

## The files

| file | what |
|---|---|
| `preregistration_ladder.json` | **The frozen rule.** Committed before any run existed. Every script verifies its digest and refuses on mismatch. |
| `theory.py` | The derivation above, as code. Written before the sweep ran. Reads no result. |
| `ladder_lib.py` | Mol GA, exact budget truncation, run execution. |
| `run_ladder.py` | The sweep. Resume-safe. |
| `analyze_ladder.py` | C_RES, C_SHAPE, C_PAY, C_SCALE, C_FLOOR, and the verdict. |
| `ladder_report.py` | Renders `LADDER_RESULTS.md`. Reads the analysis JSON; recomputes nothing. |
| `make_figure.py` | `figures_final/fig6_ladder_probe_payoff.png`. |
| `remote/` | The GPU remainder: `genetic_gfn`. |
| `../tests/test_ladder.py` | 49 assertions. |

## Why one run gives six budgets

Each cell runs **once**, to 10,000 calls, recording every `(smiles, score, call
index)`. The smaller budgets are recomputed from that buffer. This is only
legitimate if truncation is exact, so `tests/test_ladder.py` asserts that
AUC-top-10 from a truncated buffer equals AUC-top-10 from an oracle that really
stopped there — **to 1e-10**, at five budgets and three values of *k*.

Ladder budgets are `250, 500, 1000, 2000, 5000, 10000`. The first four are
exactly the controller study's grid budgets, so C_PAY's prediction test needs no
interpolation.

## Running it

```bash
python Ladder/run_ladder.py --dry-run                              # verify the digest, count the grid
python Ladder/run_ladder.py --backbones graph_ga mol_ga --workers 6
python Ladder/analyze_ladder.py
python Ladder/ladder_report.py
python Ladder/make_figure.py
```

**It is resume-safe.** A completed cell is skipped, so you can stop and restart
without losing work or re-spending oracle calls. Records land in `Ladder/runs/`
(gitignored — ~800 KB each, ~220 MB for the full grid).

Sizing, measured on this machine (16 cores, no GPU):

| backbone | wall per run at 10,000 calls | 135-run grid at 6 workers |
|---|---|---|
| `graph_ga` | ~190–245 s | ~1.4 h |
| `mol_ga` | similar | ~1.4 h |
| `reinvent` | see note | longer |
| `augmented_memory` | see note | longer |

Memory, not CPU, is the binding constraint: each worker holds ~490 MB, so 6
workers need ~3 GB. Raising the worker count past what RAM allows risks the OOM
killer taking the whole sweep.

## What happens if a backbone does not finish

It is **excluded from every criterion and reported as excluded** — never averaged
over whichever cells happened to complete, because an unbalanced design does not
estimate the quantity the criteria name. The frozen rule says this in writing,
before any result existed, and `analyze_ladder.py` enforces it.

So a partial sweep still produces an honest result. It is just a result about
fewer backbones, and it says so.

## What this study cannot do

- It cannot overturn any verdict in the chain. Different rule, different study.
- The inequality is a **necessary** condition. `can_pay = True` never means a
  selector will win — only that the ceiling leaves room for one.
- `genetic_gfn` needs a GPU and was declared NOT RUN here **before any result
  existed**. See `remote/`.

---

## Why this is not the study that was already rejected

A budget-ladder study **was** designed in this project before — `BRS/`, 4,914
runs, ~44 cluster-hours — and was **abandoned at design review** before any run
(commit `b63efd1`). Its draft pre-registration is kept with its hash stripped so
it cannot pass a verify. Repeating a rejected design would be worse than not
running one at all, so here is the comparison, defect by defect.

| # | The builder check's finding on `BRS/` | Study 6 |
|---|---|---|
| 1 | Criterion R had ~0 power: the power figure was computed for *"point estimate beats the floor"* and attached to a criterion written as *"confidence interval beats the floor"*. 80% power needed ~247 seeds. | **Does not reuse that criterion.** C_RES is an ordinary signed paired contrast with an oracle-bootstrap CI, not a comparison of an interval against a floor. Study 6 makes **no 80% power claim for C_RES** — see the note below, which matters. |
| 2 | The floor formula omitted between-oracle variance, ~86% of the total, which does not shrink with seeds. | **Fixed by construction, and made the point.** `MDD(n,m) = (z+z)·√((σ²_oracle + σ²_seed/m)/n)` has the between-oracle term in it, and C_FLOOR reports the `m→∞` limit explicitly. |
| 3 | The floor was the wrong critical value for a max-minus-min range over three arms: simulated false-positive rate **22.5%** where it implied 5%. | **No range statistic anywhere.** C_RES uses the three *signed pairwise* contrasts with Holm correction — the same fix `PHASE2_RESOLUTION_REANALYSIS.md` adopted. |
| 4 | `novelty` was degenerate: 376/405 runs exactly 1.0, SD 0 on 8 of 9 oracles. | **`novelty` is not used.** The primary metric is `auc_top10` and nothing else gates a criterion. |
| 5 | Two provenance claims were false, and 468 of 702 paid runs were aimed at oracles measured at zero divergence. | The one provenance claim this rule makes — that its nine oracles are the reproduction gate's survivors — **was verified against `Phase 3/phase3_reproduction_gate.json` before freezing**: identical sets, `excluded` is `{}`. No runs are aimed at the isomer oracles. |

### The deeper difference: what the compute is spent on

`BRS/` tried to **buy resolution with seeds** — 78 of them, 4,914 runs. That
cannot work, and finding #2 is why: seeds only touch `σ²_seed/m`, and the
between-oracle term is ~86% of the variance. Raising 15 seeds to 78 narrows the
interval by about **6%**.

Study 6 **accepts the floor instead of fighting it**, and spends its compute on
the axis the earlier design never varied: the **budget curve**. It needs
5 seeds, not 78, and **270 runs rather than 4,914**, because

- the ladder's six budgets come from one run each by exact truncation, and
- the goal is not to push a contrast across the floor but to **measure the
  floor and the curve**, which is what the Probe-Payoff Inequality consumes.

> [!IMPORTANT]
> **C_RES is low-powered by construction, and that is not a defect here — but it
> does change how its result may be reported.** A null from an underpowered test
> is weak evidence on its own. What makes Study 6's null informative is that
> C_FLOOR *quantifies* the power: it reports, for every contrast, the smallest
> difference that was detectable and the number of oracles that would be needed.
> So the claim is never "we found nothing". It is **"nothing above this
> measured threshold was detectable, and here is the threshold"** — which is a
> statement about the benchmark, and is the contribution.
