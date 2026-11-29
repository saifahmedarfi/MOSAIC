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
