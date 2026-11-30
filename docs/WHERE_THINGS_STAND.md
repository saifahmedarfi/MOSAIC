# Where things stand

*Written 2026-11-29, updated 2026-11-30. Plain language. Numbers here appear in command output; nothing
is estimated or remembered.*

This file answers three questions: **what the project now contains**, **what was
finished today**, and **what is still open and why**.

---

## 1. The one-paragraph version

The project set out to show that the best exploration setting for a molecular
optimizer depends on the fitness landscape, and that you could pick it from a
cheap diagnostic. That did not survive testing. What replaced it is better: a
measurement result about the benchmark itself. **At the budget the field uses,
the metric the field ranks by cannot tell these methods apart** — and there is
now a formula saying how far below the detection threshold they sit, and a second
formula saying that no amount of extra computation of the usual kind can fix it.

---

## 2. What is finished

### 2.1 The five original studies

| study | folder | verdict |
|---|---|---|
| 1 | `Phase 0/` | `PARTIAL` — a flip, but thin: one backbone, two oracles, one cluster |
| 2 | `Phase 1/` | `NULL` — the flip did not generalise to 23 oracles |
| 3 | `Phase 2/` | `REFUSED` — the gate was unsatisfiable by construction; the refusal was obeyed |
| 4 | `Phase 3/` | no verdict — the effect fell below the study's own resolution floor, so it stopped |
| 5 | `Phase 3/` (stress) | `NULL-ROBUST`, 240/240 runs |

### 2.2 The controller (`Controller/`)

The thing the proposal was actually about. Built and measured, **outside** the
chain and labelled exploratory, because the chain never produced the `GO` that
was supposed to gate it.

Verdict `CONTROLLER-FREE-POSITIVE`. In plain words: **conditioning on the
landscape does help — and the probe that tells you the landscape costs about ten
times what the help is worth.** The declared prediction was
`CONTROLLER-NEGATIVE`, so the prediction missed, and the miss is reported.

### 2.3 New today — the theory (`Ladder/theory.py`)

This is the part that makes the project more than a pile of null results.

**The Probe-Payoff Inequality.** If a method spends part of its budget looking
before it leaps, that looking has a price, paid in the same currency it is
scored in. Write the net gain as

> (what conditioning wins) − (what the probe displaces)

Nobody can win more than a perfect hindsight chooser. So if the *hindsight
ceiling* is already smaller than what the probe displaces, **no method of this
kind can pay — however clever it is**. Both quantities can be measured without
building a single controller, which means a whole research direction can be
ruled out cheaply and in advance.

**The part that surprises people.** The natural reaction is "it will pay off at
a bigger budget." Under a logarithmic budget curve that is **false by
construction**:

- a probe of a fixed *number* of calls does get cheaper as the budget grows;
- a probe that is a fixed *fraction* of the budget costs **exactly the same at
  every budget**, forever.

Real probes are the second kind. Verified numerically to machine precision in
`tests/test_ladder.py`.

**The resolution floor.** With `n` tasks and `m` repeats, the smallest detectable
difference bottoms out at `(z+z)·σ_task/√n` as `m` grows. **No number of repeats
gets below it.** A benchmark's resolving power is set by how many *tasks* it has,
not how many times each is run — so the standard response to a noisy result,
"run more seeds", cannot work. This turns an observation the project had already
made into a design rule other benchmarks can use.

### 2.4 New today — the missing backbone

Proposal §7.2 named five optimizers; the chain ran three. **Mol GA**, one of the
two missing, is now implemented (`Ladder/ladder_lib.py`), from the paper and the
MIT reference implementation, with its distinctive parent-sampling rule tested.
**Genetic-GFN**, the other, needs a GPU — see §3.

### 2.5 New today — the oracle-version threat, settled

The project's isomer oracles were changed by an upstream bug fix (TDC PR #171)
after PMO's published numbers were produced. Checked earlier against ZINC, the
change looked cosmetic: rank correlation 0.993 / 0.972.

**That check was on the wrong molecules.** About 96% of ZINC scores near zero on
these oracles and is stable among itself, which drowns the part that matters. The
molecules an *optimizer* produces live in the high-scoring region. Re-measured on
9,305 such molecules (`tools/generate_optimizer_population.py`):

| oracle | on ZINC | **on optimizer molecules** | molecules that differ |
|---|---:|---:|---:|
| `isomers_c7h8n2o2` | 0.993 | **0.769** | 90% |
| `isomers_c9h10n2o2pf2cl` | 0.972 | **0.701** | 98% |

For `isomers_c7h8n2o2` the two versions rank the **top ten** — the exact ten the
primary metric integrates — in *anti-correlated* order (−0.408).

So the honest statement is now stronger and more specific: those scores are
**version-dependent**, and comparability with PMO's published numbers is **void**
for these oracles, not merely uncertain. No run is invalidated: every comparison
in this project is internal, against one fixed oracle version.

### 2.6 New today — Phase 2's PDF

Regenerated from the corrected text, so it no longer asserts the retracted
claim. The original toolchain was unavailable here, so
`tools/render_report_pdf.py` reproduces it with different tools and the same
stylesheet.

### 2.7 Checks

- `tests/test_ladder.py` — 49 assertions, passing. The important one proves that
  reading six budgets off one run gives **exactly** the same number as running
  each budget separately (to 1e-10). That is what makes the new study affordable.
- `test_core`, `test_phase1` (59), `test_phase2` (473) — passing.
- Frozen-file guard over every commit today — **clean**. Nothing frozen was
  modified or deleted.

---

## 3. What is not finished, and why

### 3.1 The budget ladder — `graph_ga` is DONE, and it changed the story

**Finished 2026-11-30: 135 records, 132 ok, 0 errors, 13.2 hours, 90 CPU-hours.**
`mol_ga` is running now.

The verdict is **`THEORY-FAILS`**, and it stands. Here is what that does and does
not mean.

**What the ladder found, in plain words:**

1. **The settings DO become tellable apart — but only above 2,000 calls.** And the
   *winner changes with budget*. The least-exploratory setting is very slightly
   the best at 250 calls and clearly the worst at 10,000, by 0.098 AUC. The
   project spent years looking for a winner-flip caused by the *landscape*. There
   is one, and it is caused by the **budget**.
2. **Resolving power is not a straight line.** It works at 500 calls, fails at
   1,000 and 2,000, and works again at 5,000 and 10,000. The dead zone is where
   the effect crosses zero — and **every earlier study in this project ran at
   exactly 1,000 calls**, inside that dead zone. So some of the earlier "we can't
   see anything" was the budget, not the metric.
3. **The budget curve is logarithmic**, as predicted: `A(B) = −0.0487 + 0.0676·ln B`.
   This is the one prediction that came true, and it is what makes the
   "a bigger budget won't save you" argument work.
4. **A thing nobody predicted: the settings cost wildly different amounts of
   computer time for the same number of oracle calls.** The cautious setting takes
   **10.25× longer** than the bold one, because a converged population keeps
   re-suggesting molecules it has already tested — it needs about 617,000 guesses
   to buy 10,000 new molecules. The benchmark charges only oracle calls, so it is
   blind to this entirely.

**Why the verdict is `THEORY-FAILS` anyway.** The theory's own frozen test had a
hole in it. The test asked whether the *best policy* beat a bound. One of the
"policies" in the comparison is a cheat called `oracle_best` — it is simply told
the right answer and pays nothing to find out. It won 32 out of 32 times, which
it must, because the bound charges a cost and it pays none. So the test was
**impossible to pass from the day it was frozen**. That is the third time this
project has frozen a criterion that could not be satisfied, and that recurrence
is now the most useful methodological lesson in the paper: freezing a rule stops
you fiddling with it, but does nothing to prove the rule is *passable*.

The criterion was **not** edited and the verdict was **not** re-scored. The five
real selectors — the ones that actually pay to probe — behave exactly as the
theory says: **not one of 160** has a confidence bound above zero.

**What was done instead.** A corrected test was written down as a *separate*
study, frozen and committed before it ran
(`Ladder/preregistration_payoff2.json`). It passes: **0 of 13** cells violate the
bound. But that rule **declares its own weakness in writing** — the answer was
already known when it was frozen, so it is *confirmatory*, not a prediction. The
honest one-line status of the theory: **refuted on its original terms, unrefuted
on corrected terms, and not yet tested blind at all.** The blind test needs
`reinvent`'s sweep and is reported as `NOT EVALUATED`.

### 3.2 Two backbones need a lot more compute

| backbone | measured cost here | verdict |
|---|---|---|
| `reinvent` | **1,327 s per run** at 10,000 calls (measured, not estimated) | runnable, but 135 runs ≈ **7 hours** at 7 workers |
| `augmented_memory` | **1,347 s per run** at 10,000 calls | same, ≈ **7 hours** |
| `genetic_gfn` | trains a GFlowNet; not affordable without a GPU | `Ladder/remote/` |

Those two language-model backbones are roughly **5× slower per run** than the
genetic algorithms (graph_ga runs 184–322 s when the machine is not otherwise
busy). Together they are about 14 hours of wall clock on this machine, so they
are left for an unattended run rather than done here:

```bash
python Ladder/run_ladder.py --backbones reinvent --workers 7
python Ladder/run_ladder.py --backbones augmented_memory --workers 7
```

`Ladder/remote/` is a complete hand-off: environment file, exact setup steps
(including the two PyTDC fixes this project always needs), a `--check-only` mode
that tests everything except the GPU part, and instructions for sending records
back. **The adapter around the authors' code is the one piece never executed
here, and it says so in its own docstring.**

### 3.3 Three things only the original Windows machine has

None of these is a result; all are provenance.

1. `logs/phase3_pilot_*.log` — three pilot logs. They exist nowhere else. Need
   `git add -f`, because the root ignore excludes `logs/`.
2. `Phase 2/logs/` — if that directory exists there.
3. `tools/collect_env_manifest.py` — one command, records pandas and PyTDC.

### 3.4 Honest limits on the new work

- **Mol GA is a reimplementation**, not the authors' code. It follows the paper
  and the MIT reference and its sampling rule is tested, but it is not
  byte-identical to theirs.
- **The optimizer molecules in §2.5 are not Phase 0's molecules.** Phase 0's run
  records are not on this machine and cannot be recovered. They are fresh runs
  under Phase 0's configuration, and they answer the mechanism question, not the
  historical one. `Phase 3/optimizer_population_provenance.json` records this.
- **The budget-ladder null, when it arrives, will come from a low-powered test** —
  deliberately. The point is not "we found nothing"; it is "nothing above *this
  measured threshold* was detectable, and here is the threshold, and here is how
  many tasks you would need." The threshold is the contribution.

---

## 4. What is genuinely new, against the literature

Checked by search, recorded in `docs/NOVELTY_CHECK.md` §6. Stated honestly,
including what is *not* new:

| claim | status |
|---|---|
| Charging a selector's probe to the same budget it is scored on | **Not new.** arXiv 2605.04954 does this for black-box optimization — and found selection *survives* a 25% probe. Our opposite sign in molecular optimization is the finding. |
| A closed-form break-even condition for it | **No prior version surfaced.** The only break-even found was an amortized one from a different setting. |
| The shape of the AUC-top-10 budget curve | **Not measured anywhere that surfaced.** |
| Variance decomposition for benchmarks | **Not new** — Bouthillier et al., and it is cited. |
| The resolution floor of a fixed-oracle-budget benchmark, and PMO's | **Open.** No source tests whether PMO's leaderboard gaps are significant. |

The defensible headline is **not** "we invented budget-aware selection". It is:

> A fixed-budget benchmark has a resolution floor set by its task count, and a
> selection method on such a benchmark faces a displacement cost that a larger
> budget does not reduce. Both are computable in advance, and we compute them.
