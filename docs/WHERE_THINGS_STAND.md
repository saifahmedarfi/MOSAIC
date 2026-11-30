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
As of 2026-11-30 there is a third result, replicated on two backbones: **the
benchmark's resolving power is not monotone in the budget, the winner changes
rank with the budget, and for one of the two optimizers half of the field's
standard 1,000-call budget is spent before any searching begins.**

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

### 3.1 The budget ladder — two backbones DONE, and the story replicated

**Finished 2026-11-30: `graph_ga` and `mol_ga`, 270 records, 270 ok, 0 errors,
144 CPU-hours.** `reinvent` is running now; `augmented_memory` is queued behind
it; `genetic_gfn` needs a GPU and is held as a hand-off.

The verdict is **`THEORY-FAILS`**, and it stands unchanged on two backbones. Here
is what that does and does not mean.

**What the ladder found, in plain words:**

1. **The winner changes with the budget — on both backbones.** The
   least-exploratory setting is very slightly the best at the low end and clearly
   the worst at 10,000 calls (by 0.098 AUC on `graph_ga`, 0.024 on `mol_ga`). The
   project spent years looking for a winner-flip caused by the *landscape*. There
   is one, and it is caused by the **budget**. The budget where it happens is
   different for each backbone — between 500 and 1,000 for `graph_ga`, right at
   2,000 for `mol_ga` — so it is not a fixed number, it is a property of the
   optimizer.
2. **Neither backbone can tell its own settings apart at 1,000 calls.**
   `graph_ga` manages it at 500, fails at 1,000 and 2,000, and manages it again
   at 5,000 and 10,000. `mol_ga` manages it only at 10,000. **Every earlier study
   in this project ran at exactly 1,000 calls**, and so does much of the field.
   So some of the earlier "we can't see anything" was the budget, not the metric.
3. **The budget curve is logarithmic on both**, as predicted:
   `graph_ga: A(B) = −0.0487 + 0.0676·ln B` and `mol_ga: A(B) = −0.1536 +
   0.0829·ln B`. Twelve model selections, twelve times the same family. This is
   the one prediction that came true, and it now has a replication.
4. **The thing nobody predicted, and the best new finding: half of `mol_ga`'s
   1,000-call budget is not search at all.** `mol_ga` starts by drawing **500
   molecules at random and scoring them**, before any mutation happens. Its one
   exploration knob cannot do anything until call 501. So at 250 and 500 calls its
   three settings are not similar — they produce **the identical molecules in the
   identical order**. We checked this in the raw call logs, not in the config: the
   three runs first differ at call number 500 exactly. `graph_ga`, which starts
   with 100, first differs at call 112.

   This is a *second* resolution floor, and unlike the statistical one it needs no
   statistics: **a benchmark at budget B cannot distinguish settings of a backbone
   whose start-up costs B₀ calls when B ≤ B₀, and measures only B − B₀ calls of
   search when B > B₀.** At PMO's official 10,000 that is a 5% correction for
   `mol_ga`. At the 1,000 calls the field reports, it is **half**. It can be
   computed from a config file before anything runs, and nobody appears to.
5. **The settings cost wildly different amounts of computer time for the same
   number of oracle calls.** On `graph_ga` the cautious setting takes **10.26×
   longer** than the bold one, because a converged population keeps re-suggesting
   molecules it has already tested — about 600,000 guesses to buy 10,000 new
   molecules. On `mol_ga` the spread between settings is only 1.5×, but *every*
   setting burns 780,000–1.3 million guesses for the same 10,000 charged calls.
   The benchmark charges only oracle calls, so it is blind to both.

**Why the verdict is `THEORY-FAILS` anyway.** The theory's own frozen test had a
hole in it. The test asked whether the *best policy* beat a bound. One of the
"policies" in the comparison is a cheat called `oracle_best` — it is simply told
the right answer and pays nothing to find out. It won 32 out of 32 times, which
it must, because the bound charges a cost and it pays none. So the test was
**impossible to pass from the day it was frozen** — and that is now proved rather
than argued: `tests/test_payoff2.py` draws 1,748 random cells and the cheat
violates the bound in every one. That is the third time this project has frozen a
criterion that could not be satisfied, and the recurrence is the most useful
methodological lesson in the paper: freezing a rule stops you fiddling with it,
but does nothing to prove the rule is *passable*.

The criterion was **not** edited and the verdict was **not** re-scored. The five
real selectors — the ones that actually pay to probe — behave exactly as the
theory says: **not one of 160** has a confidence bound above zero.

**One place the theory holds for free.** On `mol_ga` below 500 calls the hindsight
ceiling is exactly **0.000000** — because the settings are identical, no choice
between them can win anything. The inequality is satisfied there by arithmetic
rather than by measurement, for a reason that makes it uninteresting: there was
nothing to win.

**What was done instead.** A corrected test was written down as a *separate*
study, frozen and committed before it ran
(`Ladder/preregistration_payoff2.json`). It passes: **0 of 13** cells violate the
bound. But that rule **declares its own weakness in writing** — the answer was
already known when it was frozen, so it is *confirmatory*, not a prediction. The
honest one-line status of the theory: **refuted on its original terms, unrefuted
on corrected terms, and not yet tested blind at all.** The blind test needs
`reinvent`'s sweep and is reported as `NOT EVALUATED`.

**The one objection that still stands.** Both finished backbones are genetic
algorithms. The rank flip and the dead zone could be properties of
population-based search rather than of the benchmark. `reinvent` and
`augmented_memory` are language models with no population to converge, and they
are the two that would settle it. Until one lands, every claim above should be
read as "on genetic algorithms".

### 3.2 The two language-model backbones — BLOCKED on this machine

**Attempted 2026-11-30 and stopped. `reinvent` ran 8 h 11 m with 4 workers and
produced 0 of 135 records.** The cause was diagnosed, not guessed: each worker
had accumulated 29,425 s of wall time against only ~1,685 s of CPU time — **5.7%
CPU** — with ~15 GB read and 4 KB written per worker and 2.7 GB of swap in use.
The workers were paging, not computing. The sweep was killed; it is resume-safe
and 0 records were lost.

| backbone | status | what is actually known about its cost |
|---|---|---|
| `reinvent` | **BLOCKED** — 0/135, stopped | **598.8 s mean per run at 1,000 calls** (Phase 2, measured). **No measurement at 10,000 calls exists.** |
| `augmented_memory` | not started | **304.7 s mean per run at 1,000 calls** (Phase 2, measured). Same gap. |
| `genetic_gfn` | held for GPU | trains a GFlowNet; `Ladder/remote/` |

**A correction to an earlier version of this document.** It claimed "1,327 s per
run at 10,000 calls (measured, not estimated)" for `reinvent`. That figure does
not correspond to any measurement in this repository, and the 8-hour attempt
refutes it: at 1,327 s per run, four workers would have completed roughly 88 runs.
The honest position is that **`reinvent` at 10,000 calls has never been timed**.
Scaling Phase 2's 598.8 s linearly in calls suggests ~6,000 s per run, i.e. about
**56 hours** for 135 runs at 4 workers — but that is an extrapolation, clearly
labelled as one, and `graph_ga` scaled 44× for a 10× budget increase rather than
10×, so linear may be optimistic.

**Why it thrashed.** This box has 15 GB, and the sweep competes with the
desktop: VS Code with Pylance, a JVM, a separate project's Python server, and a
`kube-apiserver` were all resident. Four language-model workers do not fit
alongside that. `graph_ga` and `mol_ga` survived the same conditions because a
GA's working set is small.

**Resolved: both moved to the GPU hand-off.** `Ladder/remote/run_lm_backbones.py`
runs them on the cluster alongside `genetic_gfn`, so one session covers all three
remaining backbones. No code change was needed for the GPU — `phase0_lib` already
selects CUDA and moves the RNN with `.to(DEVICE)`.

That runner **refuses to start** in the two conditions that caused the no-op: no
CUDA device (unless `--allow-cpu`) and `workers × 650 MiB > 85%` of available RAM
(unless `--allow-tight-memory`, and it names the worker count that would fit).
Both refusals are tested, and `--check-only` passes on CPU in ~0.5 min into a
throwaway directory. Details and the exact commands: `Ladder/remote/README.md` §6.

Running them locally instead would need 1–2 workers and the desktop closed, and
135 runs at that width is days against an unverified extrapolation — which is why
the cluster is the path.

These two matter more than the compute suggests: they are the only non-population
backbones in reach, so they are what decides whether §3.1's findings are about
the benchmark or about genetic algorithms. `reinvent` is additionally the only
thing that can make `C_PAY2_PROSPECTIVE` evaluable.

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
- **The budget ladder is a low-powered test, and that was deliberate** — but it
  no longer returns a null. Only **2 of 30** non-degenerate contrasts clear their
  design MDD, and both are `graph_ga` at 10,000 calls. `mol_ga` clears nothing at
  any budget by that stricter criterion, though its bootstrap intervals exclude
  zero at 10,000. So read §3.1 as: "nothing above *this measured threshold* was
  detectable, here is the threshold, and here is how many tasks you would need."
  The threshold is the contribution; the rank flip is the result that survived.
- **The initialization finding is post hoc and its generality is unverified.** No
  frozen criterion covers it. The mechanism is verified in the raw call logs for
  both backbones that ran, so it is not guessed — but both are population-based.
  Whether a language-model backbone has an analogous pre-search phase that
  consumes oracle calls is **not** established here, and `reinvent` will say.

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
| That a backbone's initial population size matters, and PMO work overlooks it | **Not new.** The MOLLM/ExLLM line says exactly this, and varies the start's *content*. Prescreening-cost exclusion is flagged by EW-SFT and Graph-GRPO. |
| That below that size a backbone's own settings are **unidentifiable** — identical runs, zero information, unrecoverable by any seed count | **No prior version surfaced.** Prior work treats initialization as an efficiency cost; the measurement consequence, and checking reported budgets against initialization sizes, is where our contribution sits. `NOVELTY_CHECK.md` §6.5. |

The defensible headline is **not** "we invented budget-aware selection". It is:

> A fixed-budget benchmark has a resolution floor set by its task count, and a
> selection method on such a benchmark faces a displacement cost that a larger
> budget does not reduce. Both are computable in advance, and we compute them.
