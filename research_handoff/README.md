# MOSAIC — research handoff

**A pre-registered budget-ladder falsification of a probe–payoff bound for
sample-efficient molecular optimization.**

Everything another researcher needs to understand, reproduce, continue,
evaluate or write about this project. Self-contained apart from two raw
trajectory sets, whose location is documented in [`data/DATA.md`](data/DATA.md).

> **Read [`HANDOFF_STATUS.md`](HANDOFF_STATUS.md) first.** It lists what is
> verified, what is missing, and the exact next steps. This README explains
> how to run things.

---

## 1. What this project is

The Practical Molecular Optimization benchmark (PMO) evaluates molecular
optimizers at a fixed oracle-call budget. This study asks a prior question —
**at what budget can that benchmark distinguish anything at all?** — and
commits to the answer in advance.

A frozen rule (criteria, thresholds, design, and a predicted outcome) was
committed before any run existed. 540 of 675 cells then ran. The verdict is
`THEORY-FAILS`, against a predicted `LADDER-NULL-PERSISTS`.

### The three findings that survive

| # | Finding | Where the evidence is |
|---|---|---|
| 1 | **Resolution is sparse and backbone-specific.** `reinvent` separates no pair of exploration settings at *any* budget up to 10,000. At 1,000 calls only `augmented_memory` resolves anything. | `results/ladder_analysis.json` → `C_RES`; `paper/figures/fig1_resolution_map.pdf` |
| 2 | **The initialization floor.** A backbone spending `B₀` setting-independent oracle calls on initialization emits *bit-identical* trajectories for `B ≤ B₀` — zero information, not weak information. `mol_ga` has `B₀ = 500`, voiding both smallest rungs. | `results/ladder_analysis.json` → `C_FLOOR` (6 degenerate contrasts); `code/Ladder/ladder_lib.py` (`starting_population_size = 500`) |
| 3 | **The Probe–Payoff Inequality is rejected — but largely by our own specification.** 31 of 31 violations come from a hindsight policy charged nothing. Restricted to admissible, in-domain cells the rate falls 96.9% → 7.7%. | `code/reproduce_table2.py`; `results/ladder_analysis.json` → `C_PAY` |

### Verdict chain (all read from artifacts, none retyped)

| Study | Verdict | Artifact |
|---|---|---|
| Phase 0 | `PARTIAL` | `results/phase0_verdict.json` |
| Phase 1 | `NULL` | `results/phase1_verdict.json` |
| Phase 2 | `REFUSED` (Phase 1 overlap gate did not pass) | `results/phase2_analysis.json` |
| Phase 3 | no verdict; stress analysis `NULL-ROBUST` | `results/phase3_stress_analysis.json` |
| Controller (exploratory) | `CONTROLLER-FREE-POSITIVE` | `results/CONTROLLER_RESULTS.md` |
| **Study 6 (ladder)** | **`THEORY-FAILS`** | `results/ladder_analysis.json` |
| **Study 7 (payoff2)** | **`PAYOFF-BOUND-FAILS`** | `results/payoff2_analysis.json` |

---

## 2. Environment

Two specs are provided. **The pins are load-bearing, not preferences.**

```bash
# CPU: analysis, figures, the notebook, the paper
conda env create -f environment/environment.yml

# GPU: re-running sweeps (needs CUDA)
conda env create -f environment/environment-gpu.yml
conda activate mosaic-gpu
```

| Pin | Why it cannot move |
|---|---|
| `scikit-learn==1.2.2` | On ≥1.3 the TDC `drd2`, `jnk3` and `gsk3b` pickles load **without error** and return `0.0` for every molecule. Three of nine oracles die silently and the run still completes. |
| `PyTDC==1.1.15` | A version change moves top-10 rank correlation to 0.769/0.701 and makes one oracle's top ten *anti*-correlated. The root `environment.yml` says `>=0.4.1`, which is wrong; the GPU spec corrects it. |
| `numpy==1.26.4` | scikit-learn 1.2.2 requires numpy < 2. |

Reproducing the **analysis, figures, notebook and paper** needs none of the
oracles, so a plain scientific-Python environment (numpy, scipy, pandas,
matplotlib) is sufficient for everything in §3.

---

## 3. Reproducing the results

Run from this directory. Nothing below launches a sweep or touches a GPU.

```bash
# (a) the post-hoc decomposition of C_PAY -- Table 2 of the paper.
#     Cross-checks row 1 against the frozen analysis and asserts equality.
python code/reproduce_table2.py

# (b) the paper's five vector figures, from the frozen result files only
python code/make_paper_figures.py          # -> paper/figures/*.pdf

# (c) the paper
cd paper && pdflatex Paper && bibtex Paper && pdflatex Paper && pdflatex Paper

# (d) the test suite that does not need oracles
python code/tests/test_payoff2.py          # 23 assertions
```

### The notebook

`notebooks/MOSAIC_final_analysis_executed.ipynb` carries the outputs from the
run that produced the reported numbers. It locates its data root by walking up
from the working directory for a folder containing `src/`, so run it from
`notebook_inputs/`:

```bash
cp notebooks/MOSAIC_final_analysis_executed.ipynb notebook_inputs/
cd notebook_inputs
jupyter nbconvert --to notebook --execute --inplace MOSAIC_final_analysis_executed.ipynb
```

**Verified:** executed end-to-end this way on 2026-12-01, exit 0, 13/13 code
cells, no error outputs. See `HANDOFF_STATUS.md` §2.

### Re-running the sweeps (expensive, GPU)

Only if you are extending the study. `code/Ladder/remote/run_all_remote.sh` is
the unattended pipeline; `monitor.sh` reports progress. A full 135-cell sweep
took 14–90 CPU-hours per backbone (`results/RUN_MANIFEST.md`). **Do not launch
this to reproduce the reported numbers** — the analysis outputs are included
and are sufficient.

---

## 4. Layout

```
research_handoff/
├── README.md                  this file
├── HANDOFF_STATUS.md          verification, gaps, next steps  <- READ FIRST
├── INVENTORY.md               every file: origin, purpose, format, role
├── paper/
│   ├── Paper.tex / Paper.pdf  the ICML-format paper (9 pp: 8 body + refs)
│   ├── Paper.bib              20 references, each verified
│   ├── figures/*.pdf          5 vector figures, generated from results/
│   └── icml2026.{sty,bst}     official ICML 2026 style files
├── notebooks/                 the executed final-analysis notebook
├── notebook_inputs/           a standalone data root so the notebook runs here
├── code/
│   ├── Ladder/                the study's own analysis and runners
│   ├── src/                   phase libraries the backbones live in
│   ├── tests/                 six test suites
│   ├── make_paper_figures.py  figures from frozen results
│   └── reproduce_table2.py    the C_PAY decomposition
├── preregistrations/          three frozen rules (SHA-256 verified at analysis)
├── results/                   analysis outputs, verdicts, logs, manifest
├── figures/                   the project's own PNG figures
├── environment/               two conda specs
└── data/DATA.md               oracles, starting pool, and the missing raw runs
```

---

## 5. Known limitations

Stated at length in `HANDOFF_STATUS.md` §4 and in the paper's §7. The short
version:

1. **One backbone is absent.** `genetic_gfn` produced 0 of 135 cells (import
   failure). Its absence was *pre-declared* in the frozen rule, so no criterion
   was re-scoped around it — but a claim about "backbones" resting on four of
   five is weaker than one resting on five.
2. **Nine oracles, not PMO's 23.** The noise floor scales as `σ_O/√n`, so this
   design's floor is roughly 1.6× higher than the full suite's.
3. **`C_PAY` is mis-specified and frozen.** It tests a claim about *admissible*
   selectors against a policy defined to be inadmissible. This cannot be fixed
   by editing — it needs a new pre-registration.
4. **Raw trajectories for two backbones are not in this package** (size). See
   `data/DATA.md`.
5. **The paper is not submission-ready.** It says so itself, in §7.

---

## 6. Rules this project runs under

These are not style preferences; they are why the results can be trusted.

- **Never adjust a criterion, α, feature list, oracle set, seed set or budget to
  change a verdict.** The `THEORY-FAILS` verdict stands even though the
  criterion that produced it is mis-specified. The decomposition in
  `code/reproduce_table2.py` is reported as *diagnosis*, and the verdict is
  unchanged under all three of its specifications.
- **The pre-registrations are frozen.** A SHA-256 mismatch refuses a verdict.
  That refusal is the mechanism working, not a bug to route around.
- **Report only numbers that appear in command output.** If a stage failed or
  was skipped, it is reported as failed or skipped.
