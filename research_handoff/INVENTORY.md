# Artifact inventory

Every file in this package: where it came from, what it is for, its format, and
its role in the workflow.

**Provenance key** — `FROZEN` committed before any result existed ·
`GENERATED` produced by a command, from frozen inputs · `SOURCE` project code ·
`NEW` written during this handoff · `VENDORED` third-party, unmodified.

---

## Top level

| File | Prov. | Format | Purpose / role |
|---|---|---|---|
| `README.md` | NEW | md | Overview, environment, how to run everything |
| `HANDOFF_STATUS.md` | NEW | md | Deliverables checklist, verification performed, gaps, next steps |
| `INVENTORY.md` | NEW | md | This file |

## `paper/` — the manuscript

| File | Prov. | Format | Purpose / role |
|---|---|---|---|
| `Paper.tex` | NEW | LaTeX | The paper. Built on the official ICML 2026 class. |
| `Paper.pdf` | GENERATED | PDF | Compiled output, 9 pp (8 body + references). Clean: 0 overfull boxes, 0 undefined references, 0 missing citations. |
| `Paper.bib` | NEW | BibTeX | 20 references. Each venue/year checked; see HANDOFF_STATUS §2.5. |
| `Paper.bbl` | GENERATED | BibTeX out | Needed for submission to venues that do not run BibTeX. |
| `icml2026.sty`, `icml2026.bst` | VENDORED | LaTeX | Official ICML 2026 style, downloaded from `media.icml.cc`. Unmodified. |
| `algorithm.sty`, `algorithmic.sty`, `fancyhdr.sty` | VENDORED | LaTeX | Shipped inside the official ICML bundle. Unmodified. |
| `figures/fig1_resolution_map.pdf` | GENERATED | vector PDF | Contrasts resolved per (backbone, budget). **The paper's central object.** From `results/ladder_analysis.json` → `C_RES`. |
| `figures/fig2_budget_curves.pdf` | GENERATED | vector PDF | `A_fix(B)` per backbone with the AICc-selected family. From `C_SHAPE`. |
| `figures/fig3_probe_payoff.pdf` | GENERATED | vector PDF | Ceiling vs displacement, 32 bound cells. From `C_PAY.cells`. |
| `figures/fig4_resolution_floor.pdf` | GENERATED | vector PDF | Observed effect vs MDD, 72 contrasts. From `C_FLOOR`. |
| `figures/fig5_pipeline.pdf` | GENERATED | vector PDF | Data-flow schematic: one run → exact truncation → six budgets → criteria. |

All five are produced by `code/make_paper_figures.py` and contain no number
that is not read from a result file.

## `notebooks/` and `notebook_inputs/`

| File | Prov. | Format | Purpose / role |
|---|---|---|---|
| `notebooks/MOSAIC_final_analysis_executed.ipynb` | GENERATED | ipynb 4.5 | The final analysis, carrying the outputs of the run that produced the reported numbers. 25 cells (13 code, 12 markdown); all 13 executed in order 1–13; 0 error outputs. Absolute paths appear only in *printed output*, as execution provenance — the source uses portable root discovery. |
| `notebook_inputs/src/README.md` | NEW | md | Marker only. The notebook finds its root by walking up for a folder containing `src/`. |
| `notebook_inputs/Phase 0…3/`, `Controller/` | FROZEN + GENERATED | json, csv, md | Exactly the artifacts the notebook reads, at the relative paths it expects, so it runs standalone from this package. |
| `notebook_inputs/figures_final/*.png` | GENERATED | PNG | Figures the notebook writes (1–3) and displays (4–6). |

## `code/`

| File | Prov. | Format | Purpose / role |
|---|---|---|---|
| `make_paper_figures.py` | NEW | py | Builds the five paper figures from frozen results. Palette validated (all checks pass). |
| `reproduce_table2.py` | NEW | py | Reproduces Table 2, the `C_PAY` decomposition, and **asserts** row 1 equals the frozen analysis exactly. |
| `Controller/controller_grid.csv` | GENERATED | CSV | 192 rows: 6 policies × 32 (backbone, budget, probe) cells, with measured cost, gross, net and CIs. The measured side of `C_PAY`. |
| `Ladder/analyze_ladder.py` | SOURCE | py | Computes `C_RES`, `C_SHAPE`, `C_PAY`, `C_SCALE`, `C_FLOOR` and emits the verdict. Verifies the pre-registration hash first. |
| `Ladder/analyze_payoff2.py` | SOURCE | py | Study 7: the confirmatory and the prospective payoff-bound criteria. |
| `Ladder/theory.py` | SOURCE | py | The displacement/ceiling/margin algebra. Pure numpy+scipy; no oracles. |
| `Ladder/ladder_lib.py` | SOURCE | py | Backbone implementations and configs. **`starting_population_size = 500` here is the mechanism behind the initialization floor.** |
| `Ladder/run_ladder.py` | SOURCE | py | The sweep driver; exact-truncation ladder. |
| `Ladder/ladder_report.py`, `make_figure.py` | SOURCE | py | Render `LADDER_RESULTS.md` and the project's own fig6. |
| `Ladder/build_prereg*.py` | SOURCE | py | Generate the frozen rules. **Do not re-run** — that would break the hashes. |
| `Ladder/remote/*` | SOURCE | py, sh, md | GPU pipeline: LM-backbone runner with a preflight that refuses the swap-thrashing failure, the `genetic_gfn` adapter, the unattended driver, and a progress monitor. |
| `src/phase0_lib.py`, `phase0_source.py` | SOURCE | py | The backbones themselves, shared across all phases. Device selection is automatic (`cuda` if available). |
| `src/phase1_lib.py`, `phase2_lib.py`, `phase3_lib.py` | SOURCE | py | Earlier phases' libraries, for context and for the notebook's provenance checks. |
| `src/build_notebook.py` | SOURCE | py | Generates `.ipynb` from `phase0_source.py`. |
| `tests/test_ladder.py` | SOURCE | py | 49 assertions incl. exact-truncation equality to 1e-10. **Needs oracles** (runs a real optimization). |
| `tests/test_payoff2.py` | SOURCE (edited) | py | 23 assertions. Pure math + JSON; **no oracles needed**. Updated 2026-12-01 for the four-backbone counts — see HANDOFF_STATUS §2.3. |
| `tests/test_core.py`, `test_phase1/2/3.py` | SOURCE | py | The earlier phases' suites. |

## `preregistrations/` — frozen rules

| File | Prov. | Format | Purpose / role |
|---|---|---|---|
| `preregistration.json` | FROZEN | json | The Phase 0–3 chain's rule. SHA-256 `fca4982097668bd9…` |
| `preregistration_ladder.json` | FROZEN | json | Study 6. Criteria, thresholds, design, declared modal outcome `LADDER-NULL-PERSISTS`, and the advance declaration that `genetic_gfn` is `NOT RUN`. SHA-256 `5d915ce6f39bd20b…` |
| `preregistration_payoff2.json` | FROZEN | json | Study 7. Separates the confirmatory restatement from the predictive criterion. SHA-256 `2e3e491dfc4c56f6…` |

These are verified at analysis time. A mismatch refuses a verdict. **Never edit
or regenerate them.**

## `results/` — the evidence

| File | Prov. | Format | Purpose / role |
|---|---|---|---|
| `ladder_analysis.json` | GENERATED | json | **The primary artifact.** Every Study 6 number in the paper is read from here: `C_RES.cells`, `C_SHAPE.{per_backbone,curves}`, `C_PAY.cells`, `C_SCALE.per_backbone`, `C_FLOOR.contrasts`, `verdict`. |
| `payoff2_analysis.json` | GENERATED | json | Study 7, incl. `C_PAY2_PROSPECTIVE` — the one criterion that could not be tuned in hindsight. It is now evaluable and failed (2/13 = 0.154). |
| `LADDER_RESULTS.md` | GENERATED | md | Human-readable rendering of the above. Recomputes nothing. |
| `ladder_cells.csv` | GENERATED | CSV | Per-cell scores across the ladder — the tidy table behind every criterion. |
| `ladder_curves.csv` | GENERATED | CSV | The fitted `A_fix(B)` curves. |
| `RUN_MANIFEST.md` | GENERATED | md | What actually ran: 540/675 cells, per-backbone wall-clock, environment versions, verdicts, stage-log listing. |
| `phase0_verdict.json` | GENERATED | json | `PARTIAL` |
| `phase1_verdict.json` | GENERATED | json | `NULL` |
| `phase2_analysis.json` | GENERATED | json | `REFUSED` — the Phase 1 overlap gate did not pass (observed 0.0389 against a frozen 1e-6 tolerance). |
| `phase3_stress_analysis.json` | GENERATED | json | `NULL-ROBUST`. The main Phase 3 reached no verdict. |
| `CONTROLLER_RESULTS.md`, `controller_results.json`, `preregistration_controller.json`, `controller_lib.py` | FROZEN + GENERATED | md, json, py | The exploratory controller study supplying `C_PAY`'s measured side. Verdict `CONTROLLER-FREE-POSITIVE`: the idea works and costs ~10× what it returns. |
| `stage_logs/*.log` | GENERATED | text | Raw stdout of every pipeline stage. `genetic_gfn.log` carries the verbatim import refusal; `reinvent.log` and `augmented_memory.log` carry per-cell timing. |

## `figures/` — the project's own PNGs

`fig1_resolution_forest`, `fig2_variance_decomposition`, `fig3_pr171_divergence`
(written by the notebook), `fig4_controller_bound`, `fig5_controller` (the
controller study), `fig6_ladder_probe_payoff` (`code/Ladder/make_figure.py`).
Raster; the paper uses the vector set in `paper/figures/` instead.

## `environment/`

| File | Prov. | Format | Purpose / role |
|---|---|---|---|
| `environment.yml` | SOURCE | YAML | The CPU environment. **Note:** says `PyTDC>=0.4.1`, which is a hazard — see `data/DATA.md`. |
| `environment-gpu.yml` | SOURCE | YAML | The GPU environment. Versions read via `importlib.metadata` from the interpreter that produced the records. Pins `PyTDC==1.1.15` exactly. `pytorch-cuda` is the only line meant to change per driver. |

## `data/`

| File | Prov. | Format | Purpose / role |
|---|---|---|---|
| `DATA.md` | NEW | md | Oracle/pool/prior acquisition, licences, version hazards, and the exact location of the raw trajectories not shipped here. |
