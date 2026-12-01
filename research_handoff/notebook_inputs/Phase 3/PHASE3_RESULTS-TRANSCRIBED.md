# Phase 3 — Pareto-Front Selection: results, transcribed

> [!CAUTION]
> ## This is not the authoritative results document
>
> This file is a **transcription of `Phase 3/PHASE3_RESULTS-1.pdf`**, made on 2026-11-28 on a
> machine that holds none of the run artefacts. Every figure below was read out of that PDF.
> Nothing here was recomputed, and nothing here could be verified.
>
> **The authoritative document is `Phase 3/PHASE3_RESULTS.md` on the run machine**, 3.0 KB,
> `sha256 731c78689fd4f437…`, listed in the PDF's own artifact inventory. It is not in this
> repository. This file deliberately does **not** take that name, so that copying the real one
> across cannot silently overwrite a transcription or be overwritten by one. When the real file
> arrives, prefer it and delete this.

| | |
|---|---|
| Source | `Phase 3/PHASE3_RESULTS-1.pdf` (121,869 bytes, dated 2026-11-23 08:30) |
| PDF generated | 2026-11-23 03:31:40 by `Phase 3/analysis/phase3_report.py` |
| PDF's own provenance claim | "Every number below is read from `phase3_analysis.json`; nothing is recomputed in this script." |
| Transcribed | 2026-11-28 |
| Status | **incomplete — no verdict** |
| Verifiable here? | **No.** See "Why nothing here is auditable" below. |

---

## 1. Status: incomplete

The phase did not run to a verdict. The blockers, verbatim from the analysis output:

```
no Phase 3 records on disk: Stage B has not run
arms absent from the records: anchor, control, treatment -- the criteria
that need them cannot be evaluated
```

## 2. What exists

| | |
|---|---|
| Records on disk | **0** (0 ok, 0 error) |
| Rows in the analysis frame | **0** |
| Arms present | none |
| Arms missing | `anchor`, `control`, `treatment` |
| Oracles present | 0 |

Independently confirmed in this repository on 2026-11-28: `results/` is empty, no
`results/runs_phase3/` exists, and `Phase 3/landscape_phase3.ipynb` has **0 of 15 code cells
executed** (no `execution_count`, no outputs).

## 3. The pre-registered rule — still unfrozen

| field | value |
|---|---|
| status | **unfrozen** |
| sha256 | `None` |
| `delta_p` | `None` |
| `eps_q` | **0.14** |
| `seeds` | `None` |
| budget | 1000 |
| setting | `explore_mid` |
| `declared_modal_outcome` | `PARETO-TRADES` |

The PDF's own gloss: *"The pre-registration is unfrozen. A Stage B result is only interpretable
against a frozen rule committed before the runs existed."*

Metrics: `auc_top10`, `hypervolume`, `front_size` (`sha256 23da90ebdbd78706…`), F bound ±0.25,
`n_boot` 10000.

## 4. Gates — this part passed

Reproduction gate: **9 oracles surviving**, `enough=True`, components `sha256 88e9c33ce6b2dca1…`
(the floor is 5).

Surviving: `amlodipine_mpo`, `fexofenadine_mpo`, `median1`, `median2`, `osimertinib_mpo`,
`perindopril_mpo`, `ranolazine_mpo`, `sitagliptin_mpo`, `zaleplon_mpo`.

## 5. Stage A — the pilot. This is the phase's only result

| field | value |
|---|---|
| `resolvable` | **False** |
| `exploratory` | True |
| `delta_p` | `None` |
| `seeds` | `None` |

Ruling, verbatim:

```
UNRESOLVABLE: candidate delta_P=0.019 falls below the resolution floor 0.14;
no margin is testable at 95%
```

`eps_q` is fixed by spec §6.2 and is not a pilot output.

### 5.1 What the ruling does and does not say

This is a **pre-registered stop condition firing**, not a malfunction. Design §6.6: *"Before
Stage B: Stage A shows the available effect unresolvable at 30 seeds (then Phase 3 reports the
pilot as a measurement and does not spend the sweep)."* Not running the 810-run sweep was correct.

Two limits on how far the number can be pushed, both from `scripts/phase3_pilot.py`:

1. The pilot used **3 oracles** (`median1`, `fexofenadine_mpo`, `osimertinib_mpo` — 2, 3 and 4
   components). Its own docstring: *"with 3 oracles the effect is not estimated, only used to set
   margins."*
2. `exploratory: True`. It reaches no verdict by construction.

So `delta_P = 0.019` is a **threshold-setting input that came out below the testable floor**. It
is not an effect-size estimate, and must not be reported as one.

### 5.2 Derived arithmetic — computed during transcription, NOT from the PDF

Everything in this subsection is my own arithmetic from constants in `scripts/phase3_pilot.py`.
It is flagged separately because the PDF does not contain it.

`DELTA_P_FRACTION = 0.5` (line 66) and `delta_p = DELTA_P_FRACTION * gain` (line 176), so the
pilot's hypervolume contrast back-solves to **gain ≈ 0.038 z** — roughly 7× below the 0.14 floor.
Note `gain = min(conservative_midpoint, point_estimate)`, so 0.038 is already the pessimistic of
two candidates, not a point estimate.

The floor is itself a function of seed count — `1.645 · sqrt(2 / (n_seeds · n_oracles))`
(line 65, spec §6.6 ruling 4), so it falls as seeds rise:

| seeds/cell | floor | Stage B runs |
|---:|---:|---:|
| 20 | 0.1734 | 540 |
| 30 (pre-registered) | 0.1416 | 810 |
| 45 | 0.1156 | 1,215 |
| 100 | 0.0775 | 2,700 |
| 500 | 0.0347 | 13,500 |

Solving for a floor of 0.019 gives **≈1,666 seeds per cell, ≈44,975 Stage B runs** at 1,000 oracle
calls each. The effect is therefore not reachable by this design at any practical seed count.

### 5.3 The power scan never ran

`choose_thresholds` returns at the floor check, one step before `_scan`. So the open ε_Q question
carried into this phase — whether Q has power at 20, 30 or 45 seeds — **was never exercised**. The
binding constraint turned out to be δ_P, not ε_Q.

## 6. Criteria

| criterion | metric | result |
|---|---|---|
| **F** — reimplementation fidelity (halting) | `anchor` vs `control` | **Not evaluated** — needs anchor and control rows |
| **P** — hypervolume | treatment − control ≥ `delta_p` | **Not evaluated** |
| **Q** — `auc_top10` | control − treatment ≤ `eps_q` | **Not evaluated** |

## 7. Verdict

**No verdict.** The PDF's own wording: *"A verdict needs Stage B rows for all three arms and a
frozen `delta_p`. Reporting one without those would be reporting a number no command produced."*

No figures were produced. No CSVs were produced.

## 8. Environment, as recorded in the PDF

| component | version |
|---|---|
| python | 3.11.18 |
| platform | Windows-10-10.0.26300-SP0 |
| numpy | 1.26.4 |
| pandas | 3.0.6 |
| scikit-learn | **1.2.2** |

The scikit-learn pin held, so the `drd2`/`jnk3` tripwire was honoured. `pandas 3.0.6` is a major
version; Phase 2 §7 does not record a pandas version, so no comparison across phases is possible
from what is in this repository.

## 9. Why nothing here is auditable

Every artefact the PDF's appendix cites is **absent from this repository** (checked 2026-11-23 and
again 2026-11-28, unchanged):

| file | size | sha256 | here? |
|---|---|---|---|
| `Phase 3/phase3_analysis.json` | 2.6 KB | `d3d9f9990544e82e…` | missing |
| `Phase 3/phase3_pilot.json` | 920 B | `faddcf7198704104…` | missing |
| `Phase 3/phase3_reproduction_gate.json` | 354 B | `215795f6473cded7…` | missing |
| `Phase 3/PHASE3_RESULTS.md` | 3.0 KB | `731c78689fd4f437…` | missing |
| `logs/phase3_pilot_20261123_023743.log` | 772 B | run log | missing |
| `logs/phase3_pilot_20261123_025936.log` | 1.7 KB | run log | missing |
| `logs/phase3_pilot_20261123_031653.log` | 4.2 KB | run log | missing |
| `Phase 3/analysis/phase3_report.py` | — | — | missing |

Three pilot logs at 02:37, 02:59 and 03:16 indicate **three pilot invocations**. Which one the
reported numbers came from cannot be determined without the logs.

Copy those eight paths into this repository and the result becomes checkable. Until then this
document is a rendering of evidence that exists on one machine.

## 10. What is still not built

From the merge commit `12a3064`: Tasks 3, 6 (tests) and 7 are undone, and Task 5's scoped
re-review was never dispatched. `run_sweep3` refuses to start while the pre-registration is
unfrozen, which is the designed safety, not an obstacle to route around.
