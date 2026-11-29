# Phase 3 — Pareto-Front Selection vs Scalarized Selection: Results

*Generated 2026-11-23 03:31:40 by `Phase 3/analysis/phase3_report.py`. Every number below is read from `phase3_analysis.json`; nothing is recomputed in this script.*

## Status: incomplete

This phase did not run to a verdict. What blocked it, verbatim from the analysis output:

- no Phase 3 records on disk: Stage B has not run
- arms absent from the records: anchor, control, treatment -- the criteria that need them cannot be evaluated

## 1. What exists

- records on disk: **0** (0 ok, 0 error)
- rows in the analysis frame: **0**
- arms present: none
- <span class="missing">arms missing: anchor, control, treatment</span>
- oracles present: 0

## 2. The pre-registered rule

| field | value |
|---|---|
| `status` | unfrozen |
| `sha256` | None |
| `delta_p` | None |
| `eps_q` | 0.14 |
| `seeds` | None |
| `budget` | 1000 |
| `setting` | explore_mid |
| `declared_modal_outcome` | PARETO-TRADES |

> The pre-registration is **unfrozen**. A Stage B result is only interpretable against a frozen rule committed before the runs existed.

Metrics: `auc_top10`, `hypervolume`, `front_size` (sha256 `23da90ebdbd78706...`), F bound ±0.25, n_boot 10000.

## 3. Gates

Reproduction gate: **9 oracle(s) surviving**, `enough=True`, components sha256 `88e9c33ce6b2dca1...`

Surviving: `amlodipine_mpo`, `fexofenadine_mpo`, `median1`, `median2`, `osimertinib_mpo`, `perindopril_mpo`, `ranolazine_mpo`, `sitagliptin_mpo`, `zaleplon_mpo`

## 4. Stage A — the pilot

| field | value |
|---|---|
| `resolvable` | False |
| `exploratory` | True |
| `delta_p` | None |
| `seeds` | None |
| `seed_ruling` | UNRESOLVABLE: candidate delta_P=0.019 falls below the resolution floor 0.14; no margin is testable at 95% |

`eps_q` is fixed by spec section 6.2 and is **not** a pilot output.

## 5. Criteria

### Criterion F — reimplementation fidelity (halting)

<span class="missing">Not evaluated</span> — needs `anchor` and `control` rows.

### Criterion P — hypervolume: treatment − control ≥ delta_p

<span class="missing">Not evaluated.</span>

### Criterion Q — auc_top10: control − treatment ≤ eps_q

<span class="missing">Not evaluated.</span>

## 6. Verdict

<span class="missing">No verdict.</span> A verdict needs Stage B rows for all three arms and a frozen `delta_p`. Reporting one without those would be reporting a number no command produced.

## 9. Figures

<span class="missing">No figures.</span> Run `phase3_figures.py`.

## 10. Data tables

<span class="missing">No CSVs.</span> Run `phase3_analysis.py`.

## 11. Environment

| component | version |
|---|---|
| python | 3.11.18 |
| platform | Windows-10-10.0.26300-SP0 |
| numpy | 1.26.4 |
| pandas | 3.0.6 |
| sklearn | 1.2.2 |

## Appendix — artifact inventory

| file | size | sha256 |
|---|---|---|
| `Phase 3/phase3_analysis.json` | 2.6 KB | `d3d9f9990544e82e...` |
| `Phase 3/phase3_pilot.json` | 920 B | `faddcf7198704104...` |
| `Phase 3/phase3_reproduction_gate.json` | 354 B | `215795f6473cded7...` |
| `Phase 3/PHASE3_RESULTS.md` | 3.0 KB | `731c78689fd4f437...` |
| `logs/phase3_pilot_20261123_023743.log` | 772 B | run log |
| `logs/phase3_pilot_20261123_025936.log` | 1.7 KB | run log |
| `logs/phase3_pilot_20261123_031653.log` | 4.2 KB | run log |
