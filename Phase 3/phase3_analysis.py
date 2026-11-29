#!/usr/bin/env python
"""Phase 3 post-sweep analysis.

Every number comes from the frozen modules (`phase3_lib`, `phase3_stats`,
`phase2_stats`). Nothing is recomputed by hand here, and nothing is invented when a
stage is missing: absent inputs produce explicit nulls plus a `blocked_on` note.

Writes:
    Phase 3/phase3_analysis.json      every number this phase reports
    Phase 3/phase3_run_manifest.csv   one row per record on disk, errors included
    Phase 3/phase3_cells.csv          per (oracle, arm) cell means
    Phase 3/phase3_frame.csv          the analysis frame, one row per ok run
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("LCE_ROOT", Path(__file__).resolve().parents[2])).resolve()
os.environ["LCE_ROOT"] = str(ROOT)
os.environ.setdefault("MPLBACKEND", "Agg")
for p in (str(ROOT / "src"), str(ROOT / "vendor" / "mol_opt")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import phase3_lib as L                  # noqa: E402
import phase3_stats as P3St             # noqa: E402

PHASE3 = ROOT / "Phase 3"
OUT: dict = {"phase": 3, "blocked_on": []}


def note(msg: str) -> None:
    print(f"  note: {msg}")
    OUT["blocked_on"].append(msg)


# ------------------------------------------------------------------ provenance
import platform                         # noqa: E402
import sklearn                          # noqa: E402

OUT["environment"] = {
    "python": platform.python_version(), "platform": platform.platform(),
    "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
}
OUT["prereg"] = {
    "status": L.prereg3_status(), "sha256": L.PREREG3_SHA256,
    "delta_p": L.PREREG3["delta_p"], "eps_q": L.PREREG3["eps_q"],
    "seeds": L.PREREG3["seeds"], "budget": L.PREREG3["budget"],
    "setting": L.PREREG3["setting"], "declared_modal_outcome": L.PREREG3["declared_modal_outcome"],
    "held_out_oracles": L.PREREG3.get("held_out_oracles"),
}
OUT["metrics"] = {"names": list(P3St.METRICS), "sha256": P3St.metrics_hash3(),
                  "arms": list(P3St.ARMS), "f_bound": P3St.F_BOUND, "n_boot": P3St.N_BOOT}
print(f"  prereg {OUT['prereg']['status']}   metrics {OUT['metrics']['sha256'][:16]}...")

if L.GATE3_PATH.exists():
    OUT["reproduction_gate"] = json.loads(L.GATE3_PATH.read_text())
    print(f"  gate: {len(OUT['reproduction_gate'].get('surviving', []))} surviving oracles")
else:
    OUT["reproduction_gate"] = None
    note(f"{L.GATE3_PATH.name} missing: the reproduction gate has not run")

OUT["pilot"] = json.loads(L.PILOT_PATH.read_text()) if L.PILOT_PATH.exists() else None
if OUT["pilot"] is None:
    note(f"{L.PILOT_PATH.name} missing: Stage A has not run, so delta_p has no source")

# ---------------------------------------------------------------- the records
records = L.load_results3()
print(f"  loaded {len(records)} Phase 3 record(s) from {L.RUNS3_DIR}")
OUT["n_records"] = len(records)

if records:
    man = pd.DataFrame([{k: r.get(k) for k in
                         ("oracle", "arm", "seed", "setting", "budget", "status", "error",
                          "elapsed_s", "steps", "selection", "n_fallback_generations",
                          "prereg_sha256")} for r in records])
    man = man.sort_values(["oracle", "arm", "seed"], kind="stable")
    man.to_csv(PHASE3 / "phase3_run_manifest.csv", index=False)
    OUT["n_ok"] = int((man["status"] == "ok").sum())
    OUT["n_error"] = int((man["status"] != "ok").sum())
    OUT["errors"] = [{"oracle": r.oracle, "arm": r.arm, "seed": r.seed, "error": r.error}
                     for r in man[man["status"] != "ok"].itertuples()]
    OUT["arms_present"] = sorted(man["arm"].dropna().unique().tolist())
    OUT["oracles_present"] = sorted(man["oracle"].dropna().unique().tolist())
    OUT["wall_clock_s"] = float(man["elapsed_s"].fillna(0).sum())
    print(f"  {OUT['n_ok']} ok, {OUT['n_error']} error; arms {OUT['arms_present']}")
    for e in OUT["errors"][:5]:
        print(f"    error {e['oracle']}/{e['arm']}/seed{e['seed']}: {e['error']}")
else:
    OUT.update({"n_ok": 0, "n_error": 0, "errors": [], "arms_present": [],
                "oracles_present": [], "wall_clock_s": 0.0})
    note("no Phase 3 records on disk: Stage B has not run")

# ------------------------------------------------------------ the analysis frame
DF = L.analysis_frame3(records) if records else pd.DataFrame()
OUT["n_rows"] = int(len(DF))
if len(DF):
    DF.to_csv(PHASE3 / "phase3_frame.csv", index=False)
    cells = (DF.groupby(["oracle", "arm"])[list(P3St.METRICS)]
               .agg(["mean", "std", "count"]).round(6))
    cells.to_csv(PHASE3 / "phase3_cells.csv")
    OUT["arm_means"] = {a: {m: float(v) for m, v in
                            DF[DF["arm"] == a][list(P3St.METRICS)].mean().items()}
                        for a in sorted(DF["arm"].unique())}
    print("\n  per-arm means:")
    print(DF.groupby("arm")[list(P3St.METRICS)].mean().round(4).to_string())
else:
    OUT["arm_means"] = {}

# -------------------------------------------------------------------- criteria
missing_arms = [a for a in P3St.ARMS if a not in OUT["arms_present"]]
OUT["missing_arms"] = missing_arms
if missing_arms:
    note(f"arms absent from the records: {', '.join(missing_arms)} -- "
         f"the criteria that need them cannot be evaluated")

CF = CP = CQ = V = None
if len(DF) and not missing_arms:
    CF = P3St.criterion_F(DF)
    print(f"\n  Criterion F: passes={CF['passes']} width={CF['width']:.4f} "
          f"bound=+/-{P3St.F_BOUND}")
    for m, r in CF["per_metric"].items():
        print(f"    {m:14s} CI [{r['lo']:+.4f}, {r['hi']:+.4f}] inside={r['inside']}")
elif len(DF):
    note("Criterion F needs both `anchor` and `control`")

if len(DF) and not missing_arms and L.PREREG3["delta_p"] is not None:
    CP = P3St.criterion_P(DF, L.PREREG3["delta_p"])
    CQ = P3St.criterion_Q(DF, L.PREREG3["eps_q"])
    V = P3St.phase3_verdict(CP, CQ, CF, df=DF)
    print(f"  Criterion P: diff={CP['diff']:+.4f} rate={CP['rate']:.4f} passes={CP['passes']}")
    print(f"  Criterion Q: diff={CQ['diff']:+.4f} rate={CQ['rate']:.4f} passes={CQ['passes']}")
    print(f"\n  VERDICT: {V['verdict']}\n    {V['consequence']}")

    held = DF[DF["oracle"].isin(L.PREREG3.get("held_out_oracles") or [])]
    if len(held):
        OUT["held_out"] = {
            "n_rows": int(len(held)),
            "P": P3St.criterion_P(held, L.PREREG3["delta_p"]),
            "Q": P3St.criterion_Q(held, L.PREREG3["eps_q"]),
        }
        print(f"  held-out {len(held)} rows: P passes={OUT['held_out']['P']['passes']} "
              f"Q passes={OUT['held_out']['Q']['passes']}")
elif len(DF) and L.PREREG3["delta_p"] is None:
    note("delta_p is null: criteria P and Q have no threshold, so there is no verdict")

OUT["criterion_F"], OUT["criterion_P"], OUT["criterion_Q"], OUT["verdict"] = CF, CP, CQ, V

# ----------------------------------------------------------------------- write
out_path = PHASE3 / "phase3_analysis.json"
out_path.write_text(json.dumps(OUT, indent=1, sort_keys=True, default=float) + "\n")
print(f"\n  wrote {out_path.relative_to(ROOT)}")
for f in ("phase3_run_manifest.csv", "phase3_cells.csv", "phase3_frame.csv"):
    p = PHASE3 / f
    if p.exists():
        print(f"  wrote Phase 3/{f}")
if OUT["blocked_on"]:
    print(f"\n  {len(OUT['blocked_on'])} thing(s) blocked a full analysis; "
          f"they are listed in phase3_analysis.json under `blocked_on`.")
