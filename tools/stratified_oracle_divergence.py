#!/usr/bin/env python
"""Stratified version divergence for the PR-#171 isomer oracles.

    python tools/stratified_oracle_divergence.py --smiles-file mols.txt

WHY A SECOND SCRIPT. `check_isomer_oracle_versions.py` reports one aggregate per oracle. On
ZINC-250k that aggregate is MISLEADING: Spearman came out 0.993 / 0.972, which reads as "ranking
preserved, threat cosmetic". It is not. ~96% of ZINC molecules score below 0.2 on these oracles
and are rank-stable among themselves, and they drown the regime that matters.

An optimizer climbs INTO the high-scoring regime, and the project's primary metric is AUC-top-10,
which integrates the TOP TEN molecules. So this script bins by post-fix score and reports the
top-100 and top-10 separately. That is the comparison the metric actually makes.

Pre-fix = PyTDC < 0.3.7 behaviour, reachable as `*_prev` in any modern install (TDC PR #171 kept
it). Post-fix adds `Chem.AddHs` before the isomer formula comparison.

Reaches no verdict. Re-runs no sweep.
"""
import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# Phase 0 pre-registered these two as its `isomer` cluster (Phase 0/preregistration.json).
ORACLES = ["isomers_c7h8n2o2", "isomers_c9h10n2o2pf2cl", "isomers_c11h24"]
BINS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]


def rho(x, y):
    from scipy.stats import spearmanr
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    v = spearmanr(x, y).statistic
    return None if not np.isfinite(v) else round(float(v), 4)


def stats(a, b):
    d = np.abs(a - b)
    return {"n": int(len(a)), "frac_differ": round(float(np.mean(d > 1e-9)), 4),
            "mean_abs_diff": round(float(d.mean()), 6),
            "max_abs_diff": round(float(d.max()), 6),
            "mean_post_fix": round(float(a.mean()), 6),
            "mean_pre_fix": round(float(b.mean()), 6),
            "spearman": rho(list(a), list(b))}


def score(fn, smiles):
    out = []
    for s in smiles:
        try:
            out.append(float(fn(s)))
        except Exception:
            out.append(np.nan)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles-file", required=True)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--out", default=str(ROOT / "Phase 3" /
                                        "isomer_oracle_version_check-stratified.json"))
    ap.add_argument("--label", default="", help="what this molecule set is, for the record")
    a = ap.parse_args()

    smiles = [l.strip().split(",")[0].strip().strip('"')
              for l in Path(a.smiles_file).read_text().splitlines() if l.strip()]
    smiles = [s for s in smiles if s and not s.lower().startswith("smiles")][:a.limit]

    import tdc  # noqa: F401
    mod = __import__("tdc.chem_utils.oracle.oracle", fromlist=["x"])
    results = {}
    for name in ORACLES:
        try:
            new_fn, prev_fn = getattr(mod, name), getattr(mod, name + "_prev")
        except AttributeError as e:
            results[name] = {"reachable": False, "error": str(e)}
            print(f"{name}: UNREACHABLE ({e})")
            continue
        aa, bb = score(new_fn, smiles), score(prev_fn, smiles)
        ok = np.isfinite(aa) & np.isfinite(bb)
        aa, bb = aa[ok], bb[ok]

        entry = {"reachable": True, "overall": stats(aa, bb), "strata": {}, "top_k": {}}
        for lo, hi in BINS:
            sel = (aa >= lo) & (aa < hi)
            key = f"{lo:.1f}-{hi if hi <= 1 else 1.0:.1f}"
            entry["strata"][key] = stats(aa[sel], bb[sel]) if sel.sum() else {"n": 0}
        for k in (100, 10):
            if len(aa) >= k:
                idx = np.argsort(-aa)[:k]
                entry["top_k"][f"top_{k}"] = stats(aa[idx], bb[idx])
        results[name] = entry

        o = entry["overall"]
        print(f"\n=== {name} (n={o['n']}) ===")
        print(f"  OVERALL       frac_differ {o['frac_differ']:.4f}  "
              f"mean|d| {o['mean_abs_diff']:.5f}  spearman {o['spearman']}")
        for key, s in entry["strata"].items():
            if s["n"]:
                print(f"  score {key:<9} n={s['n']:<5} frac {s['frac_differ']:.4f}  "
                      f"mean|d| {s['mean_abs_diff']:.5f}  spearman {s['spearman']}")
        for key, s in entry["top_k"].items():
            print(f"  {key:<13} n={s['n']:<5} frac {s['frac_differ']:.4f}  "
                  f"mean|d| {s['mean_abs_diff']:.5f}  spearman {s['spearman']}")

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "what": "TDC PR #171 post-fix vs pre-fix (*_prev), stratified by post-fix score",
        "pr": "https://github.com/mims-harvard/TDC/pull/171",
        "molecule_source": a.smiles_file, "molecule_label": a.label,
        "n_molecules": len(smiles),
        "python": platform.python_version(), "platform": platform.platform(),
        "results": results,
        "reading": ("The OVERALL row is not the relevant one. Most molecules score near zero on "
                    "these oracles and are rank-stable among themselves, which inflates the "
                    "aggregate Spearman. AUC-top-10 integrates the top ten, so top_10 is the "
                    "comparison the primary metric makes."),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
