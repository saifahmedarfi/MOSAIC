#!/usr/bin/env python
"""Does TDC PR #171 change the oracles Phase 0's flip was built on?

    python tools/check_isomer_oracle_versions.py --smiles-file mols.txt
    python tools/check_isomer_oracle_versions.py            # built-in probe set

WHY. TDC PR #171 (merged 2022-08-26, in PyTDC >= 0.3.7) added `Chem.AddHs(test_mol)` inside
`Isomer_scoring.__call__` and fixed `smiles2formula`. It kept the OLD behaviour under `_prev`
names, so both versions are callable from ONE install -- PyTDC 0.3.6 does not need to exist.

Phase 0 pre-registered its `isomer` cluster as `isomers_c7h8n2o2` + `isomers_c9h10n2o2pf2cl`,
with winning settings `explore_low` vs `explore_mid`. That contrast is the flip that produced
`PARTIAL` and launched Phases 1-3. Both oracles are PR-#171-affected, as is `sitagliptin_mpo`.
PMO's published numbers came from 0.3.6 (pre-fix); this project ran PyTDC 1.1.15 (post-fix).

This script does not re-run any sweep and reaches no verdict. It answers one question: on real
molecules, do the two oracle versions return different numbers, and how different.

OUTPUT: a table to stdout and `Phase 3/isomer_oracle_version_check.json`.
Exit 0 always -- divergence is a finding, not an error.
"""
import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Oracles PR #171 touched. `via` says how the pre-fix version is reachable:
#   "registered"  -> Oracle(name=...), added to tdc/metadata.py by the PR
#   "import"      -> module attribute only; the PR did NOT register these names
AFFECTED = [
    ("isomers_c7h8n2o2",        "isomers_c7h8n2o2_prev",        "import",     "Phase 0 isomer cluster"),
    ("isomers_c9h10n2o2pf2cl",  "isomers_c9h10n2o2pf2cl_prev",  "import",     "Phase 0 isomer cluster"),
    ("isomers_c11h24",          "isomers_c11h24_prev",          "import",     "not used by this project"),
    ("sitagliptin_mpo",         "sitagliptin_mpo_prev",         "registered", "Phases 0-3, surviving set"),
    ("zaleplon_mpo",            "zaleplon_mpo_prev",            "registered", "Phases 2-3, surviving set"),
]

# Only a smoke set: enough to prove the script runs. The REAL input is --smiles-file holding
# molecules your own runs actually scored, because those are the ones the flip depended on.
PROBE = [
    "CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CC(=O)Nc1ccc(O)cc1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "c1ccccc1", "Cc1ccccc1", "Oc1ccccc1", "Nc1ccccc1",
    "CN1CCCC1c1cccnc1", "c1ccc2ccccc2c1", "c1ccncc1", "c1ccc2[nH]ccc2c1",
    "C=Cc1ccccc1", "CC(=O)c1ccccc1", "OC(=O)c1ccccc1", "Oc1ccccc1C(=O)O",
    "COc1ccccc1", "c1ccc(-c2ccccc2)cc1", "c1ccc2ncccc2c1", "CCO",
]


def load_smiles(path, limit):
    if path is None:
        return list(PROBE), "built-in probe set (NOT your molecules -- see --smiles-file)"
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.lower().startswith(("smiles", "#")):
            continue
        tok = line.split(",")[0].split("\t")[0].strip().strip('"')
        if tok:
            out.append(tok)
        if limit and len(out) >= limit:
            break
    return out, f"{p} ({len(out)} molecules)"


def get_callables(new_name, prev_name, via):
    """Return (new_fn, prev_fn, note). Either may be None if unreachable."""
    from tdc import Oracle
    new_fn = prev_fn = None
    note = ""
    try:
        new_fn = Oracle(name=new_name)
    except Exception as e:
        note += f"new via Oracle failed: {type(e).__name__}; "
    if via == "registered":
        try:
            prev_fn = Oracle(name=prev_name)
        except Exception as e:
            note += f"prev via Oracle failed: {type(e).__name__}; "
    if prev_fn is None:
        # Not registered in metadata.py -- reach the module attribute the PR added.
        for mod in ("tdc.chem_utils.oracle.oracle", "tdc.chem_utils"):
            try:
                m = __import__(mod, fromlist=[prev_name])
                prev_fn = getattr(m, prev_name)
                note += f"prev via {mod}; "
                break
            except Exception as e:
                note += f"prev via {mod} failed: {type(e).__name__}; "
    return new_fn, prev_fn, note.strip()


def score(fn, smiles):
    """Per-molecule, so one bad molecule cannot lose the whole column."""
    out = []
    for s in smiles:
        try:
            v = fn(s)
            out.append(float(v) if v is not None else None)
        except Exception:
            out.append(None)
    return out


def compare(a, b, tol):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n == 0:
        return {"n_compared": 0}
    diffs = [abs(x - y) for x, y in pairs]
    differ = [d for d in diffs if d > tol]
    res = {
        "n_compared": n,
        "n_differ": len(differ),
        "frac_differ": round(len(differ) / n, 6),
        "mean_abs_diff": round(sum(diffs) / n, 8),
        "max_abs_diff": round(max(diffs), 8),
        "mean_new": round(sum(x for x, _ in pairs) / n, 8),
        "mean_prev": round(sum(y for _, y in pairs) / n, 8),
        "n_zero_new": sum(1 for x, _ in pairs if x == 0.0),
        "n_zero_prev": sum(1 for _, y in pairs if y == 0.0),
    }
    res["mean_signed_diff_new_minus_prev"] = round(
        sum(x - y for x, y in pairs) / n, 8)
    try:
        from scipy.stats import spearmanr
        if len(set(x for x, _ in pairs)) > 1 and len(set(y for _, y in pairs)) > 1:
            res["spearman"] = round(float(spearmanr([x for x, _ in pairs],
                                                    [y for _, y in pairs]).statistic), 6)
    except Exception:
        pass
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles-file", default=None,
                    help="one SMILES per line, or CSV with SMILES in column 1")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--out", default=str(ROOT / "Phase 3" / "isomer_oracle_version_check.json"))
    a = ap.parse_args()

    smiles, src = load_smiles(a.smiles_file, a.limit)
    print(f"molecules: {len(smiles)} from {src}")
    if a.smiles_file is None:
        print("WARNING: built-in probe set. Divergence here proves the mechanism; it does NOT\n"
              "         measure the effect on YOUR runs. Pass --smiles-file for that.\n")

    try:
        import tdc
        tdc_version = getattr(tdc, "__version__", "unknown")
    except Exception as e:
        print(f"FATAL: cannot import tdc ({e}). Run this in the env that produced the results.")
        return 0
    print(f"PyTDC {tdc_version}  |  python {platform.python_version()}  |  {platform.platform()}\n")

    results = {}
    hdr = f"{'oracle':<26} {'n':>5} {'differ':>7} {'frac':>7} {'mean|d|':>10} {'max|d|':>10} {'spearman':>9}"
    print(hdr)
    print("-" * len(hdr))
    for new_name, prev_name, via, used in AFFECTED:
        new_fn, prev_fn, note = get_callables(new_name, prev_name, via)
        if new_fn is None or prev_fn is None:
            print(f"{new_name:<26} UNREACHABLE  ({note})")
            results[new_name] = {"reachable": False, "note": note, "used_in": used}
            continue
        cmp = compare(score(new_fn, smiles), score(prev_fn, smiles), a.tol)
        cmp.update({"reachable": True, "prev_name": prev_name, "via": via,
                    "used_in": used, "note": note})
        results[new_name] = cmp
        sp = cmp.get("spearman")
        print(f"{new_name:<26} {cmp['n_compared']:>5} {cmp['n_differ']:>7} "
              f"{cmp['frac_differ']:>7.4f} {cmp['mean_abs_diff']:>10.6f} "
              f"{cmp['max_abs_diff']:>10.6f} {('%.4f' % sp) if sp is not None else '      n/a':>9}")

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "what": "TDC PR #171 (AddHs in Isomer_scoring) post-fix vs pre-fix, same install",
        "pr": "https://github.com/mims-harvard/TDC/pull/171",
        "pr_merged_utc": "2022-08-26T18:49:41Z",
        "pytdc_version": tdc_version,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "molecule_source": src,
        "n_molecules": len(smiles),
        "tolerance": a.tol,
        "results": results,
        "reading": ("frac_differ ~0 => the version change does not touch these molecules and the "
                    "threat is cosmetic. frac_differ >0 => Phase 0's isomer-cluster scores are "
                    "version-contingent and the flip must be reported as such. This script "
                    "reaches NO verdict and re-runs NO sweep."),
    }
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(payload, indent=1))
    print(f"\nwrote {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
