#!/usr/bin/env python
"""Study 6, `genetic_gfn` backbone - the GPU remainder.

Runs the authors' Genetic-guided GFlowNet (Kim et al., NeurIPS 2024;
github.com/hyeonahkimm/genetic_gfn) against this project's BudgetedOracle, and
writes records in exactly the format `Ladder/analyze_ladder.py` already reads.

HONESTY NOTE, and please do not delete it. The GFlowNet itself was NEVER
EXECUTED by the author of this file: the machine it was written on has no GPU.
What *was* tested here is everything around it - the frozen-rule check, the
oracle wiring, the budget accounting, the record format and the resume logic -
via `--check-only`, which exercises all of that with a trivial stand-in
optimizer. The adapter layer in `_run_genetic_gfn` is therefore the one part of
Study 6 that is unverified. Run `--check-only` first, then a single cell, and
look at the result before launching the sweep.

    python Ladder/remote/run_genetic_gfn.py --check-only
    python Ladder/remote/run_genetic_gfn.py --limit 1      # one cell, then look
    python Ladder/remote/run_genetic_gfn.py                # the sweep
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "Ladder"))

import ladder_lib as L          # noqa: E402
from run_ladder import load_rule  # noqa: E402

BACKBONE = "genetic_gfn"
VENDOR = ROOT / "vendor" / "genetic_gfn"

# The frozen rule gives graph_ga and mol_ga a mutation rate and the two language
# models a sigma. Genetic-GFN's exploration knob is the GFlowNet sampling
# temperature; higher temperature is flatter, i.e. more exploratory. The three
# rungs keep the project's convention of ONE knob per backbone, monotone in the
# intended direction.
GFN_LADDER = {
    "explore_low":  {"sample_temperature": 0.5},
    "explore_mid":  {"sample_temperature": 1.0},
    "explore_high": {"sample_temperature": 2.0},
}
_t = [GFN_LADDER[s]["sample_temperature"] for s in L.SETTINGS]
assert _t[0] < _t[1] < _t[2], f"genetic_gfn: temperature must increase, got {_t}"


# VERIFIED against the authors' repository on 2026-11-30 via the GitHub contents
# API, not guessed. The facts that matter for the import:
#   * there is NO top-level `main/`; the PMO code lives under `pmo/main/`
#   * the optimizer is `pmo/main/genetic_gfn/run.py`
#   * the class is `Genetic_GFN_Optimizer` (underscore after Genetic), subclassing
#     `BaseOptimizer` from `main.optimizer`, with `_optimize(self, oracle, config)`
#   * that module also does FLAT imports - `from utils import Variable`,
#     `from model import RNN`, `from data_structs import Vocabulary` - so
#     `pmo/main/genetic_gfn/` must ALSO be on sys.path, not just `pmo/`
PMO = VENDOR / "pmo"
GFN_PKG = PMO / "main" / "genetic_gfn"


def _check_vendor() -> None:
    if not VENDOR.exists():
        raise SystemExit(
            f"REFUSED: {VENDOR} is missing.\n"
            "  git clone https://github.com/hyeonahkimm/genetic_gfn.git vendor/genetic_gfn\n"
            "This backbone is deliberately not reimplemented here; see "
            "Ladder/remote/README.md section 2.")
    for d in (PMO, GFN_PKG):
        if not d.exists():
            raise SystemExit(
                f"REFUSED: {d} is missing.\n"
                "  The clone is present but does not have the layout this adapter\n"
                "  was written against (pmo/main/genetic_gfn/). The authors may have\n"
                "  restructured the repository. Read the new layout and fix the paths\n"
                "  here; do not substitute another backbone.")


def _run_genetic_gfn(oracle, setting: str, seed: int, verbose: bool = False) -> dict:
    """Adapter onto the authors' optimizer. THIS IS THE UNVERIFIED PART.

    The contract the rest of Study 6 relies on is narrow and is all that matters:
      * drive `oracle` - a phase0_lib.BudgetedOracle - as the scoring function,
        so budget accounting, canonical dedupe and the call trace stay ours;
      * stop when `oracle.finish` is True;
      * return `oracle.summary()` plus the few descriptive fields below.

    If the authors' entry point has moved, fix it HERE and say so in the
    write-up. Do not change the oracle, the budget or the ladder to make an
    import work.
    """
    _check_vendor()
    # Both are needed: `pmo/` for `main.optimizer`, and `pmo/main/genetic_gfn/`
    # for the module's own flat `from utils import ...` / `from model import ...`.
    for d in (str(PMO), str(GFN_PKG)):
        if d not in sys.path:
            sys.path.insert(0, d)

    P0 = L.p0()
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("  WARNING: no CUDA device. This backbone trains a GFlowNet and is "
              "not affordable on CPU. Continuing only because you asked.", flush=True)

    try:
        from main.genetic_gfn.run import Genetic_GFN_Optimizer  # type: ignore
    except Exception as e:
        raise SystemExit(
            f"REFUSED: could not import the authors' optimizer ({type(e).__name__}: {e}).\n"
            f"  Expected {GFN_PKG / 'run.py'} to define Genetic_GFN_Optimizer.\n"
            "  Their module needs these packages, which the project's own\n"
            "  environment does not install: polyleven, wandb, joblib, pandas.\n"
            "    pip install polyleven wandb joblib pandas\n"
            "  If the import still fails, read the new layout and fix it in\n"
            "  Ladder/remote/run_genetic_gfn.py::_run_genetic_gfn.\n"
            "  Do not work around this by substituting another backbone.")

    P0.set_all_seeds(seed)
    t0 = time.time()
    cfg = dict(GFN_LADDER[setting])
    opt = Genetic_GFN_Optimizer(args=None)
    # `_optimize(self, oracle, config)` is the authors' own hook - the method the
    # PMO BaseOptimizer calls after it has set up logging and its own budget
    # bookkeeping. We call it DIRECTLY and pass our BudgetedOracle, so that the
    # budget, the canonical dedupe and the call trace stay ours rather than
    # theirs. Calling their `optimize()` instead would hand budget accounting to
    # their oracle wrapper and break comparability with the other four backbones.
    opt._optimize(oracle, cfg)

    top10 = oracle.top_k_smiles(10)
    res = oracle.summary()
    res.update({
        "backbone": BACKBONE,
        "steps": getattr(opt, "n_steps", None),
        "wall_s": round(time.time() - t0, 1),
        "device": device,
        "knob": cfg,
        "top10_diversity": P0.internal_diversity(top10),
        "top10_n_scaffolds": P0.n_scaffolds(top10),
        "top100_circles": P0.circles_count(oracle.top_k_smiles(100)),
        "top10_smiles": top10,
        "final_scaffold_entropy": 0.0,
        "n_purged": 0,
    })
    return res


def _run_stub(oracle, setting: str, seed: int, verbose: bool = False) -> dict:
    """A trivial optimizer used only by --check-only, to exercise every piece of
    the plumbing without a GPU: random ZINC molecules until the budget is spent."""
    P0 = L.p0()
    import numpy as np

    rng = np.random.default_rng(seed)
    pool = P0.ZINC_POOL
    while not oracle.finish:
        batch = [pool[i] for i in rng.integers(0, len(pool), size=64)]
        oracle(batch)
    top10 = oracle.top_k_smiles(10)
    res = oracle.summary()
    res.update({"backbone": BACKBONE, "steps": 0, "wall_s": 0.0, "device": "stub",
                "knob": dict(GFN_LADDER[setting]), "top10_smiles": top10,
                "top10_diversity": P0.internal_diversity(top10),
                "top10_n_scaffolds": P0.n_scaffolds(top10),
                "top100_circles": P0.circles_count(oracle.top_k_smiles(100)),
                "final_scaffold_entropy": 0.0, "n_purged": 0})
    return res


def execute(oracle_name, setting, seed, budget, runs_dir, runner) -> dict:
    P0 = L.p0()
    orc = P0.make_oracle(oracle_name, budget=budget, freq_log=10)
    t0 = time.time()
    try:
        res = runner(orc, setting, seed)
        status, err = "ok", None
    except SystemExit:
        raise
    except Exception as e:
        res, status, err = {}, "error", f"{type(e).__name__}: {e}"
    rec = dict(res)
    rec.update({"oracle": oracle_name, "backbone": BACKBONE, "setting": setting,
                "seed": int(seed), "budget": int(budget), "status": status,
                "error": err, "elapsed_s": round(time.time() - t0, 1), "study": 6,
                "full_buffer": L.buffer_triples(orc.mol_buffer) if status == "ok" else []})
    rec.pop("history", None)
    L.run_path(oracle_name, BACKBONE, setting, seed, runs_dir).write_text(json.dumps(rec))
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true",
                    help="exercise the plumbing with a stub optimizer; writes to a "
                         "throwaway directory and never touches Ladder/runs")
    ap.add_argument("--limit", type=int, default=None, help="run at most N cells")
    ap.add_argument("--runs-dir", default=str(L.RUNS_DIR))
    args = ap.parse_args()

    rule = load_rule()
    print(f"rule verified  sha256 {rule['_sha256'][:16]}")
    d = rule["design"]
    if BACKBONE not in rule["backbones"]["all"]:
        raise SystemExit(f"REFUSED: {BACKBONE} is not in the frozen rule.")

    if args.check_only:
        runs_dir = Path(args.runs_dir).parent / "runs_checkonly"
        runner, budget = _run_stub, 200
        print("CHECK-ONLY: stub optimizer, 200-call budget, throwaway directory.")
    else:
        _check_vendor()
        runs_dir = Path(args.runs_dir)
        runner, budget = _run_genetic_gfn, d["budget_top"]
    runs_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(o, s, seed) for o in d["oracles"] for s in d["settings"] for seed in d["seeds"]]
    if args.check_only:
        jobs = jobs[:2]
    elif args.limit:
        jobs = jobs[:args.limit]

    n_ok = n_err = 0
    t0 = time.time()
    for i, (o, s, seed) in enumerate(jobs, start=1):
        p = L.run_path(o, BACKBONE, s, seed, runs_dir)
        if not args.check_only and L.record_complete(p):
            print(f"[{i}/{len(jobs)}] {o} {s} s{seed}  already complete, skipped")
            continue
        rec = execute(o, s, seed, budget, runs_dir, runner)
        ok = rec["status"] == "ok"
        n_ok += ok
        n_err += (not ok)
        print(f"[{i}/{len(jobs)}] {o:20s} {s:12s} s{seed} {rec['elapsed_s']:7.1f}s  "
              + (f"auc {rec['auc_top10']:.4f}" if ok else f"ERROR {rec['error']}"), flush=True)

    print(f"\n{n_ok} ok, {n_err} error in {(time.time()-t0)/60:.1f} min")
    if args.check_only:
        print("\nPlumbing OK. The frozen rule verified, the oracle drove the budget, "
              "and the records parse.\nThe GFlowNet adapter itself is still untested - "
              "run `--limit 1` next and read the record before the full sweep.")
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
