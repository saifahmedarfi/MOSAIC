#!/usr/bin/env python
"""Budget-Resolution Study sweep runner.

    python BRS/run_sweep_brs.py --workers 12
    python BRS/run_sweep_brs.py --budget 10000 --oracle median1 --seed 0 1 2
    python BRS/run_sweep_brs.py --prev-slice --workers 12       # the TDC PR #171 runs

Resumable: a complete record is skipped, so re-running after an interruption is safe. 44 h across
4 nodes WILL be interrupted; never pass --force to a full sweep, it discards completed runs.

REFUSES TO START unless the pre-registration verifies. The rule must be committed before any run
record exists; that ordering is the study's provenance and is checked, not promised.

WHY THIS DOES NOT REUSE phase2_lib.execute_run2
  `run_key2(oracle, backbone, seed)` has NO BUDGET IN IT, and `record_complete` requires
  `budget == PREREG2["budget"]` (1000). Reusing it would (a) collide the 1k and 10k records onto
  one path and (b) reject every 10k record as incomplete. So this module builds its own key and
  completeness check, and reuses phase0_lib's optimizer/oracle and phase2_lib's metric function --
  the layers that are budget-agnostic. phase2_lib is imported, never edited.

Threads, not processes: workers share one CUDA context. Set --workers from CORE count -- every
oracle and all of graph_ga is CPU-bound, and graph_ga needs no GPU at all.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("LCE_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "BRS"))

import brs_stats as BS                                             # noqa: E402

RUNS_DIR = ROOT / "results" / "runs_brs"
PREREG = BS.load_prereg()


def _p0():
    import phase0_lib
    return phase0_lib


def _population_metrics(*a, **k):
    from phase2_lib import population_metrics          # reuse; never copy, never edit
    return population_metrics(*a, **k)


# ------------------------------------------------------------------ oracle variants
def make_oracle_brs(name: str, budget: int, variant: str = "post"):
    """A BudgetedOracle for `name`. variant 'prev' uses the PRE-TDC-PR-#171 scoring function.

    PR #171 (merged 2022-08-26) added Chem.AddHs inside Isomer_scoring.__call__ and kept the old
    behaviour under *_prev. Only sitagliptin_mpo_prev and zaleplon_mpo_prev were registered in
    tdc/metadata.py; isomers_c*_prev exist only as module attributes, so both routes are tried.
    """
    P0 = _p0()
    if variant == "post":
        return P0.make_oracle(name, budget=budget, freq_log=10)
    if variant != "prev":
        raise ValueError(f"variant must be 'post' or 'prev', got {variant!r}")

    fn = None
    try:
        from tdc import Oracle
        fn = Oracle(name=f"{name}_prev")
    except Exception:
        for mod in ("tdc.chem_utils.oracle.oracle", "tdc.chem_utils"):
            try:
                m = __import__(mod, fromlist=[f"{name}_prev"])
                fn = getattr(m, f"{name}_prev")
                break
            except Exception:
                continue
    if fn is None:
        raise RuntimeError(
            f"cannot reach the pre-fix oracle '{name}_prev'. It is neither registered in "
            f"tdc/metadata.py nor a module attribute of tdc.chem_utils.oracle.oracle. Do NOT "
            f"substitute the post-fix oracle -- that would silently void the whole slice.")

    import math as _m

    def _score(smi: str) -> float:
        try:
            v = fn(smi)
            return float(v) if v is not None and not (isinstance(v, float) and _m.isnan(v)) else 0.0
        except Exception:
            return 0.0

    return P0.BudgetedOracle(f"{name}_prev", _score, max_oracle_calls=budget, freq_log=10)


# ------------------------------------------------------------------ records
def run_key(oracle: str, backbone: str, seed: int, budget: int, variant: str = "post") -> str:
    """Budget AND variant are IN the key. Without them the 1k and 10k records collide."""
    tag = "" if variant == "post" else "__prev"
    return f"{oracle}__{backbone}__{PREREG['setting']}__b{budget}__seed{seed}{tag}"


def run_path(*a, **k) -> Path:
    return RUNS_DIR / f"{run_key(*a, **k)}.json"


def record_complete(path, budget: int) -> bool:
    """Complete only if status 'ok' AND at the budget this job asked for. An error record is
    retried on resume; a reduced-budget record can never pass for a full one."""
    path = Path(path)
    if not path.exists():
        return False
    try:
        d = json.loads(path.read_text())
    except ValueError:
        return False
    return d.get("status") == "ok" and d.get("budget") == budget


def buffer_triples(mol_buffer) -> list:
    return [[str(s), float(v[0]), int(v[1])]
            for s, v in sorted(mol_buffer.items(), key=lambda kv: kv[1][1])]


# ------------------------------------------------------------------ one run
def execute_run(oracle: str, backbone: str, seed: int, budget: int, variant: str = "post",
                force: bool = False, verbose: bool = False) -> dict:
    p = run_path(oracle, backbone, seed, budget, variant)
    if not force and record_complete(p, budget):
        return json.loads(p.read_text())

    P0 = _p0()
    orc = make_oracle_brs(oracle, budget=budget, variant=variant)
    t0 = time.time()
    try:
        res = P0.run_backbone(backbone, orc, PREREG["setting"], seed, verbose=verbose)
        res["status"] = "ok"
        res["full_buffer"] = buffer_triples(orc.mol_buffer)
        try:
            res.update(_population_metrics(oracle, res["full_buffer"], res.get("auc_top10")))
        except Exception as exc:
            res["metrics_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        import traceback
        res = {"status": "error", "error": f"{type(exc).__name__}: {exc}",
               "traceback": traceback.format_exc()[-2000:], "auc_top10": float("nan")}
    res.update({"oracle": oracle, "backbone": backbone, "setting": PREREG["setting"],
                "seed": seed, "budget": budget, "oracle_variant": variant,
                "elapsed_s": round(time.time() - t0, 1), "study": "BRS",
                "prereg_sha256": PREREG["_sha256"]})
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res))
    return res


# ------------------------------------------------------------------ the sweep
def build_sweep(oracles=None, backbones=None, seeds=None, budgets=None, variant="post") -> list:
    oracles = list(oracles or PREREG["oracles"])
    backbones = list(backbones or PREREG["backbones"])
    seeds = list(seeds if seeds is not None else PREREG["seed_ids"])
    budgets = list(budgets or PREREG["budgets"])
    return [(o, b, sd, bg, variant)
            for bg in budgets for o in oracles for b in backbones for sd in seeds]


def build_prev_slice() -> list:
    sl = PREREG["prev_slice"]["dedicated_runs"]
    return build_sweep(oracles=sl["oracles"], budgets=sl["budgets"], variant="prev")


def sweep_failures(jobs) -> list:
    return [j for j in jobs if not record_complete(run_path(*j), j[3])]


def run_sweep(jobs, n_workers=None, force=False):
    BS.assert_prereg_intact()
    allowed = set(PREREG["oracles"]) | set(PREREG["prev_slice"]["dedicated_runs"]["oracles"])
    stray = sorted({j[0] for j in jobs} - allowed)
    if stray:
        raise RuntimeError(f"oracle(s) not in the frozen rule: {stray}. Adding an oracle is a "
                           f"set-adjustment the project forbids.")
    # Load phase0_lib and run the scikit-learn tripwire HERE, in the main thread, before any
    # worker exists -- otherwise a regressed sklearn only surfaces inside the pool, every job
    # prints CRASHED, and the sweep still "finishes".
    from phase2_lib import sklearn_tripwire
    sklearn_tripwire(_p0().get_tdc_oracle("drd2"))

    from concurrent.futures import ThreadPoolExecutor, as_completed
    n_workers = n_workers or max(1, (os.cpu_count() or 4) - 4)
    todo = [j for j in jobs if force or not record_complete(run_path(*j), j[3])]
    print(f"{len(jobs)} jobs, {len(todo)} to run, {n_workers} workers")
    t0, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(execute_run, *j, force=force): j for j in todo}
        for f in as_completed(futs):
            j, done = futs[f], done + 1
            try:
                r = f.result()
                print(f"[{done}/{len(todo)}] {run_key(*j):64s} "
                      f"AUC {r.get('auc_top10', float('nan')):.4f} {r['status']}")
            except Exception as exc:
                print(f"[{done}/{len(todo)}] {run_key(*j):64s} CRASHED {exc}")
    print(f"\nsweep finished in {(time.time() - t0) / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--budget", nargs="*", type=int, default=None)
    ap.add_argument("--oracle", nargs="*", default=None)
    ap.add_argument("--backbone", nargs="*", default=None)
    ap.add_argument("--seed", nargs="*", type=int, default=None)
    ap.add_argument("--prev-slice", action="store_true", help="the TDC PR #171 pre-fix runs")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry", action="store_true", help="list the jobs and exit")
    a = ap.parse_args()

    st = BS.prereg_status()
    if st != "verified":
        print(f"REFUSING: pre-registration is '{st}'. It must verify before a sweep may run.")
        sys.exit(2)
    print(f"pre-registration verified, sha256 {PREREG['_sha256'][:16]}...")

    jobs = (build_prev_slice() if a.prev_slice
            else build_sweep(a.oracle, a.backbone, a.seed, a.budget))
    if a.dry:
        print(f"{len(jobs)} jobs")
        for j in jobs[:10]:
            print(f"  {run_key(*j)}")
        if len(jobs) > 10:
            print(f"  ... and {len(jobs) - 10} more")
        return
    run_sweep(jobs, n_workers=a.workers, force=a.force)
    failed = sweep_failures(jobs)
    if failed:
        print(f"FAILED: {len(failed)} of {len(jobs)} job(s) have no complete ok record, "
              f"e.g. {failed[:3]}")
        sys.exit(1)
    print(f"all {len(jobs)} jobs have a complete ok record")


if __name__ == "__main__":
    main()
