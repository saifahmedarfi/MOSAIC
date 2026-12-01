#!/usr/bin/env python
"""Study 6 - run the budget ladder sweep.

Every cell runs ONCE, to the top of the ladder. The smaller budgets are read off
the recorded buffer afterwards by `ladder_lib.top_auc_at`, whose equivalence to a
run that really stopped there is asserted in `tests/test_ladder.py`. That is the
whole reason this study is affordable: 5 budgets for the price of 1.

Resume-safe: a cell whose record is already complete is skipped, so the sweep can
be stopped and restarted without losing work or re-spending oracle calls.

    python Ladder/run_ladder.py --backbones graph_ga mol_ga --workers 6
    python Ladder/run_ladder.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Ladder"))

import ladder_lib as L          # noqa: E402

PREREG_PATH = ROOT / "Ladder" / "preregistration_ladder.json"


def load_rule() -> dict:
    """Read the frozen rule and verify its digest. REFUSES on mismatch."""
    import hashlib

    if not PREREG_PATH.exists():
        raise SystemExit(
            f"REFUSED: {PREREG_PATH.name} does not exist. The rule is frozen before "
            "the sweep runs, never after. Run Ladder/build_prereg.py first.")
    rule = json.loads(PREREG_PATH.read_text())
    declared = rule.pop("_sha256", None)
    canon = json.dumps(rule, sort_keys=True, separators=(",", ":"), default=str)
    actual = hashlib.sha256(canon.encode()).hexdigest()
    if declared != actual:
        raise SystemExit(
            f"REFUSED: {PREREG_PATH.name} does not match its own digest.\n"
            f"  declared {declared}\n  actual   {actual}\n"
            "The rule was edited after freezing. This is the mechanism working; "
            "do not regenerate the file.")
    rule["_sha256"] = declared
    return rule


def _worker(job):
    oracle, backbone, setting, seed, budget, runs_dir = job
    # keep every worker single-threaded: the parallelism is across cells
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    t0 = time.time()
    try:
        rec = L.execute_ladder_run(oracle, backbone, setting, seed, budget, runs_dir=runs_dir)
        return (oracle, backbone, setting, seed, rec.get("status"),
                rec.get("auc_top10"), round(time.time() - t0, 1), rec.get("error"))
    except Exception as e:                      # a crashed cell is reported, never silent
        return (oracle, backbone, setting, seed, "error", None,
                round(time.time() - t0, 1), f"{type(e).__name__}: {e}")


def build_jobs(rule, backbones, runs_dir, force=False):
    d = rule["design"]
    jobs, done = [], 0
    for oracle in d["oracles"]:
        for backbone in backbones:
            for setting in d["settings"]:
                for seed in d["seeds"]:
                    p = L.run_path(oracle, backbone, setting, seed, runs_dir)
                    if not force and L.record_complete(p):
                        done += 1
                        continue
                    jobs.append((oracle, backbone, setting, seed,
                                 d["budget_top"], str(runs_dir)))
    return jobs, done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=None,
                    help="default: the rule's locally runnable backbones")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--runs-dir", default=str(L.RUNS_DIR))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run complete cells")
    args = ap.parse_args()

    rule = load_rule()
    print(f"rule {PREREG_PATH.name}  sha256 {rule['_sha256'][:16]}  verified")

    backbones = args.backbones or list(rule["backbones"]["local"])
    unknown = [b for b in backbones if b not in rule["backbones"]["all"]]
    if unknown:
        raise SystemExit(f"REFUSED: backbone(s) {unknown} are not in the frozen rule. "
                         "The backbone list is not adjustable after freezing.")

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    jobs, done = build_jobs(rule, backbones, runs_dir, force=args.force)

    d = rule["design"]
    total = len(d["oracles"]) * len(backbones) * len(d["settings"]) * len(d["seeds"])
    print(f"grid: {len(d['oracles'])} oracles x {len(backbones)} backbones x "
          f"{len(d['settings'])} settings x {len(d['seeds'])} seeds = {total} runs")
    print(f"  budget {d['budget_top']} calls/run; ladder {d['ladder_budgets']} by truncation")
    print(f"  {done} already complete, {len(jobs)} to run, {args.workers} workers")
    if args.dry_run or not jobs:
        return 0

    t0 = time.time()
    n_ok = n_err = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers) as pool:
        for i, out in enumerate(pool.imap_unordered(_worker, jobs), start=1):
            oracle, bb, setting, seed, status, auc, secs, err = out
            if status == "ok":
                n_ok += 1
                msg = f"auc {auc:.4f}"
            else:
                n_err += 1
                msg = f"ERROR {err}"
            el = time.time() - t0
            eta = (el / i) * (len(jobs) - i)
            print(f"[{i:4d}/{len(jobs)}] {oracle:20s} {bb:16s} {setting:12s} s{seed} "
                  f"{secs:7.1f}s  {msg}   eta {eta/60:.0f}m", flush=True)

    print(f"\nsweep finished in {(time.time()-t0)/60:.1f} min: {n_ok} ok, {n_err} error")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
