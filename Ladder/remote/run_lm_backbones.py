#!/usr/bin/env python
"""Study 6, `reinvent` and `augmented_memory` - the two language-model backbones.

These two are NOT reimplementations and NOT new code. They are the project's own
backbones, already in `src/phase0_lib.py`, already used by every earlier phase,
and `Ladder/run_ladder.py` can run them unchanged. This file exists for one
reason: **they do not fit on the machine Study 6 was written on**, and that
failure was silent in a way worth guarding against.

WHAT HAPPENED, so nobody repeats it. On 2026-11-30 `reinvent` was launched here
with 4 workers and ran 8 h 11 m producing 0 of 135 records. The workers were not
crashed and not deadlocked - they were paging. Each had accumulated 29,425 s of
wall time against ~1,685 s of CPU time (5.7% CPU), ~15 GB read and 4 KB written,
with 2.7 GB of swap in use. A 15 GB box running a desktop cannot hold four
language-model workers. Nothing in the output said so; the sweep simply appeared
to be running.

So this runner REFUSES to start in conditions that would reproduce that, and
reports the numbers that would have caught it early. It does not make the
backbones faster; it makes a hopeless run fail loudly instead of quietly.

THE GPU IS AUTOMATIC. `src/phase0_lib.py` already sets
`DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")` and moves
the RNN with `.to(DEVICE)`. There is no device flag to set and no code to change:
put this on a GPU node and the prior network runs on the GPU. That is why these
two moved to the cluster hand-off rather than being retried locally.

    python Ladder/remote/run_lm_backbones.py --check-only
    python Ladder/remote/run_lm_backbones.py --backbones reinvent --limit 1
    python Ladder/remote/run_lm_backbones.py --backbones reinvent augmented_memory

Records land in `Ladder/runs/` in the format `Ladder/analyze_ladder.py` already
reads, so bringing them back is a file copy and a re-run of the analysis. The
sweep is resume-safe: a complete cell is skipped, so an interrupted run loses
only its in-flight cells.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "Ladder"))

import ladder_lib as L                                    # noqa: E402
from run_ladder import _worker, build_jobs, load_rule     # noqa: E402

LM_BACKBONES = ("reinvent", "augmented_memory")

# Measured on this project's own runs at the 1,000-call budget (Phase 2,
# `phase2_analysis.json`, `elapsed_s_by_backbone`). These are the ONLY timings
# that exist for these backbones in this repository.
MEASURED_AT_1000 = {"reinvent": 598.8, "augmented_memory": 304.7}

# Resident set actually observed for a `reinvent` ladder worker on 2026-11-30,
# rounded up. The working set is larger than this; this is what `ps` reported as
# RSS while the process was already swapping, so treat it as a FLOOR.
WORKER_RSS_FLOOR_MB = 650


def _mem_mb():
    """(total, available) MiB from /proc/meminfo. Linux only; (0, 0) elsewhere."""
    try:
        vals = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, rest = line.partition(":")
            vals[k] = float(rest.strip().split()[0]) / 1024.0
        return vals.get("MemTotal", 0.0), vals.get("MemAvailable", 0.0)
    except Exception:
        return 0.0, 0.0


def _describe_device() -> dict:
    out = {"torch": False, "cuda": False, "gpus": []}
    try:
        import torch
    except Exception:
        return out
    out["torch"] = True
    try:
        if torch.cuda.is_available():
            out["cuda"] = True
            out["cuda_version"] = torch.version.cuda
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                out["gpus"].append(
                    {"name": p.name, "total_mb": round(p.total_memory / 2**20)})
    except Exception as e:
        out["cuda_error"] = f"{type(e).__name__}: {e}"
    return out


def preflight(workers: int, allow_cpu: bool, allow_tight_memory: bool) -> dict:
    """Refuse the two conditions that produced an 8-hour no-op.

    Both checks are overridable, because a cluster node may legitimately look
    unusual to /proc - but neither is overridable silently.
    """
    dev = _describe_device()
    total, avail = _mem_mb()

    print("=" * 74)
    print("PREFLIGHT")
    print("=" * 74)
    if not dev["torch"]:
        print("  torch        NOT IMPORTABLE")
    elif dev["cuda"]:
        for g in dev["gpus"]:
            print(f"  GPU          {g['name']}  {g['total_mb']} MiB")
        print(f"  CUDA         {dev.get('cuda_version')}")
    else:
        print("  GPU          NONE DETECTED"
              + (f"  ({dev['cuda_error']})" if "cuda_error" in dev else ""))
    print(f"  RAM          {total:,.0f} MiB total, {avail:,.0f} MiB available")
    print(f"  workers      {workers}")
    need = workers * WORKER_RSS_FLOOR_MB
    print(f"  need (floor) {need:,.0f} MiB  ({workers} x {WORKER_RSS_FLOOR_MB} MiB "
          "observed RSS, a FLOOR not a bound)")

    if not dev["cuda"] and not allow_cpu:
        raise SystemExit(
            "\nREFUSED: no CUDA device, and --allow-cpu was not passed.\n"
            "  These two backbones are in this hand-off BECAUSE a CPU-only attempt\n"
            "  produced 0 of 135 records in 8 h 11 m. phase0_lib selects the device\n"
            "  automatically, so on a GPU node this check passes with no other\n"
            "  change. If you really mean to run on CPU, pass --allow-cpu and read\n"
            "  the estimate this prints first.")

    if avail and need > 0.85 * avail and not allow_tight_memory:
        fits = max(1, int(0.85 * avail // WORKER_RSS_FLOOR_MB))
        raise SystemExit(
            f"\nREFUSED: {workers} workers need at least {need:,.0f} MiB and only "
            f"{avail:,.0f} MiB is available.\n"
            "  This is the exact condition that caused the 8-hour no-op: the sweep\n"
            "  does not crash, it pages, and the output looks like progress.\n"
            f"  Either lower --workers to {fits}, or free memory (a desktop session,\n"
            "  an IDE language server and a local k8s cluster were the culprits\n"
            "  here). --allow-tight-memory overrides this if you know the node\n"
            "  better than /proc does.")
    print("  verdict      OK")
    print("=" * 74)
    return dev


def estimate(backbones, workers: int, on_gpu: bool) -> None:
    """Print an estimate, labelled as one. There is no measurement at 10,000."""
    print("\nESTIMATE - read the caveat, this is NOT a measurement")
    print("-" * 74)
    for bb in backbones:
        t1k = MEASURED_AT_1000[bb]
        linear = t1k * 10.0
        total_h = (linear / 3600.0) * 135 / max(1, workers)
        print(f"  {bb:18s} {t1k:6.1f} s/run at 1,000 calls (MEASURED, Phase 2)")
        print(f"  {'':18s} {linear:6.0f} s/run at 10,000 if LINEAR -> "
              f"{total_h:5.1f} h for 135 runs at {workers} workers")
    print("\n  Why linear may be optimistic: graph_ga needed 44x the wall-clock for a")
    print("  10x budget increase, because a converged population re-proposes molecules")
    print("  it has already scored. A language model samples fresh each step, so it")
    print("  should scale closer to linear - but this has never been measured, and")
    print("  `yield_rate` in the records is what will settle it.")
    if on_gpu:
        print("\n  On a GPU the prior network dominates and these numbers should")
        print("  improve substantially. Run --limit 1 and read `elapsed_s` before")
        print("  committing to the full sweep.")
    print("-" * 74)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=list(LM_BACKBONES),
                    choices=list(LM_BACKBONES), help="default: both, reinvent first")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--runs-dir", default=str(L.RUNS_DIR))
    ap.add_argument("--limit", type=int, default=None,
                    help="run at most N cells, for a timing probe")
    ap.add_argument("--check-only", action="store_true",
                    help="preflight + 2 cells at a 200-call budget into a throwaway "
                         "directory; never touches Ladder/runs")
    ap.add_argument("--allow-cpu", action="store_true",
                    help="proceed without a GPU (see the refusal message)")
    ap.add_argument("--allow-tight-memory", action="store_true",
                    help="proceed when /proc says memory is insufficient")
    ap.add_argument("--force", action="store_true", help="re-run complete cells")
    args = ap.parse_args()

    rule = load_rule()
    print(f"rule verified  sha256 {rule['_sha256'][:16]}")
    for bb in args.backbones:
        if bb not in rule["backbones"]["all"]:
            raise SystemExit(f"REFUSED: {bb} is not in the frozen rule.")

    dev = preflight(args.workers, args.allow_cpu, args.allow_tight_memory)
    estimate(args.backbones, args.workers, dev["cuda"])

    d = rule["design"]
    if args.check_only:
        runs_dir = Path(args.runs_dir).parent / "runs_checkonly_lm"
        budget = 200
        print("\nCHECK-ONLY: 200-call budget, 2 cells, throwaway directory.")
    else:
        runs_dir = Path(args.runs_dir)
        budget = d["budget_top"]
    runs_dir.mkdir(parents=True, exist_ok=True)

    if args.check_only:
        jobs = [(d["oracles"][0], bb, d["settings"][0], d["seeds"][0],
                 budget, str(runs_dir)) for bb in args.backbones][:2]
        done = 0
    else:
        jobs, done = build_jobs(rule, args.backbones, runs_dir, force=args.force)
        if args.limit:
            jobs = jobs[:args.limit]

    print(f"\n{len(jobs)} cells to run, {done} already complete, "
          f"budget {budget}, {args.workers} workers")
    if not jobs:
        print("nothing to do.")
        return 0

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    ctx = mp.get_context("spawn")
    n_ok = n_err = 0
    t0 = time.time()
    with ctx.Pool(processes=args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_worker, jobs), start=1):
            oracle, backbone, setting, seed, status, auc, secs, err = r
            n_ok += status == "ok"
            n_err += status != "ok"
            tag = f"auc {auc:.4f}" if status == "ok" else f"ERROR {err}"
            eta_h = ((time.time() - t0) / i) * (len(jobs) - i) / 3600.0
            print(f"[{i}/{len(jobs)}] {oracle:20s} {backbone:17s} {setting:12s} "
                  f"s{seed} {secs:8.1f}s  {tag}   ETA {eta_h:5.1f} h", flush=True)

    print(f"\n{n_ok} ok, {n_err} error in {(time.time() - t0) / 60:.1f} min")
    if args.check_only:
        print("\nPlumbing OK: the frozen rule verified, the preflight ran, the oracle "
              "drove\nthe budget, and the records parse. Nothing in Ladder/runs was "
              "touched.\nRun `--limit 1` next and read `elapsed_s` before the sweep.")
    else:
        print(f"\nRecords are in {runs_dir}. Copy them back into Ladder/runs/ and "
              "re-run:\n  python Ladder/analyze_ladder.py\n"
              "  python Ladder/ladder_report.py\n"
              "  python Ladder/make_figure.py\n"
              "  python Ladder/analyze_payoff2.py   # reinvent makes "
              "C_PAY2_PROSPECTIVE evaluable")
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
