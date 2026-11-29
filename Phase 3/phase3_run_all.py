#!/usr/bin/env python
"""Phase 3 all-in-one driver with live terminal monitoring.

    python "Phase 3/analysis/phase3_run_all.py"                  # run every stage it can
    python "Phase 3/analysis/phase3_run_all.py" --only gates
    python "Phase 3/analysis/phase3_run_all.py" --only sweep --workers 12
    python "Phase 3/analysis/phase3_run_all.py" --only analysis,figures,report

Stages, in order:

    preflight  environment, vendored tree, and the three code prerequisites
    gates      drd2 tripwire + component reproduction gate
    pilot      Stage A (45 serial runs) -> Phase 3/phase3_pilot.json
    freeze     STOPS. Prints what to paste. Never automated -- see below.
    sweep      Stage B, monitored live -> results/runs_phase3/*.json
    analysis   post-sweep numbers -> phase3_analysis.json + CSVs
    figures    -> Phase 3/*.png
    report     PHASE3_RESULTS.md -> .html -> .pdf, with a file inventory

Why `freeze` stops rather than runs
-----------------------------------
Freezing the pre-registration means pasting Stage A's `delta_p`, `seeds` and
`seed_ruling` into `PREREG3` in `src/phase3_source.py`, rebuilding, calling
`freeze_prereg3()`, pasting the returned hash into `PREREG3_SHA256`, rebuilding
again, and COMMITTING the frozen file before any Stage B record exists. That is a
human decision about a decision rule, and CLAUDE.md puts it off-limits to
automation. This driver prints the exact values and stops.

This driver never passes --force to a sweep and never edits a frozen file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(os.environ.get("LCE_ROOT", Path(__file__).resolve().parents[2])).resolve()
os.environ["LCE_ROOT"] = str(ROOT)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONUTF8", "1")

SRC = ROOT / "src"
PHASE3 = ROOT / "Phase 3"
ANALYSIS = PHASE3 / "analysis"
LOGS = ROOT / "logs"
RUNS3 = ROOT / "results" / "runs_phase3"
VENDOR_ROOT = ROOT / "vendor" / "mol_opt"

# mutate.py in the vendored tree uses an absolute `main.graph_ga.crossover` import,
# so the mol_opt root must be importable. phase0_lib adds main/graph_ga only.
for p in (str(SRC), str(VENDOR_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

STAGES = ("preflight", "gates", "pilot", "freeze", "sweep", "analysis", "figures", "report")

ANSI = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if ANSI else s


def banner(stage: str, note: str = "") -> None:
    line = f" {stage.upper()} ".center(72, "=")
    print("\n" + _c("1;36", line))
    if note:
        print(f"  {note}")
    sys.stdout.flush()


def ok(msg: str) -> None:
    print(f"  {_c('32', 'ok')}      {msg}")


def warn(msg: str) -> None:
    print(f"  {_c('33', 'warn')}    {msg}")


def fail(msg: str) -> None:
    print(f"  {_c('31', 'BLOCKED')} {msg}")


def hms(s: float) -> str:
    s = int(s)
    return f"{s // 3600:d}h{(s % 3600) // 60:02d}m{s % 60:02d}s" if s >= 3600 else f"{s // 60:d}m{s % 60:02d}s"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------- preflight
def stage_preflight(a) -> bool:
    """Hard prerequisites. Returns False if a later stage cannot physically run."""
    banner("preflight", "environment and code prerequisites")
    hard_ok = True

    import numpy as np
    import sklearn
    print(f"  python {sys.version.split()[0]}   numpy {np.__version__}   "
          f"scikit-learn {sklearn.__version__}")
    if sklearn.__version__ != "1.2.2":
        warn(f"scikit-learn is {sklearn.__version__}, not the pinned 1.2.2. On >= 1.3 TDC's "
             f"drd2/jnk3 pickles load without raising and score 0.0 for everything. The "
             f"tripwire in `gates` is the real check.")

    for d, what in ((ROOT / "data", "ZINC pool"), (VENDOR_ROOT, "vendored mol_opt"),
                    (ROOT / "oracle", "oracle pickles")):
        if d.exists():
            ok(f"{what}: {d.relative_to(ROOT) if d.is_relative_to(ROOT) else d}")
        else:
            fail(f"{what} missing at {d} -- it is gitignored, so a fresh clone lacks it")
            hard_ok = False

    # The import fix. Absent from the pushed history more than once (see bbb3071).
    try:
        import main.graph_ga.crossover  # noqa: F401
        ok("vendored `main` package imports (mol_opt root on sys.path)")
    except Exception as e:
        fail(f"vendored import broken: {type(e).__name__}: {e}")
        hard_ok = False

    # The three prerequisites that decide whether a full run is possible at all.
    try:
        import phase3_pareto as P3P
        missing = [n for n in ("run_ga_arm",) if not hasattr(P3P, n)]
        if missing:
            fail(f"src/phase3_pareto.py does not define {', '.join(missing)}. "
                 f"`control` and `treatment` cannot run; only `anchor` can. "
                 f"See docs/superpowers/plans/2026-11-22-phase3-pareto-selection.md Task 3.")
            hard_ok = False
        else:
            ok("phase3_pareto.run_ga_arm present")
    except Exception as e:
        fail(f"cannot import phase3_pareto: {type(e).__name__}: {e}")
        hard_ok = False

    import phase3_lib as L
    st = L.prereg3_status()
    if st == "verified":
        ok(f"pre-registration frozen and verified ({L.PREREG3_SHA256[:16]}...)")
    elif st == "unfrozen":
        warn("pre-registration UNFROZEN (delta_p/seeds are null). Stage A has not run, so "
             "Stage B will refuse. Expected before the pilot.")
    else:
        fail(f"pre-registration {st}: a hash disagreement. Refusing to proceed -- this is "
             f"the mechanism working, not a bug to route around.")
        hard_ok = False

    print()
    (ok if hard_ok else fail)("preflight: all prerequisites met" if hard_ok else
                              "preflight: prerequisites missing (details above)")
    return hard_ok


# ------------------------------------------------------------------------- gates
def stage_gates(a) -> bool:
    banner("gates", "drd2 tripwire, then the component reproduction gate")
    import phase3_lib as L
    t0 = time.time()
    L.sklearn_tripwire(L.p0().get_tdc_oracle("drd2"))
    gate = L.reproduction_gate3()

    # gate_summary's keys, not invented ones: the notebook's own print cell asks for
    # `n_ok`/`per_oracle`, which this summary does not carry (KeyError in Part 3).
    surviving = gate.get("surviving", [])
    excluded = gate.get("excluded", {}) or {}
    print(f"\n  surviving oracles: {len(surviving)}  (floor {L.MIN_ORACLES3})")
    for o in surviving:
        print(f"    + {o}")
    for o, why in sorted(excluded.items()):
        print(f"    - {o}: {why}")
    print(f"  enough={gate.get('enough')}  components sha256 {gate['components_sha256'][:16]}...")
    ok(f"gates cleared in {hms(time.time() - t0)} -> {L.GATE3_PATH.name}")
    return bool(gate.get("enough"))


# ------------------------------------------------------------------------- pilot
def stage_pilot(a) -> bool:
    banner("pilot", "Stage A -- 3 oracles x 3 arms x 5 seeds = 45 runs, SERIAL")
    import phase3_lib as L
    if L.PILOT_PATH.exists() and not a.redo_pilot:
        ok(f"{L.PILOT_PATH.name} already exists -- skipping (use --redo-pilot to rerun)")
        print(json.dumps(json.loads(L.PILOT_PATH.read_text()), indent=1)[:600])
        return True

    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"phase3_pilot_{time.strftime('%Y%m%d_%H%M%S')}.log"
    # No --workers: scripts/phase3_pilot.py does not define one and run_pilot is a
    # serial loop. The notebook's documented `--workers 12` would be an argparse error.
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "phase3_pilot.py")]
    print(f"  $ {' '.join(cmd)}")
    print(f"  log: {log}")
    print("  45 serial runs; the `log>` line below shows the current cell")
    rc = _run_monitored(cmd, log, total=None, label="Stage A")
    if rc != 0:
        fail(f"pilot exited {rc} -- see {log}")
        return False
    ok(f"pilot complete -> {L.PILOT_PATH.name}")
    return True


# ------------------------------------------------------------------------ freeze
def stage_freeze(a) -> bool:
    banner("freeze", "STOPS HERE BY DESIGN -- a human freezes the decision rule")
    import phase3_lib as L
    if L.prereg3_status() == "verified":
        ok("already frozen and verified; nothing to do")
        return True
    if not L.PILOT_PATH.exists():
        fail("no pilot output to freeze from; run the pilot first")
        return False

    p = json.loads(L.PILOT_PATH.read_text())
    print("  Stage A produced:")
    for k in ("resolvable", "delta_p", "seeds", "seed_ruling"):
        print(f"    {k:12s} {p.get(k)}")
    print(f"    {'eps_q':12s} {L.PREREG3['eps_q']}  (fixed by section 6.2, NOT from the pilot)")
    if not p.get("resolvable"):
        fail("pilot says resolvable=false: the effect is not resolvable at these budgets. "
             "That is a finding to discuss, not a threshold to loosen.")
        return False
    print("\n  To freeze (each step by hand, in this order):")
    print("    1. paste delta_p / seeds / seed_ruling into PREREG3 in src/phase3_source.py")
    print("    2. python src/build_phase3.py")
    print("    3. python -c \"import sys;sys.path.insert(0,'src');import phase3_lib as L;L.freeze_prereg3()\"")
    print("    4. paste the printed sha256 into PREREG3_SHA256 in src/phase3_source.py")
    print("    5. python src/build_phase3.py")
    print("    6. git add 'Phase 3/preregistration_phase3.json' && git commit")
    print("    7. rerun this driver with --only sweep,analysis,figures,report")
    warn("not automated on purpose: CLAUDE.md puts the frozen rule off-limits to tooling")
    return False


# ------------------------------------------------------------------------- sweep
def _sweep_state(runs_dir: Path, cache: dict) -> dict:
    """Count completed records cheaply, re-reading only files we have not seen."""
    by_arm: dict = {}
    n_ok = n_err = 0
    errs = []
    for p in runs_dir.glob("*.json"):
        key = (p.name, p.stat().st_mtime_ns)
        rec = cache.get(key)
        if rec is None:
            try:
                d = json.loads(p.read_text())
                rec = (d.get("arm", "?"), d.get("status", "?"), d.get("error"),
                       d.get("oracle", "?"), d.get("seed"))
            except Exception:
                continue                      # mid-write; it will be picked up next tick
            cache[key] = rec
        arm, status, err, oracle, seed = rec
        slot = by_arm.setdefault(arm, {"ok": 0, "error": 0})
        if status == "ok":
            slot["ok"] += 1
            n_ok += 1
        else:
            slot["error"] += 1
            n_err += 1
            errs.append(f"{oracle}/{arm}/seed{seed}: {err}")
    return {"ok": n_ok, "error": n_err, "by_arm": by_arm, "errors": errs}


def stage_sweep(a) -> bool:
    banner("sweep", "Stage B -- monitored live from results/runs_phase3/")
    import phase3_lib as L
    try:
        L.assert_prereg_intact()
    except RuntimeError as e:
        fail(str(e))
        return False

    try:
        jobs = L.build_sweep3(a.oracle or L.surviving_oracles3(), a.arm, a.seed)
    except RuntimeError as e:
        fail(str(e))
        return False

    RUNS3.mkdir(parents=True, exist_ok=True)
    pre = _sweep_state(RUNS3, {})
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"phase3_sweep_{time.strftime('%Y%m%d_%H%M%S')}.log"

    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "run_sweep_phase3.py")]
    if a.workers:
        cmd += ["--workers", str(a.workers)]
    for flag, vals in (("--oracle", a.oracle), ("--arm", a.arm), ("--seed", a.seed)):
        if vals:
            cmd += [flag, *[str(v) for v in vals]]
    print(f"  {len(jobs)} jobs, budget {L.PREREG3['budget']}, "
          f"{pre['ok'] + pre['error']} record(s) already on disk")
    print(f"  $ {' '.join(cmd)}")
    print(f"  log: {log}")
    rc = _run_monitored(cmd, log, total=len(jobs), label="Stage B", runs_dir=RUNS3)

    failed = L.sweep_failures3(jobs)
    st = _sweep_state(RUNS3, {})
    print(f"\n  complete: {st['ok']} ok, {st['error']} error, "
          f"{len(failed)} of {len(jobs)} job(s) without a complete ok record")
    for e in st["errors"][:10]:
        print(f"    {_c('31', 'error')} {e}")
    if len(st["errors"]) > 10:
        print(f"    ... and {len(st['errors']) - 10} more (see the records)")
    if failed:
        fail(f"sweep incomplete (runner exited {rc}); analysis would describe a partial grid")
        return False
    ok(f"all {len(jobs)} jobs have a complete ok record")
    return True


def _run_monitored(cmd, log_path: Path, total, label: str, runs_dir: Path = None) -> int:
    """Run `cmd`, tee to `log_path`, and redraw a live status block."""
    stop = threading.Event()
    t0 = time.time()
    cache: dict = {}
    base = _sweep_state(runs_dir, cache) if runs_dir else None
    base_done = (base["ok"] + base["error"]) if base else 0
    last_line = [""]

    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", bufsize=1,
                                env={**os.environ, "PYTHONPATH": os.pathsep.join(
                                    [str(SRC), str(VENDOR_ROOT),
                                     os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)})

        def pump():
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                s = line.rstrip()
                if s:
                    last_line[0] = s[:70]

        height = [0]

        def render() -> None:
            lines = [f"  {_c('1', label)}  elapsed {hms(time.time() - t0)}"]
            compact = f"  {label}  elapsed {hms(time.time() - t0)}"
            if runs_dir is not None and total:
                st = _sweep_state(runs_dir, cache)
                done = st["ok"] + st["error"]
                new = done - base_done
                frac = min(done / total, 1.0)
                bar = "#" * int(frac * 40)
                lines.append(f"  [{bar:<40}] {done}/{total}  "
                             f"{_c('32', str(st['ok']) + ' ok')}  "
                             f"{_c('31', str(st['error']) + ' err') if st['error'] else '0 err'}")
                eta = ""
                if new > 0:
                    rate = new / max(time.time() - t0, 1e-9)
                    left = total - done
                    eta = f"{rate * 60:.1f} runs/min   ETA {hms(left / rate) if rate > 0 else '?'}"
                    lines.append(f"  {eta}")
                for arm in sorted(st["by_arm"]):
                    c = st["by_arm"][arm]
                    lines.append(f"    {arm:<10} {c['ok']:>4} ok  {c['error']:>3} err")
                compact = (f"  {label}  {hms(time.time() - t0)}  {done}/{total}  "
                           f"{st['ok']} ok  {st['error']} err  {eta}")
            if last_line[0]:
                lines.append(f"  log> {last_line[0]}")
            if ANSI:
                if height[0]:
                    sys.stdout.write(f"\033[{height[0]}A")
                sys.stdout.write("".join(f"\033[2K{ln}\n" for ln in lines))
                height[0] = len(lines)
            else:
                sys.stdout.write(compact + "\n")
            sys.stdout.flush()

        def draw():
            while not stop.is_set():
                render()
                stop.wait(3.0 if ANSI else 10.0)

        tp = threading.Thread(target=pump, daemon=True)
        td = threading.Thread(target=draw, daemon=True)
        tp.start()
        td.start()
        try:
            rc = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            rc = 130
            print("\n  interrupted -- completed records are kept; rerun to resume")
        finally:
            stop.set()
            td.join(timeout=5)
            tp.join(timeout=5)
            render()                      # always leave the end state on screen
    print(f"  {label} finished in {hms(time.time() - t0)} (exit {rc})")
    return rc


# -------------------------------------------------------- analysis/figures/report
def _child(script: str, extra=()) -> bool:
    cmd = [sys.executable, "-u", str(ANALYSIS / script), *extra]
    print(f"  $ {' '.join(cmd)}")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(SRC), str(VENDOR_ROOT), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}
    rc = subprocess.call(cmd, cwd=str(ROOT), env=env)
    (ok if rc == 0 else fail)(f"{script} exited {rc}")
    return rc == 0


def stage_analysis(a) -> bool:
    banner("analysis", "criteria F/P/Q and the verdict, from the frozen modules")
    return _child("phase3_analysis.py")


def stage_figures(a) -> bool:
    banner("figures")
    return _child("phase3_figures.py")


def stage_report(a) -> bool:
    banner("report", "PHASE3_RESULTS.md -> .html -> .pdf, plus the file inventory")
    return _child("phase3_report.py")


# -------------------------------------------------------------------------- main
RUNNERS = {"preflight": stage_preflight, "gates": stage_gates, "pilot": stage_pilot,
           "freeze": stage_freeze, "sweep": stage_sweep, "analysis": stage_analysis,
           "figures": stage_figures, "report": stage_report}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help=f"comma-separated subset of: {','.join(STAGES)}")
    ap.add_argument("--workers", type=int, default=None, help="Stage B thread pool width")
    ap.add_argument("--oracle", nargs="*", default=None)
    ap.add_argument("--arm", nargs="*", default=None)
    ap.add_argument("--seed", nargs="*", type=int, default=None)
    ap.add_argument("--redo-pilot", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true",
                    help="run the later stages even if prerequisites are missing")
    a = ap.parse_args(argv)

    want = [s.strip() for s in a.only.split(",")] if a.only else list(STAGES)
    bad = [s for s in want if s not in RUNNERS]
    if bad:
        print(f"unknown stage(s): {', '.join(bad)}", file=sys.stderr)
        return 2

    print(_c("1", f"Phase 3 driver   root {ROOT}"))
    print(f"  stages: {' -> '.join(want)}")
    t0 = time.time()
    results = {}
    for s in want:
        try:
            results[s] = bool(RUNNERS[s](a))
        except KeyboardInterrupt:
            print("\ninterrupted")
            return 130
        except Exception as e:
            import traceback
            traceback.print_exc()
            fail(f"{s} raised {type(e).__name__}: {e}")
            results[s] = False
        if s == "preflight" and not results[s] and not a.skip_preflight:
            print("\nStopping: preflight found a missing prerequisite. The later stages "
                  "would produce error records, not results. Pass --skip-preflight to "
                  "override (and read the messages above first).")
            break
        if not results[s] and s in ("gates", "sweep", "freeze"):
            break

    banner("summary")
    for s in want:
        r = results.get(s)
        mark = _c("32", "ok") if r else (_c("31", "blocked") if r is False else "-")
        print(f"  {s:<10} {mark}")
    print(f"  total {hms(time.time() - t0)}")
    return 0 if all(results.get(s) for s in want) else 1


if __name__ == "__main__":
    sys.exit(main())
