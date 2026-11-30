#!/usr/bin/env bash
# Study 6 — the whole remaining pipeline, unattended, on a GPU node.
#
# Runs the three remaining backbones, then the analysis, then the tests, then
# builds deliverables/. Nothing here needs a human or an agent once it starts,
# which is the point: launch it, disconnect, and monitor with monitor.sh.
#
#   nohup bash Ladder/remote/run_all_remote.sh > Ladder/remote/pipeline.log 2>&1 &
#   bash Ladder/remote/monitor.sh            # progress, refreshes every 30 s
#
# RESUME-SAFE. Every sweep skips cells that already have a complete record, so
# killing this script and restarting it loses only the runs in flight. Re-running
# it after a crash is the correct recovery, not a repair.
#
# A FAILING BACKBONE DOES NOT STOP THE PIPELINE. A partially complete backbone is
# excluded by the analysis rather than averaged in, so finishing two of three is
# a real result and is better than finishing none. Failures are recorded in the
# stage log and in the manifest.
set -u

cd "$(dirname "$0")/../.." || exit 1
ROOT="$PWD"
PY="${PY:-python}"
WORKERS="${WORKERS:-4}"
STATE="Ladder/remote/.pipeline_state"
PIDFILE="Ladder/remote/.pipeline_pid"
LOGDIR="Ladder/remote/logs"
mkdir -p "$LOGDIR" deliverables

log()   { echo "[$(date '+%F %T')] $*"; }
stage() { echo "$1" > "$STATE"; log "STAGE $1"; }

trap 'stage "ABORTED"; log "aborted"; exit 130' INT TERM

echo $$ > "$PIDFILE"
log "pipeline start   pid=$$   workers=$WORKERS   python=$PY"
$PY -c "import torch;print('cuda',torch.cuda.is_available(),
torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" 2>&1 | tail -2

# ---------------------------------------------------------------- the sweeps
sweep() {                      # sweep <label> <command...>
  local label="$1"; shift
  local n; n=$(ls Ladder/runs/ 2>/dev/null | grep -c "$label")
  if [ "$n" -ge 135 ]; then
    log "$label already complete ($n/135) — skipping"
    return 0
  fi
  stage "SWEEP:$label"
  log "START $label (have $n/135)"
  "$@" > "$LOGDIR/$label.log" 2>&1
  local rc=$?
  n=$(ls Ladder/runs/ 2>/dev/null | grep -c "$label")
  log "END $label  rc=$rc  $n/135"
  [ "$rc" -ne 0 ] && log "NOTE $label exited non-zero; see $LOGDIR/$label.log"
  return 0
}

sweep reinvent \
  $PY -u Ladder/remote/run_lm_backbones.py --backbones reinvent --workers "$WORKERS"

sweep augmented_memory \
  $PY -u Ladder/remote/run_lm_backbones.py --backbones augmented_memory --workers "$WORKERS"

sweep genetic_gfn \
  $PY -u Ladder/remote/run_genetic_gfn.py

# ---------------------------------------------------------------- the analysis
stage "ANALYSIS"
for s in analyze_ladder ladder_report make_figure analyze_payoff2; do
  log "running $s.py"
  $PY "Ladder/$s.py" > "$LOGDIR/$s.log" 2>&1
  rc=$?
  log "  $s.py rc=$rc"
  tail -20 "$LOGDIR/$s.log"
done

stage "TESTS"
for t in test_ladder test_payoff2; do
  $PY "tests/$t.py" > "$LOGDIR/$t.log" 2>&1
  log "$t rc=$?  $(tail -2 "$LOGDIR/$t.log" | head -1)"
done

# ---------------------------------------------------------------- deliverables
stage "DELIVERABLES"
log "executing MOSAIC_final_analysis.ipynb"
$PY -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 \
    MOSAIC_final_analysis.ipynb > "$LOGDIR/nbconvert.log" 2>&1
NB_RC=$?
log "  notebook execute rc=$NB_RC"

if [ "$NB_RC" -eq 0 ]; then
  cp MOSAIC_final_analysis.ipynb deliverables/MOSAIC_final_analysis_executed.ipynb
  $PY -m jupyter nbconvert --to html \
      deliverables/MOSAIC_final_analysis_executed.ipynb >> "$LOGDIR/nbconvert.log" 2>&1
  $PY - <<'EOF' >> "$LOGDIR/nbconvert.log" 2>&1
try:
    import weasyprint
    weasyprint.HTML("deliverables/MOSAIC_final_analysis_executed.html") \
        .write_pdf("deliverables/MOSAIC_final_analysis_executed.pdf")
    print("pdf written")
except Exception as e:
    print(f"PDF FAILED: {type(e).__name__}: {e}")
EOF
  log "  pdf: $(tail -1 "$LOGDIR/nbconvert.log")"
else
  log "  NOTEBOOK FAILED — not patching it. See $LOGDIR/nbconvert.log"
fi

cp -f Ladder/ladder_analysis.json Ladder/payoff2_analysis.json \
      Ladder/LADDER_RESULTS.md Ladder/ladder_cells.csv Ladder/ladder_curves.csv \
      deliverables/ 2>/dev/null
cp -f figures_final/fig6_ladder_probe_payoff.png deliverables/ 2>/dev/null

# ---------------------------------------------------------------- the manifest
log "writing deliverables/RUN_MANIFEST.md"
{
  echo "# Study 6 remote run — manifest"
  echo
  echo "Generated $(date '+%F %T') by Ladder/remote/run_all_remote.sh"
  echo
  echo "## Environment"
  echo '```'
  echo "host         $(hostname)"
  echo "workers      $WORKERS"
  $PY - <<'EOF'
import importlib
for m in ("torch", "tdc", "sklearn", "rdkit", "numpy"):
    try:
        mod = importlib.import_module(m)
        print(f"{m:12s} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"{m:12s} NOT IMPORTABLE ({type(e).__name__})")
try:
    import torch
    print("cuda        ", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
except Exception:
    pass
EOF
  echo '```'
  echo
  echo "## Records per backbone"
  echo '```'
  for B in graph_ga mol_ga reinvent augmented_memory genetic_gfn; do
    printf '%-18s %s/135\n' "$B" "$(ls Ladder/runs/ 2>/dev/null | grep -c "$B")"
  done
  echo '```'
  echo
  echo "## Measured per-run wall-clock (from the records themselves)"
  echo '```'
  $PY - <<'EOF'
import json, glob, statistics as st
from collections import defaultdict
d = defaultdict(list)
for p in glob.glob("Ladder/runs/*.json"):
    try:
        r = json.load(open(p))
    except Exception:
        continue
    if r.get("status") == "ok" and r.get("elapsed_s"):
        d[r["backbone"]].append(float(r["elapsed_s"]))
for bb in sorted(d):
    v = d[bb]
    print(f"{bb:18s} n={len(v):3d}  median={st.median(v):8.1f}s  "
          f"mean={st.mean(v):8.1f}s  total={sum(v)/3600:6.1f} CPU-h")
EOF
  echo '```'
  echo
  echo "## Verdicts"
  echo '```'
  $PY - <<'EOF'
import json, pathlib
for f, keys in (("Ladder/ladder_analysis.json",
                 ("verdict", "matched_declared", "declared_modal_outcome")),
                ("Ladder/payoff2_analysis.json",
                 ("verdict", "study6_verdict_unchanged"))):
    p = pathlib.Path(f)
    if not p.exists():
        print(f"{f}: ABSENT"); continue
    a = json.loads(p.read_text())
    print(f"-- {f}")
    for k in keys:
        print(f"   {k}: {a.get(k)}")
    for c in ("C_RES", "C_SHAPE", "C_PAY", "C_SCALE"):
        if c in a and isinstance(a[c], dict) and "passed" in a[c]:
            print(f"   {c}.passed: {a[c]['passed']}")
    if "C_PAY2_PROSPECTIVE" in a:
        pr = a["C_PAY2_PROSPECTIVE"]
        print(f"   C_PAY2_PROSPECTIVE: evaluable={pr.get('evaluable')} "
              f"passed={pr.get('passed')} rate={pr.get('bound_violation_rate')} "
              f"n={pr.get('n_cells_in_domain')}")
EOF
  echo '```'
  echo
  echo "## Stage logs"
  echo '```'
  ls -la "$LOGDIR"
  echo '```'
  echo
  echo "Raw records are NOT in git (Ladder/.gitignore). They are the only copy of"
  echo "the evidence; keep ladder_runs_raw.tar.gz until the write-up is finished."
} > deliverables/RUN_MANIFEST.md

log "archiving raw records"
tar czf deliverables/ladder_runs_raw.tar.gz Ladder/runs/ 2>/dev/null
SZ=$(du -m deliverables/ladder_runs_raw.tar.gz 2>/dev/null | cut -f1)
log "  ladder_runs_raw.tar.gz = ${SZ:-?} MB"

stage "DONE"
log "=========================================================="
log "PIPELINE COMPLETE"
for B in graph_ga mol_ga reinvent augmented_memory genetic_gfn; do
  log "  $(printf '%-18s %s/135' "$B" "$(ls Ladder/runs/ 2>/dev/null | grep -c "$B")")"
done
log "deliverables/ is built. Raw archive is ${SZ:-?} MB."
log "If the archive is over 90 MB do NOT git add it; copy it across directly."
log "=========================================================="
rm -f "$PIDFILE"
echo "REMOTE_PIPELINE_DONE"
