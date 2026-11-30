#!/usr/bin/env bash
# Chain the remaining local ladder backbones, re-analysing after each.
#
# Waits for whatever sweep is currently running, then runs reinvent and
# augmented_memory in turn. Each sweep is resume-safe, so killing this script
# loses nothing but the in-flight runs.
#
# Worker counts are deliberately lower for the language-model backbones: this
# box has 14 GB and graph_ga's 7 workers already peaked near the limit. reinvent
# and augmented_memory each hold a model, so they get 4.
#
#   nohup bash Ladder/run_remaining.sh > Ladder/run_remaining.log 2>&1 &
set -u
cd /home/saifarfi/Volumetric/MOSAIC
PY=~/mosaic-env/bin/python

log() { echo "[$(date '+%F %T')] $*"; }

wait_for_idle() {
  while [ "$(ps -eo cmd | grep -c '[s]pawn_main')" -gt 0 ]; do sleep 60; done
  sleep 10
}

analyse() {
  log "ANALYSE after $1"
  OMP_NUM_THREADS=1 $PY Ladder/analyze_ladder.py   2>&1 | tail -20
  OMP_NUM_THREADS=1 $PY Ladder/ladder_report.py    2>&1 | tail -3
  OMP_NUM_THREADS=1 $PY Ladder/make_figure.py      2>&1 | tail -3
  # Study 7 becomes evaluable the moment reinvent has a ladder curve.
  OMP_NUM_THREADS=1 $PY Ladder/analyze_payoff2.py  2>&1 | tail -14
}

log "waiting for the running sweep to finish"
wait_for_idle
log "idle. mol_ga records: $(ls Ladder/runs/*mol_ga* 2>/dev/null | wc -l)/135"
analyse mol_ga

for BB in reinvent augmented_memory; do
  n=$(ls Ladder/runs/*"${BB}"* 2>/dev/null | wc -l)
  if [ "$n" -ge 135 ]; then log "$BB already complete ($n/135), skipping"; continue; fi
  log "START $BB  (have $n/135, 4 workers)"
  OMP_NUM_THREADS=1 nice -n 5 $PY -u Ladder/run_ladder.py \
      --backbones "$BB" --workers 4 2>&1 \
    | grep -E '^\[|^rule|^grid|already complete|^sweep'
  log "END $BB  ($(ls Ladder/runs/*"${BB}"* 2>/dev/null | wc -l)/135)"
  wait_for_idle
  analyse "$BB"
done

log "ALL LOCAL BACKBONES ATTEMPTED"
log "final counts:"
for BB in graph_ga mol_ga reinvent augmented_memory; do
  printf '  %-18s %s/135\n' "$BB" "$(ls Ladder/runs/*"${BB}"* 2>/dev/null | wc -l)"
done
log "genetic_gfn needs a GPU; hand-off is Ladder/remote/"
echo "REMAINING_SWEEPS_DONE"
