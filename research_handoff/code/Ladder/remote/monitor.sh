#!/usr/bin/env bash
# Live progress for Ladder/remote/run_all_remote.sh. Refreshes every 30 s.
#
#   bash Ladder/remote/monitor.sh
#
# Read-only: it counts record files and reads the stage marker. It cannot
# disturb the run, and closing it does not stop anything. Ctrl-C to quit.
set -u
cd "$(dirname "$0")/../.." || exit 1

INTERVAL="${INTERVAL:-30}"
STATE="Ladder/remote/.pipeline_state"
PIDFILE="Ladder/remote/.pipeline_pid"
LOGDIR="Ladder/remote/logs"
TOTAL=405                       # 3 remaining backbones x 135 cells

bar() {                         # bar <done> <total> <width>
  local d=$1 t=$2 w=$3 f
  [ "$t" -le 0 ] && t=1
  f=$(( d * w / t ))
  [ "$f" -gt "$w" ] && f=$w
  printf '['
  [ "$f" -gt 0 ] && printf '%0.s#' $(seq 1 "$f")
  [ $(( w - f )) -gt 0 ] && printf '%0.s.' $(seq 1 $(( w - f )))
  printf ']'
}

count() { ls Ladder/runs/ 2>/dev/null | grep -c "$1"; }

while :; do
  clear 2>/dev/null || printf '\033[H\033[2J'
  NOW=$(date '+%F %T')
  ST=$(cat "$STATE" 2>/dev/null || echo "NOT STARTED")
  # Liveness from the pipeline's OWN pid file, not a pattern match: a pgrep for
  # the script name also matches anything merely mentioning it, which reads as
  # RUNNING when nothing is.
  PPID_=$(cat "$PIDFILE" 2>/dev/null || echo "")
  if [ -n "$PPID_" ] && kill -0 "$PPID_" 2>/dev/null; then ALIVE=1; else ALIVE=0; fi

  echo "=============================================================================="
  echo " MOSAIC Study 6 — remote pipeline            $NOW"
  echo "=============================================================================="
  printf " stage        %s\n" "$ST"
  if [ "$ALIVE" -gt 0 ]; then
    printf " pipeline     RUNNING (pid %s)\n" "$PPID_"
  elif [ "$ST" = "DONE" ]; then
    printf " pipeline     FINISHED\n"
  else
    printf " pipeline     NOT RUNNING  <-- if stage is not DONE, it died; relaunch\n"
  fi
  NW=$(pgrep -fc 'spawn_main' 2>/dev/null); NW=${NW:-0}
  printf " workers      %s worker processes busy\n" "$NW"
  echo "------------------------------------------------------------------------------"

  # ---- per-backbone
  DONE_NEW=0
  for B in reinvent augmented_memory genetic_gfn; do
    N=$(count "$B"); DONE_NEW=$(( DONE_NEW + N ))
    PCT=$(( N * 100 / 135 ))
    printf " %-17s %s %3d%%  %3d/135\n" "$B" "$(bar "$N" 135 28)" "$PCT" "$N"
  done
  echo "------------------------------------------------------------------------------"
  for B in graph_ga mol_ga; do
    printf " %-17s %s 100%%  %3d/135   (done earlier)\n" \
           "$B" "$(bar 135 135 28)" "$(count "$B")"
  done
  echo "------------------------------------------------------------------------------"
  PCT=$(( DONE_NEW * 100 / TOTAL ))
  printf " OVERALL (new)     %s %3d%%  %3d/%d runs\n" \
         "$(bar "$DONE_NEW" "$TOTAL" 28)" "$PCT" "$DONE_NEW" "$TOTAL"

  # ---- rate and ETA, from the mtime of the oldest and newest new record
  if [ "$DONE_NEW" -gt 1 ]; then
    FIRST=$(ls -tr Ladder/runs/ 2>/dev/null \
            | grep -E 'reinvent|augmented_memory|genetic_gfn' | head -1)
    LAST=$(ls -t Ladder/runs/ 2>/dev/null \
           | grep -E 'reinvent|augmented_memory|genetic_gfn' | head -1)
    if [ -n "$FIRST" ] && [ -n "$LAST" ]; then
      T0=$(stat -c %Y "Ladder/runs/$FIRST" 2>/dev/null || echo 0)
      T1=$(stat -c %Y "Ladder/runs/$LAST"   2>/dev/null || echo 0)
      SPAN=$(( T1 - T0 ))
      if [ "$SPAN" -gt 60 ]; then
        PER=$(( SPAN / (DONE_NEW - 1) ))
        LEFT=$(( (TOTAL - DONE_NEW) * PER ))
        printf " rate              %d s per run   ETA %d h %02d min for the rest\n" \
               "$PER" "$(( LEFT / 3600 ))" "$(( (LEFT % 3600) / 60 ))"
      fi
    fi
  else
    echo " rate              (waiting for the second record to measure a rate)"
  fi

  echo "=============================================================================="
  echo " last 6 lines of the active stage log:"
  LOG=$(ls -t "$LOGDIR"/*.log 2>/dev/null | head -1)
  if [ -n "$LOG" ]; then
    echo " ($LOG)"
    tail -6 "$LOG" | sed 's/^/   /'
  else
    echo "   (no stage log yet)"
  fi
  echo "=============================================================================="
  echo " refreshing every ${INTERVAL}s — Ctrl-C to quit (does not stop the run)"
  sleep "$INTERVAL"
done
