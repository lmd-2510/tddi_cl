#!/usr/bin/env bash
set -euo pipefail

# RCM-B = RCM with a class-balanced input Gram (each class adds equal mass; nothing else changes).
# 2 runs (head-to-tail, shuffled) x TDDI x 3 members, same new head as the 54-run table.
# Actions: check | start | resume | run | status | follow     (run = foreground, for sbatch)
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${CIL_PYTHON:-$PROJECT_ROOT/.venv/bin/python}"
BATCH_ROOT="${RCM_BALANCED_ROOT:-$PROJECT_ROOT/outputs/rcm_balanced_tddi_seed0}"
SCRIPT_PATH="$PROJECT_ROOT/scripts/run_rcm_balanced.sh"
ENTRY="$PROJECT_ROOT/src/training/rcm_balanced.py"
ACTION="${1:-status}"
read -r -a EXTRA <<< "${RCM_BALANCED_ARGS:-}"

running() {
  [[ -f "$BATCH_ROOT/job.pid" ]] || return 1
  local job_pid
  job_pid="$(<"$BATCH_ROOT/job.pid")"
  [[ "$job_pid" =~ ^[0-9]+$ ]] && kill -0 "$job_pid" 2>/dev/null
}

case "$ACTION" in
  prepare|check)
    mkdir -p "$BATCH_ROOT"
    flock -n "$BATCH_ROOT/.batch.lock" "$PYTHON" "$ENTRY" "$ACTION" --root "$BATCH_ROOT" ${EXTRA[@]+"${EXTRA[@]}"}
    ;;
  start|resume)
    mkdir -p "$BATCH_ROOT"
    exec 9>"$BATCH_ROOT/.batch.lock"
    flock -n 9 || { echo "[STOP] The RCM-B run is already running or preparing." >&2; exit 1; }
    if [[ "$ACTION" == start && -f "$BATCH_ROOT/state.json" ]]; then
      echo "[STOP] Saved progress exists. Use resume." >&2; exit 1
    fi
    if [[ "$ACTION" == resume && ! -f "$BATCH_ROOT/state.json" ]]; then
      echo "[STOP] No saved RCM-B run. Use start." >&2; exit 1
    fi
    nohup bash "$SCRIPT_PATH" _worker >> "$BATCH_ROOT/batch.log" 2>&1 < /dev/null &
    printf '%s\n' "$!" > "$BATCH_ROOT/job.pid"
    echo "[STARTED] PID=$(<"$BATCH_ROOT/job.pid")"
    echo "[PROGRESS] $BATCH_ROOT/batch.log"
    echo "[RESULTS] $BATCH_ROOT/RCM_RESULTS.md (review ZIP: $BATCH_ROOT/rcm_review.zip; the 'rcm' row is RCM-B)"
    ;;
  _worker)
    flock -n 9 || { echo "[STOP] Another comparison operation holds the lock." >&2; exit 1; }
    cd "$PROJECT_ROOT"
    export CIL_COMPARISON_LOCK_FD=9
    exec "$PYTHON" -u "$ENTRY" run --root "$BATCH_ROOT" ${EXTRA[@]+"${EXTRA[@]}"}
    ;;
  run)
    mkdir -p "$BATCH_ROOT"
    exec 9>"$BATCH_ROOT/.batch.lock"
    flock -n 9 || { echo "[STOP] The RCM-B run is already running or preparing." >&2; exit 1; }
    printf '%s\n' "$$" > "$BATCH_ROOT/job.pid"   # exec keeps this PID, so status sees the run
    cd "$PROJECT_ROOT"
    export CIL_COMPARISON_LOCK_FD=9
    exec "$PYTHON" -u "$ENTRY" run --root "$BATCH_ROOT" ${EXTRA[@]+"${EXTRA[@]}"}
    ;;
  status)
    if running; then echo "[RUNNING] PID=$(<"$BATCH_ROOT/job.pid")"; else echo "[NOT RUNNING]"; fi
    if [[ -f "$BATCH_ROOT/state.json" ]]; then
      "$PYTHON" "$ENTRY" status --root "$BATCH_ROOT" ${EXTRA[@]+"${EXTRA[@]}"}
    else
      echo "[PENDING] The batch has no saved state yet."
    fi
    ;;
  follow) tail -n 60 -F "$BATCH_ROOT/batch.log" ;;
  *) echo "Usage: bash scripts/run_rcm_balanced.sh {check|start|resume|run|status|follow}" >&2; exit 2 ;;
esac
