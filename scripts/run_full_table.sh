#!/usr/bin/env bash
set -euo pipefail

# 54 runs: {head-to-tail, shuffled} x {TDDI, DDINet, MFP} x 9 methods, column order of the table.
# OPCM/MagMax use the task-0 base; every run gets the tau-norm + logit-adjustment head (validation-chosen)
# and is deleted as soon as its result is saved.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${CIL_PYTHON:-$PROJECT_ROOT/.venv/bin/python}"
BATCH_ROOT="$PROJECT_ROOT/outputs/full_table_newhead_seed0"
SCRIPT_PATH="$PROJECT_ROOT/scripts/run_full_table.sh"
ENTRY="$PROJECT_ROOT/src/training/full_table.py"
ACTION="${1:-status}"

running() {
  [[ -f "$BATCH_ROOT/job.pid" ]] || return 1
  local job_pid
  job_pid="$(<"$BATCH_ROOT/job.pid")"
  [[ "$job_pid" =~ ^[0-9]+$ ]] && kill -0 "$job_pid" 2>/dev/null
}

case "$ACTION" in
  prepare|check)
    mkdir -p "$BATCH_ROOT"
    flock -n "$BATCH_ROOT/.batch.lock" "$PYTHON" "$ENTRY" "$ACTION" --root "$BATCH_ROOT"
    ;;
  start|resume)
    mkdir -p "$BATCH_ROOT"
    exec 9>"$BATCH_ROOT/.batch.lock"
    flock -n 9 || { echo "[STOP] The full-table batch is already running or preparing." >&2; exit 1; }
    if [[ "$ACTION" == start && -f "$BATCH_ROOT/state.json" ]]; then
      echo "[STOP] Saved progress exists. Use resume." >&2; exit 1
    fi
    if [[ "$ACTION" == resume && ! -f "$BATCH_ROOT/state.json" ]]; then
      echo "[STOP] No saved full-table batch. Use start." >&2; exit 1
    fi
    nohup bash "$SCRIPT_PATH" _worker >> "$BATCH_ROOT/batch.log" 2>&1 < /dev/null &
    printf '%s\n' "$!" > "$BATCH_ROOT/job.pid"
    echo "[STARTED] PID=$(<"$BATCH_ROOT/job.pid")"
    echo "[PROGRESS] $BATCH_ROOT/batch.log"
    echo "[RESULTS] $BATCH_ROOT/MACRO_F1_NEW_HEAD.md (review ZIP: $BATCH_ROOT/full_table_review.zip)"
    ;;
  _worker)
    flock -n 9 || { echo "[STOP] Another comparison operation holds the lock." >&2; exit 1; }
    cd "$PROJECT_ROOT"
    export CIL_COMPARISON_LOCK_FD=9
    exec "$PYTHON" -u "$ENTRY" run --root "$BATCH_ROOT"
    ;;
  status)
    if running; then echo "[RUNNING] PID=$(<"$BATCH_ROOT/job.pid")"; else echo "[NOT RUNNING]"; fi
    if [[ -f "$BATCH_ROOT/state.json" ]]; then
      "$PYTHON" "$ENTRY" status --root "$BATCH_ROOT"
    else
      echo "[PENDING] The batch has no saved state yet."
    fi
    ;;
  follow) tail -n 60 -F "$BATCH_ROOT/batch.log" ;;
  *) echo "Usage: bash scripts/run_full_table.sh {prepare|check|start|resume|status|follow}" >&2; exit 2 ;;
esac
