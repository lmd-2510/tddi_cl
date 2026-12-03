#!/usr/bin/env bash
# Head-diagnostic batches on DDINet head-to-tail.
#   CIL_DIAGNOSTIC_WAVE=features (default)   : ER -> OPCM(task0) -> MagMax(task0), keeping final-model features
#   CIL_DIAGNOSTIC_WAVE=head_logits          : ER -> OPCM(task0) -> MagMax(task0), keeping final-task logits
#   CIL_DIAGNOSTIC_WAVE=wave1                : ER -> EWC -> TA -> OPCM(task0) -> MagMax(task0), no logits
# Each run: train -> diagnose (validation + test) -> keep small results -> delete its work directory.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${CIL_PYTHON:-$PROJECT_ROOT/.venv/bin/python}"
WAVE="${CIL_DIAGNOSTIC_WAVE:-features}"
case "$WAVE" in wave1|head_logits|features) ;; *) echo "[STOP] Unknown CIL_DIAGNOSTIC_WAVE=$WAVE" >&2; exit 2 ;; esac
BATCH_ROOT="$PROJECT_ROOT/outputs/diagnostic_${WAVE}_ddinet_head_to_tail_seed0"
SCRIPT_PATH="$PROJECT_ROOT/scripts/run_diagnostic_batch.sh"
ENTRY="$PROJECT_ROOT/src/training/diagnostic_batch.py"
ACTION="${1:-status}"
shift || true

running() {
  [[ -f "$BATCH_ROOT/job.pid" ]] || return 1
  local job_pid
  job_pid="$(<"$BATCH_ROOT/job.pid")"
  [[ "$job_pid" =~ ^[0-9]+$ ]] && kill -0 "$job_pid" 2>/dev/null
}

launch() {
  mkdir -p "$BATCH_ROOT"
  exec 9>"$BATCH_ROOT/.batch.lock"
  flock -n 9 || { echo "[STOP] The diagnostic batch is already running." >&2; exit 1; }
  CIL_DIAGNOSTIC_WAVE="$WAVE" nohup bash "$SCRIPT_PATH" _worker "$@" >> "$BATCH_ROOT/batch.log" 2>&1 < /dev/null &
  printf '%s\n' "$!" > "$BATCH_ROOT/job.pid"
  echo "[STARTED] wave=$WAVE PID=$(<"$BATCH_ROOT/job.pid")"
  echo "[PROGRESS] bash scripts/run_diagnostic_batch.sh status   |   follow"
  echo "[LOG] $BATCH_ROOT/batch.log"
}

case "$ACTION" in
  check)
    cd "$PROJECT_ROOT"
    # Builds the fingerprint cache and raw-identity fold artifacts when missing (same as the table runs).
    CIL_PYTHON="$PYTHON" bash scripts/run_ewc_ddinet_head_to_tail_full.sh prepare
    mkdir -p "$BATCH_ROOT"
    flock -n "$BATCH_ROOT/.batch.lock" "$PYTHON" "$ENTRY" check --wave "$WAVE" --root "$BATCH_ROOT"
    ;;
  start)
    if [[ -f "$BATCH_ROOT/state.json" ]]; then
      echo "[STOP] Saved progress exists in $BATCH_ROOT. Use resume." >&2; exit 1
    fi
    launch
    ;;
  resume)
    if [[ ! -f "$BATCH_ROOT/state.json" ]]; then
      echo "[STOP] No saved progress. Use start." >&2; exit 1
    fi
    if running; then echo "[STOP] The batch is still running." >&2; exit 1; fi
    # Optional: resume --accept-deviation <run> to accept a reproduction deviation and continue.
    launch "$@"
    ;;
  _worker)
    flock -n 9 || { echo "[STOP] Another diagnostic-batch operation holds the lock." >&2; exit 1; }
    cd "$PROJECT_ROOT"
    export CIL_COMPARISON_LOCK_FD=9
    exec "$PYTHON" -u "$ENTRY" run --wave "$WAVE" --root "$BATCH_ROOT" "$@"
    ;;
  stop)
    if ! running; then echo "[NOT RUNNING]"; exit 0; fi
    job_pid="$(<"$BATCH_ROOT/job.pid")"
    # The batch forwards SIGTERM to the current run's whole process group, records
    # the stop in state.json and exits; resume continues from the interrupted run.
    kill -TERM "$job_pid"
    for _ in $(seq 1 60); do
      kill -0 "$job_pid" 2>/dev/null || { echo "[STOPPED] PID=$job_pid. Use resume to continue."; exit 0; }
      sleep 1
    done
    echo "[STOP] PID=$job_pid still alive after 60 s; inspect with: ps -o pid,pgid,cmd -g \$(ps -o pgid= -p $job_pid)" >&2
    exit 1
    ;;
  status)
    echo "[WAVE] $WAVE ($BATCH_ROOT)"
    if running; then echo "[RUNNING] PID=$(<"$BATCH_ROOT/job.pid")"; else echo "[NOT RUNNING]"; fi
    "$PYTHON" "$ENTRY" status --wave "$WAVE" --root "$BATCH_ROOT"
    ;;
  follow) tail -n 60 -F "$BATCH_ROOT/batch.log" ;;
  *)
    echo "Usage: bash scripts/run_diagnostic_batch.sh {check|start|status|follow|stop|resume [--accept-deviation RUN]}" >&2
    exit 2
    ;;
esac
