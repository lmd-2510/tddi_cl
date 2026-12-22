#!/usr/bin/env bash
set -euo pipefail

# RCM2 = RCM + proxy-pair covariance (S1) + bounded merge step (S3).
# 2 runs (head-to-tail, shuffled) x TDDI x 3 members, same new head as the 54-run table.
# Another configuration needs its own root and flags (see scripts/run_rcm2_proxy.sh):
#   RCM2_ROOT=outputs/<name> RCM2_ARGS="--tau -1" bash scripts/run_rcm2.sh start
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${CIL_PYTHON:-$PROJECT_ROOT/.venv/bin/python}"
BATCH_ROOT="${RCM2_ROOT:-$PROJECT_ROOT/outputs/rcm2_tddi_seed0}"
read -r -a EXTRA <<< "${RCM2_ARGS:-}"
SCRIPT_PATH="$PROJECT_ROOT/scripts/run_rcm2.sh"
ENTRY="$PROJECT_ROOT/src/training/rcm2.py"
TABLE="$PROJECT_ROOT/study_assets/drug_descriptor_table"
ACTION="${1:-status}"

running() {
  [[ -f "$BATCH_ROOT/job.pid" ]] || return 1
  local job_pid
  job_pid="$(<"$BATCH_ROOT/job.pid")"
  [[ "$job_pid" =~ ^[0-9]+$ ]] && kill -0 "$job_pid" 2>/dev/null
}

descriptor_table() {
  # A table that includes the test split (older builds) is rebuilt from train+validation.
  if [[ ! -f "$TABLE/manifest.json" ]] || grep -q '"test"' "$TABLE/manifest.json"; then
    echo "[SETUP] building the drug descriptor table from train+validation"
    "$PYTHON" "$PROJECT_ROOT/scripts/build_drug_descriptor_table.py" --force
  fi
}

case "$ACTION" in
  table)
    descriptor_table
    ;;
  prepare|check)
    mkdir -p "$BATCH_ROOT"
    descriptor_table
    flock -n "$BATCH_ROOT/.batch.lock" "$PYTHON" "$ENTRY" "$ACTION" --root "$BATCH_ROOT" ${EXTRA[@]+"${EXTRA[@]}"}
    ;;
  start|resume)
    mkdir -p "$BATCH_ROOT"
    descriptor_table
    exec 9>"$BATCH_ROOT/.batch.lock"
    flock -n 9 || { echo "[STOP] The RCM2 run is already running or preparing." >&2; exit 1; }
    if [[ "$ACTION" == start && -f "$BATCH_ROOT/state.json" ]]; then
      echo "[STOP] Saved progress exists. Use resume." >&2; exit 1
    fi
    if [[ "$ACTION" == resume && ! -f "$BATCH_ROOT/state.json" ]]; then
      echo "[STOP] No saved RCM2 run. Use start." >&2; exit 1
    fi
    nohup bash "$SCRIPT_PATH" _worker >> "$BATCH_ROOT/batch.log" 2>&1 < /dev/null &
    printf '%s\n' "$!" > "$BATCH_ROOT/job.pid"
    echo "[STARTED] PID=$(<"$BATCH_ROOT/job.pid")"
    echo "[PROGRESS] $BATCH_ROOT/batch.log"
    echo "[RESULTS] $BATCH_ROOT/RCM_RESULTS.md (review ZIP: $BATCH_ROOT/rcm_review.zip)"
    ;;
  _worker)
    flock -n 9 || { echo "[STOP] Another comparison operation holds the lock." >&2; exit 1; }
    cd "$PROJECT_ROOT"
    export CIL_COMPARISON_LOCK_FD=9
    exec "$PYTHON" -u "$ENTRY" run --root "$BATCH_ROOT" ${EXTRA[@]+"${EXTRA[@]}"}
    ;;
  run)
    # Foreground worker for sbatch (--wrap "bash scripts/run_rcm2.sh run"); resumable, holds the lock.
    mkdir -p "$BATCH_ROOT"
    descriptor_table
    exec 9>"$BATCH_ROOT/.batch.lock"
    flock -n 9 || { echo "[STOP] The RCM2 run is already running or preparing." >&2; exit 1; }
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
  *) echo "Usage: bash scripts/run_rcm2.sh {table|prepare|check|start|resume|run|status|follow}" >&2; exit 2 ;;
esac
