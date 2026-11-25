#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
project_root="$PWD"
action="${1:-check}"
backbone="${2:-tddi}"
case "$backbone" in
  tddi|ddinet|mfp) ;;
  *) echo "Usage: $0 {check|start|run|resume|status|follow} [tddi|ddinet|mfp]" >&2; exit 2 ;;
esac
output="${OUR_OUTPUT_ROOT:-$project_root/outputs/our_${backbone}_head_to_tail_seed0}"
python="${CIL_PYTHON:-$project_root/.venv/bin/python}"
args=(--backbone "$backbone" --output-root "$output")
if [[ -n "${ER_RUN_ROOT:-}" ]]; then args+=(--er-root "$ER_RUN_ROOT"); fi
log="$output/main.log"
archive="$output/our_${backbone}_head_to_tail_seed0_metrics_review.zip"

run_worker() {
  local code=0
  "$python" -u -m src.training.our_head_to_tail run "${args[@]}" || code=$?
  printf '%s\n' "$code" > "$output/exit_code.txt"
  return "$code"
}

case "$action" in
  check) exec "$python" -u -m src.training.our_head_to_tail check "${args[@]}" ;;
  run|start|resume)
    [[ ! -f "$output/full_manifest.json" ]] || { echo "[STOP] Output points to an existing base study." >&2; exit 1; }
    if [[ -n "${ER_RUN_ROOT:-}" ]]; then
      case "$(realpath -m -- "$output")/" in
        "$(realpath -m -- "$ER_RUN_ROOT")/"*) echo "[STOP] Choose an OUR output outside the source ER run." >&2; exit 1 ;;
      esac
    fi
    command -v flock >/dev/null || { echo "[ERROR] This launcher requires flock on the training server." >&2; exit 1; }
    mkdir -p "$output"
    exec 9>"$output/.our.lock"
    flock -n 9 || { echo "[RUNNING] $output"; exit 1; }
    : > "$output/exit_code.txt"
    if [[ "$action" == run ]]; then
      run_worker 2>&1 | tee -a "$log"
    else
      nohup bash "$project_root/scripts/run_our_head_to_tail_full.sh" _worker "$backbone" >> "$log" 2>&1 < /dev/null &
      printf '%s\n' "$!" > "$output/job.pid"
      echo "[STARTED] PID=$!  log=$log"
    fi
    ;;
  _worker)
    # The background worker inherits the locked descriptor across SSH disconnects.
    flock -n 9
    run_worker
    ;;
  status)
    if [[ -f "$output/.our.lock" ]] && ! flock -n "$output/.our.lock" true; then echo "[RUNNING]";
    elif [[ -s "$output/exit_code.txt" ]]; then echo "[FINISHED] exit_code=$(<"$output/exit_code.txt")";
    else echo "[NOT RUNNING]"; fi
    if [[ -f "$log" ]]; then tail -n 5 "$log"; fi
    if [[ -f "$archive" ]]; then echo "[ZIP] $archive"; fi
    ;;
  follow) exec tail -n 30 -F "$log" ;;
  *) echo "Usage: $0 {check|start|run|resume|status|follow} [tddi|ddinet|mfp]" >&2; exit 2 ;;
esac
