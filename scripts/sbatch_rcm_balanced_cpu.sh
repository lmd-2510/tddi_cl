#!/usr/bin/env bash
set -euo pipefail

# RCM-B on CPU nodes: one job per (protocol, member) = 6 chains, then one aggregate job per protocol.
# The three members of a protocol are independent, so they run on separate nodes at the same time.
#
#   bash scripts/sbatch_rcm_balanced_cpu.sh print     # default: shows the 8 sbatch commands, submits nothing
#   bash scripts/sbatch_rcm_balanced_cpu.sh submit    # submits them (aggregate jobs wait for their 3 members)
#
# Overrides (environment): RCM_CPU_PARTITION, RCM_CPU_THREADS, RCM_CPU_MEM, RCM_CPU_TIME, RCM_CPU_PROTOCOLS.
# Results: outputs/rcm_balanced_cpu/<protocol>/{RCM_RESULTS.md,rcm_review.zip}; logs: outputs/rcm_balanced_cpu/logs.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${CIL_PYTHON:-$PROJECT_ROOT/.venv/bin/python}"
PARTITION="${RCM_CPU_PARTITION:-LocalQ}"
THREADS="${RCM_CPU_THREADS:-128}"
MEMORY="${RCM_CPU_MEM:-128G}"
TIME_LIMIT="${RCM_CPU_TIME:-12:00:00}"
PROTOCOLS="${RCM_CPU_PROTOCOLS:-head_to_tail shuffled}"
LOGS="$PROJECT_ROOT/outputs/rcm_balanced_cpu/logs"
MODE="${1:-print}"

case "$MODE" in
  print|submit) ;;
  *) echo "Usage: bash scripts/sbatch_rcm_balanced_cpu.sh {print|submit}" >&2; exit 2 ;;
esac
[[ "$MODE" == submit ]] && mkdir -p "$LOGS"

submit() {   # prints the job id (a placeholder in print mode)
  if [[ "$MODE" == print ]]; then
    echo "sbatch $*" >&2
    echo "<job-id>"
  else
    sbatch --parsable "$@"
  fi
}

for protocol in $PROTOCOLS; do
  ids=()
  for member in 0 1 2; do
    id="$(submit -p "$PARTITION" -N 1 -n 1 -c "$THREADS" --mem="$MEMORY" --time="$TIME_LIMIT" \
      -J "rcmb-${protocol:0:1}-m${member}" -o "$LOGS/%x_%j.log" \
      --wrap "cd $PROJECT_ROOT && exec $PYTHON -u scripts/rcm_cpu.py --balanced --protocol $protocol --member $member")"
    ids+=("$id")
  done
  dependency="afterok:$(IFS=:; echo "${ids[*]}")"
  submit -p "$PARTITION" -N 1 -n 1 -c 32 --mem=64G --time=04:00:00 -J "rcmb-${protocol:0:1}-agg" \
    -o "$LOGS/%x_%j.log" --dependency="$dependency" --kill-on-invalid-dep=yes \
    --wrap "cd $PROJECT_ROOT && exec $PYTHON -u scripts/rcm_cpu.py --balanced --protocol $protocol --aggregate" >/dev/null
  echo "[$protocol] members: ${ids[*]}; aggregate after them"
done
[[ "$MODE" == print ]] && echo "[print] nothing was submitted."
exit 0
