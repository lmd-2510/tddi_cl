#!/usr/bin/env bash
set -euo pipefail

# RCM2 proxy: proxy-pair covariance kept (gamma = 1), bounded step OFF (--tau -1).
# Own root, so it never touches the finished RCM2 run (outputs/rcm2_tddi_seed0).
# Same actions as run_rcm2.sh: table|check|start|resume|run|status|follow
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export RCM2_ROOT="${RCM2_ROOT:-$PROJECT_ROOT/outputs/rcm2_proxy_seed0}"
export RCM2_ARGS="--tau -1 ${RCM2_ARGS:-}"   # extra flags (e.g. --min-available-gb 20) are appended
exec bash "$PROJECT_ROOT/scripts/run_rcm2.sh" "$@"
