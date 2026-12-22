#!/usr/bin/env bash
# Installed in the server new_test directory.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONOPTIMIZE SCPOPFLOW_DATA_ROOT SCPOPFLOW_CLOCK_ROOT OFFICIAL4_TRAIN_ID
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
case "${1:-}" in
  --resume) batch="${2:-}" ;;
  --resume=*) batch="${1#--resume=}" ;;
  *) batch="" ;;
esac
if [[ "$batch" =~ ^[a-zA-Z0-9_-]{1,64}$ && -f "output/summary/five/$batch/deferred.json" ]]; then
  exec bash run_four.sh "$@"
fi
exec /usr/bin/python3.11 -I -B -u model/benchmark/five/pipeline.py "$@"
