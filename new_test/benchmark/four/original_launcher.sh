#!/usr/bin/env bash
# Installed in the server new_test directory.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONOPTIMIZE SCPOPFLOW_DATA_ROOT SCPOPFLOW_CLOCK_ROOT OFFICIAL4_TRAIN_ID
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/python3.11 -I -B -u model/benchmark/five/pipeline.py "$@"
