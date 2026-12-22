#!/usr/bin/env bash
# One-off continuation for a running six-model pass. Starts no new training.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
[[ $# == 3 && "$1" =~ ^[0-9a-zA-Z_-]+$ && "$2" =~ ^[0-9a-zA-Z_-]+$ && "$3" =~ ^(0|1|3)$ ]]
train=$1
run=$2
reps=$3
base="output/summary/scheme1/$run"
test -f "$base/console.log"
until grep -q '^exit_code=' "$base/console.log"; do
  if ! tmux has-session -t "eval_$run" 2>/dev/null; then
    grep -q '^exit_code=' "$base/console.log" && break
    echo "Evaluation session exited without a completion record"; exit 1
  fi
  sleep 10
done
grep -q '^exit_code=0$' "$base/console.log" || { echo "Six-model run failed"; exit 1; }
plot(){
  local count="$1"
  bash model/benchmark/profile_umap/render.sh "$run" "$count" >"$base/umap_$count.log" 2>&1
}
date '+%F %T %Z'
if [[ $reps == 0 ]]; then
  plot 6
else
  plot 6 &
  sixplot=$!
  rc=0
  bash model/benchmark/scheme1/scheme1.sh evaluate --start-evaluation "$train" "$run" all --diffx-repeats "$reps" >"$base/with_diffx.log" 2>&1 || rc=$?
  echo "seven_model_exit=$rc"
  if [[ $rc == 0 ]]; then
    plot 7 || rc=$?
  fi
  wait "$sixplot" || rc=$?
  [[ $rc == 0 ]] || exit "$rc"
fi
date '+%F %T %Z'
echo "Plots complete"
