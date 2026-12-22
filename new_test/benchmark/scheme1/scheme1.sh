#!/usr/bin/env bash
# No implicit training, no implicit evaluation. Keep ALL artifacts in new_test.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
root=$PWD
suite="$root/model/benchmark/scheme1"
src="$root/model/scPopFlow"
py="$root/envs/xage-scpopflow/bin/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export JAX_PLATFORMS=cpu NUMBA_NUM_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID
export XDG_CACHE_HOME="$root/.cache" NUMBA_CACHE_DIR="$root/.cache/numba" MPLCONFIGDIR="$root/.cache/mpl"
export MPLBACKEND=Agg TMPDIR="$root/.cache/tmp" TORCH_HOME="$root/.cache/torch"
unset SCPOPFLOW_DATA_ROOT SCPOPFLOW_CLOCK_ROOT PYTHONOPTIMIZE PYTHONPATH
mkdir -p "$TMPDIR"
usage() {
  printf '%s\n' 'Use check | train --start-training TRAIN_ID | evaluate --start-evaluation TRAIN_ID EVAL_ID MODEL_OR_six_OR_all [--diffx-repeats 1|3]'
  exit 64
}
( cd "$suite"; sha256sum --quiet -c SHA256SUMS )
( cd "$src"; sha256sum --quiet -c SERVER.sha256 )
case "${1:-}" in
  check)
    [[ $# == 1 ]] || usage
    export CUDA_VISIBLE_DEVICES=""
    PYTHONPATH="$src/src:$src" "$py" -Bu "$suite/checks.py"
    for x in MultiVI:multivi JAMIE:jamie multiDGD:multidgd scPair:scpair scDAU:scdau scDiffusion-X:scdiffx; do
      "envs/xage-${x#*:}/bin/python" -Bu "$suite/worker.py" "${x%:*}"
    done
    exit 0;;
  train) [[ $# == 3 && $2 == --start-training ]] || usage;;
  evaluate)
    [[ ($# == 5 || ($# == 7 && $6 == --diffx-repeats && ($7 == 1 || $7 == 3))) && $2 == --start-evaluation ]] || usage
    [[ $4 =~ ^[a-zA-Z0-9_-]{1,64}$ ]] || usage
    case "$5" in MultiVI|JAMIE|multiDGD|scPair|scDAU|scDiffusion-X|scPopFlow|all|six) ;; *) usage;; esac;;
  *) usage;;
esac
[[ $3 =~ ^[a-zA-Z0-9_-]{1,64}$ ]] || usage
export CUDA_VISIBLE_DEVICES="GPU-a03c9722-3bc7-c1ed-1d99-b492d649caf7"
test "$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
exec 9>output/setup/scpopflow_scheme1.lock
flock -n 9 || { echo 'Another Scheme 1 process holds the lock.'; exit 75; }
work="$root/output/scPopFlow/formal/$3"
if [[ ! -d "$work" ]]; then
  if [[ $1 == evaluate && ($5 == all || $5 == six || $5 == scPopFlow) ]]; then
    echo 'Train scPopFlow first.'; exit 66
  fi
  mkdir -p "$work"
  cp -R "$src"/{src,evaluation,resources,tests,.gitignore,README.md,requirements.txt,pyproject.toml,data_root.txt,SERVER.sha256} "$work/"
fi
test "$(realpath "$work")" = "$work"
cmp "$src/SERVER.sha256" "$work/SERVER.sha256"
( cd "$work"; sha256sum --quiet -c SERVER.sha256 )
export PYTHONPATH="$work/src:$work"
if [[ $1 == train ]]; then
  cd "$work"
  # The P1 package CLI also invokes evaluation.evaluate for its "train" command.
  # Call each training module directly, including the final scpopflow.train module.
  for phase in prepare autoencoder flow train; do
    printf 'Running scpopflow.%s\n' "$phase" | tee -a training.log
    "$py" -Bu -m "scpopflow.$phase" 2>&1 | tee -a training.log
  done
  "$py" -Bu -m scpopflow verify
else
  "$py" -Bu "$suite/run.py" "${@:2}" 2>&1 | tee -a "$work/scheme1_$4.log"
fi
