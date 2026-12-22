#!/usr/bin/env bash
# Formal runs only. This entry point is never used by run500.sh.
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ $# != 3 || $1 != --start-training || ! $3 =~ ^[a-zA-Z0-9_-]{1,64}$ ]]; then
  echo 'Requires --start-training MODEL RUN_ID. For timing use run500.sh.' >&2
  exit 64
fi
name=$2
id=$3
case "$name" in
  MultiVI) key=multivi;; JAMIE) key=jamie;; multiDGD) key=multidgd;;
  scPair) key=scpair;; scDAU) key=scdau;; scDiffusion-X) key=scdiffx;;
  *) exit 2;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-a03c9722-3bc7-c1ed-1d99-b492d649caf7
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 NUMBA_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
export XDG_CACHE_HOME="$PWD/.cache" NUMBA_CACHE_DIR="$PWD/.cache/numba" MPLCONFIGDIR="$PWD/.cache/mpl" MPLBACKEND=Agg TMPDIR="$PWD/.cache/tmp"
mkdir -p "$TMPDIR" output/setup
test "$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
exec 8>output/setup/prepare_train.lock
flock 8
for split in train validation;do
  envs/xage-benchmark/bin/python -Bu model/benchmark/training/prepare.py "$split"
done
flock -u 8
free=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 42000 )) || exit 75
dest="output/$name/formal/$id"
mkdir -p "$dest"
envs/xage-$key/bin/python -Bu model/benchmark/training/formal.py "$name" --run-id "$id" --start-training 2>&1 | tee -a "$dest/training.log"

