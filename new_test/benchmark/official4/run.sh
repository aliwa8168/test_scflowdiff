#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
here=model/benchmark/official4
mode=${1:?specify smoke or train}
id=${2:?specify a new run ID}
shift 2
[[ "$id" =~ ^[a-zA-Z0-9_-]{1,64}$ && $# -gt 0 ]] || exit 2
case "$mode" in
 smoke) area=smoke ;;
 train) area=formal ;;
 *) exit 2 ;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-a03c9722-3bc7-c1ed-1d99-b492d649caf7
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
export XDG_CACHE_HOME="$PWD/.cache" NUMBA_CACHE_DIR="$PWD/.cache/numba" MPLCONFIGDIR="$PWD/.cache/mpl" MPLBACKEND=Agg TMPDIR="$PWD/.cache/tmp" WANDB_MODE=disabled WANDB_DISABLED=true
export TORCH_HOME="$PWD/.cache/torch" JAX_PLATFORMS=cpu
mkdir -p "$TMPDIR" output/setup
exec 9>output/setup/official4_gpu1.lock
flock -n 9 || exit 70
for name in "$@"; do
 case "$name" in
 MultiVI) key=multivi;; multiDGD) key=multidgd;; scPair) key=scpair;; scDiffusion-X) key=scdiffx;; *) exit 2;;
 esac
 dest="output/$name/$area/$id"
 test "$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
 mkdir -p "output/$name/$area"
 mkdir "$dest"
 echo "$(date -Is) begin $dest"
 if ! LD_LIBRARY_PATH="$PWD/envs/xage-$key/lib:${LD_LIBRARY_PATH:-}" envs/xage-$key/bin/python -B -u "$here/main.py" "$mode" "$name" "$id" > "$dest/run.log" 2>&1; then
    tail -25 "$dest/run.log"; exit 1
 fi
 test -s "$dest/complete.json"
 echo "$(date -Is) complete $dest"
done
