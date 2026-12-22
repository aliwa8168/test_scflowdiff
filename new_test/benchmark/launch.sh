#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-a03c9722-3bc7-c1ed-1d99-b492d649caf7
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
export XDG_CACHE_HOME="$PWD/.cache" NUMBA_CACHE_DIR="$PWD/.cache/numba" MPLCONFIGDIR="$PWD/.cache/mpl" MPLBACKEND=Agg TMPDIR="$PWD/.cache/tmp"
mkdir -p "$TMPDIR" output/summary
exec 9>output/setup/smoke.lock
flock -n 9 || exit 70
test "$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
status=0
for name in "$@"; do
 case "$name" in
 MultiVI) key=multivi;; JAMIE) key=jamie;; multiDGD) key=multidgd;; scPair) key=scpair;; scDAU) key=scdau;; scDiffusion-X) key=scdiffx;; *) exit 2;; esac
 free=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)
 (( free >= 6500 )) || exit 75
 if [[ "${VERIFY_ONLY:-0}" = 1 ]]; then
   dest=$(ls -dt output/"$name"/smoke/*/ | head -1)
   test -f "$dest/passed.json"
 else
   dest="output/$name/smoke/$(date +%Y%m%dT%H%M%S)"
   mkdir -p "$dest"
   echo "start $dest"
   if ! envs/xage-$key/bin/python -u model/benchmark/smoke.py "$name" "$dest" >"$dest/run.log" 2>&1; then
     tail -14 "$dest/run.log"; status=1; continue
   fi
 fi
 echo "check $dest"
 if envs/xage-$key/bin/python -u model/benchmark/check_source.py "$name" "$dest" >"$dest/verify.log" 2>&1; then
   echo "ok $dest"
 else tail -14 "$dest/verify.log"; status=1; fi
done
exit "$status"
