#!/usr/bin/env bash
# CPU-only visualization in the existing UMAP environment.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
[[ ($# == 2 || $# == 3) && $1 =~ ^[a-zA-Z0-9_-]+$ && $2 =~ ^[1-7]$ ]]
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/.cache" NUMBA_CACHE_DIR="$PWD/.cache/numba" MPLCONFIGDIR="$PWD/.cache/mpl"
export MPLBACKEND=Agg TMPDIR="$PWD/.cache/tmp"
unset PYTHONPATH
( cd model/benchmark/profile_umap; sha256sum -c --quiet SHA256SUMS )
envs/xage-multivi/bin/python -Bu model/benchmark/profile_umap/render.py "$1" "$2" "${3:-pca}"
