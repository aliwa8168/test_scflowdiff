#!/usr/bin/env bash
# Run three pairs on one physical GPU. Use the same ID to resume a stopped queue.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[[ $# == 2 && $1 == --start-training && $2 =~ ^[a-zA-Z0-9_-]{1,64}$ ]] || exit 64
id=$2
q="output/setup/$id"
mkdir -p "$q"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-a03c9722-3bc7-c1ed-1d99-b492d649caf7
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 NUMBA_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
export XDG_CACHE_HOME="$PWD/.cache" NUMBA_CACHE_DIR="$PWD/.cache/numba" MPLCONFIGDIR="$PWD/.cache/mpl" MPLBACKEND=Agg TMPDIR="$PWD/.cache/tmp"
mkdir -p "$TMPDIR"
exec 9>>output/setup/smoke.lock
flock -n 9 || { echo 'GPU queue already locked'; exit 70; }
log(){ printf '%s %s\n' "$(date -Is)" "$*"; }
trap 'rc=$?; log "QUEUE_EXIT $rc"; echo "$rc" >"$q/exit_code"' EXIT
echo running >"$q/exit_code"
log "QUEUE_START $id"
check_gpu(){
  test "$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
}
check_gpu
exec 8>>output/setup/prepare_train.lock
flock 8
for split in train validation; do
  envs/xage-benchmark/bin/python -Bu model/benchmark/training/prepare.py "$split"
done
flock -u 8
exec 8>&-
worker(){
  local name=$1 key=$2 dest="output/$1/formal/$id"
  mkdir -p "$dest"
  # Reuse the parent's exclusive lock (open file description) across both workers.
  envs/xage-"$key"/bin/python -Bu -c '
import os,sys,fcntl,json
from pathlib import Path
assert os.path.samestat(os.fstat(9),os.stat("output/setup/smoke.lock"))
fcntl.flock(9,fcntl.LOCK_EX|fcntl.LOCK_NB)
sys.path.insert(0,"model/benchmark/training")
from formal import train,sha,PLANS
name,run_id=sys.argv[1:]
train(name,run_id)
root=Path("output")/name/"formal"/run_id
info=json.loads((root/"trained.json").read_text())
assert info["protocol"]==sha(root/"protocol.json")
assert [s.key for s in PLANS[name]]==[s["stage"] for s in info["stages"]]
for rec in info["stages"]:
    assert sha(root/rec["stage"]/"selected.pt")==rec["sha"]
print("TRAINED",name,run_id,flush=True)
' "$name" "$id" >>"$dest/training.log" 2>&1
}
failed=0
pair(){
  local group=$1 a=$2 b=$4 pa pb sa=0 sb=0 free
  check_gpu
  while :; do
    free=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free >= 48000 )); then break; fi
    log "WAIT_GPU1 group=$group free_MiB=$free"
    sleep 60
    check_gpu
  done
  log "START group=$group $a $b free_MiB=$free"
  worker "$a" "$3" & pa=$!
  worker "$b" "$5" & pb=$!
  wait "$pa" || sa=$?
  wait "$pb" || sb=$?
  log "END group=$group $a=$sa $b=$sb"
  if (( sa || sb )); then failed=1; fi
}
pair 1 scPair scpair JAMIE jamie
pair 2 MultiVI multivi multiDGD multidgd
pair 3 scDAU scdau scDiffusion-X scdiffx
exit "$failed"
