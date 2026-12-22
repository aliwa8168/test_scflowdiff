#!/usr/bin/env bash
# Rebuild a missing environment from the exact smoke snapshot on this server.
set -euo pipefail
cd "$(dirname "$0")/../.."
export UV_LINK_MODE=copy UV_NO_PROGRESS=1 UV_HTTP_TIMEOUT=120 UV_DEFAULT_INDEX=https://pypi.org/simple
for key in benchmark multivi multidgd scpair scdiffx; do
  envdir="$PWD/envs/xage-$key"
  lock="$PWD/output/setup/xage-$key.freeze.txt"
  if [[ "$key" != benchmark ]]; then lock="$PWD/model/benchmark/official4/envs/xage-$key.freeze.txt"; fi
  test -s "$lock"
  if [[ ! -d "$envdir" ]]; then
    case $key in
      benchmark) py=/usr/bin/python3.11 ;;
      multivi)
        py="$PWD/envs/runtime-uv/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12"
        if [[ ! -x "$py" ]]; then
          uv python install --no-bin --install-dir "$PWD/envs/runtime-uv" 3.12.13
        fi ;;
      *) py=3.10.20 ;;
    esac
    uv venv --python "$py" "$envdir"
    uv pip install --python "$envdir/bin/python" -r "$lock"
  fi
  uv pip check --python "$envdir/bin/python"
  uv pip freeze --python "$envdir/bin/python" | diff -u "$lock" -
done
