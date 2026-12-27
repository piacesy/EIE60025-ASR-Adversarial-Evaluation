#!/usr/bin/env bash
set -eo pipefail
ops=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
lab=$(realpath "$ops/../AsrAttackLab")
cd "$lab"
source scripts/local_env.sh
export PYTHONPATH="$lab/src:$lab/scripts"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export NEMO_CACHE_DIR="$ops/state/nemo"
if [[ -n "${ACCL_DIR:-}" && -d "$ACCL_DIR" ]]; then
    export LD_LIBRARY_PATH="$ACCL_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
