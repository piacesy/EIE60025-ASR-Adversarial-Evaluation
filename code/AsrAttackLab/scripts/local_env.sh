#!/usr/bin/env bash
# Source before launching a local PPU process. Does not alter host configuration.
if [ -n "${PPU_SDK:-}" ] && [ -d "$PPU_SDK" ]; then
  export PPU_HOME="$PPU_SDK"
  export PPU_PATH="$PPU_SDK"
  export CUDA_HOME="$PPU_SDK/CUDA_SDK"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$PPU_SDK/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PATH="$CUDA_HOME/bin:$PPU_SDK/bin:$PATH"
fi
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
export PYTHONFAULTHANDLER=1
export PYTHONUNBUFFERED=1
