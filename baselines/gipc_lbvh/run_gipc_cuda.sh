#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
GIPC_DIR="${GIPC_DIR:-/tmp/GPU_IPC}"

if [[ ! -d "$GIPC_DIR/GPU_IPC" ]]; then
    echo "Cloning upstream KemengHuang/GPU_IPC (MPL-2.0) into $GIPC_DIR ..."
    git clone --depth 1 https://github.com/KemengHuang/GPU_IPC.git "$GIPC_DIR"
fi

ARCH="${FCD_CUDA_ARCH:-}"
if [[ -z "$ARCH" ]]; then
    SM="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '. ')"
    ARCH="sm_${SM}"
fi

echo "Building upstream GIPC Morton LBVH reference benchmark ($ARCH) ..."
nvcc -O3 -std=c++17 -arch="$ARCH" \
    -I"$GIPC_DIR/GPU_IPC" \
    "$ROOT_DIR/baselines/gipc_lbvh/bench_gipc_lbvh.cu" \
    "$GIPC_DIR/GPU_IPC/mlbvh.cu" \
    "$GIPC_DIR/GPU_IPC/cuda_cub_wrappers.cu" \
    -o /tmp/bench_gipc_lbvh

/tmp/bench_gipc_lbvh
