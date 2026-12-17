#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cuda_compiler="${NVCC:-}"
if [[ -z "$cuda_compiler" ]]; then
  cuda_compiler="$(command -v nvcc || true)"
  if [[ -z "$cuda_compiler" ]]; then
    for candidate in /usr/local/cuda-12.8/bin/nvcc /usr/local/cuda/bin/nvcc /usr/local/cuda-12/bin/nvcc; do
      if [[ -x "$candidate" ]]; then
        cuda_compiler="$candidate"
        break
      fi
    done
  fi
fi
if [[ -z "$cuda_compiler" || ! -x "$cuda_compiler" ]]; then
  echo 'CUDA compiler not found. Load CUDA, add its bin directory to PATH, or set NVCC to its executable path.' >&2
  exit 127
fi
mkdir -p target
"$cuda_compiler" -O3 -std=c++17 -arch=sm_90 cuda/worker.cu -o target/h100-worker
