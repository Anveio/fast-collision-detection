#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/build_cuda.sh >/dev/null
.build/cuda/fcd-bench-cuda "$@"
