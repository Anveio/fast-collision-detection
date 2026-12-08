#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
swift build -c release
echo "Built FastCollision, libFastCollisionC.dylib, and fcd-bench:"
ls -lh .build/release/libFastCollisionC.dylib .build/release/fcd-bench
