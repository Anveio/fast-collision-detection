#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
swift build -c release --product fcd-bench >/dev/null
.build/release/fcd-bench "$@"
