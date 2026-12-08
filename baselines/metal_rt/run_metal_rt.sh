#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
swiftc -O -parse-as-library "$ROOT_DIR/baselines/metal_rt/MetalRtBaseline.swift" -o /tmp/bench_metal_rt
/tmp/bench_metal_rt
