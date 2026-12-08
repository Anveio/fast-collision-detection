#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
swiftc -O -parse-as-library "$ROOT_DIR/baselines/bvtt_front/BvttFrontBaseline.swift" -o /tmp/bench_bvtt_front
/tmp/bench_bvtt_front
