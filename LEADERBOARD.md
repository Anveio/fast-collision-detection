# FastCollision Leaderboard (`Apple M5` Reference Hardware)

All official entries are verified back-to-back on the maintainer's Apple M5 via `bash scripts/review_pr.sh <PR#>` against the frozen CPU spatial-hash oracle (`Sources/fcd-bench/Oracle.swift`, 5 dynamic temporal trajectories, median-of-3 GPU timing).

## Current `main` Baseline

| Backend | Sum GPU ms (5 scenes) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status | Author / PR |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `bvh8 (exact, s=1)` | **2.996 ms** | 96.4% | 91.1% | 96.6% | 87.4% | 0.32x | PASS | `@LuckyIYI` (initial) |
| `bvh8 (amort, s=2)` | **1.802 ms** | 83.3% | 73.5% | 81.0% | 73.5% | 0.32x | WARN | `@LuckyIYI` (initial) |
| `st-knn (hash s=2)` | **1.407 ms** | 96.3% | 90.0% | 95.1% | 77.0% | 0.31x | PASS | `@LuckyIYI` (VT-derived EE) |
| `st-knn (hash s=1)` | **1.478 ms** | 96.9% | 89.9% | 96.4% | 77.0% | 0.31x | PASS | `@LuckyIYI` (VT-derived EE) |
