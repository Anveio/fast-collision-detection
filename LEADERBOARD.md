# FastCollision Leaderboard (`Apple M5` Reference Hardware)

All official entries are verified back-to-back on the maintainer's Apple M5 via `bash scripts/review_pr.sh <PR#>` against the frozen CPU spatial-hash oracle (`Sources/fcd-bench/Oracle.swift`, 5 dynamic temporal trajectories, median-of-3 GPU timing).

## Current `main` Baseline

| Backend | Sum GPU ms (5 scenes) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status | Author / PR |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `bvh8 (exact, s=1)` | **2.682 ms** | 97.3% | 92.2% | 96.8% | 87.5% | 0.32x | PASS | `@LuckyIYI`, `@oshapio` (#5), `@jaredmejia` (#6) |
| `bvh8 (amort, s=2)` | **1.902 ms** | 96.9% | 89.6% | 95.5% | 88.2% | 0.59x | PASS | `@matthewhamilton3141` (#2, #4), `@jaredmejia` (#6) |
| `st-knn (hash s=2)` | **1.183 ms** | 96.3% | 92.6% | 95.1% | 86.2% | 0.34x | PASS | `@LuckyIYI`, `@vaibhavviswanathan` (#1), `@jaredmejia` (#7) |
| `st-knn (hash s=1)` | **1.214 ms** | 96.9% | 92.5% | 96.4% | 86.4% | 0.34x | PASS | `@LuckyIYI`, `@vaibhavviswanathan` (#1), `@jaredmejia` (#7) |
