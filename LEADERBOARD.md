# FastCollision Leaderboard (`Apple M5` Reference Hardware)

All official entries are verified back-to-back on the maintainer's Apple M5 via `bash scripts/review_pr.sh <PR#>` against the frozen CPU spatial-hash oracle (`Sources/fcd-bench/Oracle.swift`, 9 dynamic temporal trajectories — Suite v2, median-of-3 GPU timing).

## Current `main` Baseline — Suite v2 (9 scenes)

| Backend | Sum GPU ms (9 scenes) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status | Author / PR |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `bvh8 (exact, s=1)` | **6.006 ms** | 98.4% | 91.7% | 97.5% | 86.1% | 0.29x | PASS | `@LuckyIYI`, `@oshapio` (#5), `@jaredmejia` (#6) |
| `bvh8 (amort, s=2)` | **3.709 ms** | 95.5% | 90.1% | 94.4% | 87.5% | 0.49x | PASS | `@matthewhamilton3141` (#2, #4), `@jaredmejia` (#6) |
| `st-knn (hash s=2)` | **2.013 ms** | 91.6% | 91.2% | 90.0% | 86.4% | 0.29x | PASS | `@LuckyIYI`, `@vaibhavviswanathan` (#1), `@jaredmejia` (#7), `@oshapio` (#10) |
| `st-knn (hash s=1)` | **2.464 ms** | 95.8% | 94.3% | 94.1% | 89.3% | 0.30x | PASS | `@LuckyIYI`, `@vaibhavviswanathan` (#1), `@jaredmejia` (#7), `@oshapio` (#10) |
