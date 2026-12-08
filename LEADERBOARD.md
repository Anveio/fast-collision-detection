# FastCollision Leaderboard (`Apple M5` Reference Hardware)

All official entries are verified back-to-back on the maintainer's Apple M5 via `bash scripts/review_pr.sh <PR#>` against the frozen CPU spatial-hash oracle (`Sources/fcd-bench/Oracle.swift`, 9 dynamic temporal trajectories — Suite v2, median-of-3 GPU timing).

## Current `main` Baseline — Suite v2 (9 scenes)

| Backend | Sum GPU ms (9 scenes) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status | Author / PR |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `bvh8 (exact, s=1)` | **5.302 ms** | 98.4% | 91.7% | 97.5% | 86.1% | 0.29x | PASS | `@LuckyIYI`, `@oshapio` (#5), `@jaredmejia` (#6) |
| `bvh8 (amort, s=2)` | **3.501 ms** | 95.5% | 90.1% | 94.4% | 87.5% | 0.49x | PASS | `@matthewhamilton3141` (#2, #4), `@jaredmejia` (#6) |
| `st-knn (hash s=2)` | **2.184 ms** | 91.6% | 91.2% | 90.1% | 89.6% | 0.30x | PASS | `@LuckyIYI`, `@vaibhavviswanathan` (#1), `@jaredmejia` (#7), `@oshapio` (#10, #13), `@rakhimovv` (#14) |
| `st-knn (hash s=1)` | **2.400 ms** | 95.8% | 94.3% | 94.1% | 92.7% | 0.31x | PASS | `@LuckyIYI`, `@vaibhavviswanathan` (#1), `@jaredmejia` (#7), `@oshapio` (#10, #13) |

## NVIDIA CUDA (`Tesla T4`, CUDA 13.0, `--device-only` — PR [#9](https://github.com/LuckyIYI/fast-collision-detection/pull/9))

| Backend | Sum GPU ms (9 scenes) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status | Author / PR |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `bvh8 (exact, s=1)` | **5.718 ms** | 98.4% | 91.6% | 97.4% | 86.1% | 0.29x | PASS | `@maciekpoplawski` (#9) |
| `bvh8 (amort, s=2)` | **3.911 ms** | 95.5% | 89.9% | 94.4% | 87.4% | 0.49x | PASS | `@maciekpoplawski` (#9) |
| `st-knn (hash s=2)` | **1.799 ms** | 91.6% | 90.1% | 89.8% | 85.3% | 0.29x | PASS | `@maciekpoplawski` (#9) |
| `st-knn (hash s=1)` | **2.120 ms** | 95.8% | 93.0% | 93.9% | 88.1% | 0.30x | PASS | `@maciekpoplawski` (#9) |
