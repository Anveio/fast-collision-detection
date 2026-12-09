# FastCollision Leaderboard — Suite v3 (12 Scenarios)

All official entries are verified against the **frozen, independent exact CPU spatial-hash oracle** (`Sources/fcd-bench/Oracle.swift` / `cuda/bench/oracle.hpp`) across **12 dynamic temporal trajectories (Suite v3)** — 9 regular-grid stress scenes plus 3 unstructured, irregular-valence, ID-shuffled scenes (`10K Unstructured Fold`, `12K Irregular Sleeve`, `Coarse-on-Fine Contact`) — using median-of-3 GPU timing and 3-substep temporal recall (`VT` + `EE`).

See **[README.md](README.md)** for full project overview, **[AUTHORS.md](AUTHORS.md)** for all 23 contributors, and **[CONTRIBUTING.md](CONTRIBUTING.md)** for PR rules.

---

## 1. Apple Metal (`Apple M5`, `bash scripts/score.sh` — Suite v3, 12 scenes)

| Category | Backend | Sum GPU ms (12 scenes) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Challenger | `meshlet-knn (s=6)` (PR #58+) | **2.496 ms** | 99.9% | 99.0% | 99.4% | 97.4% | 0.31x | PASS |
| Hillclimb | `st-knn (hash s=2)` | **3.975 ms** | 99.9% | 99.7% | 99.7% | 99.1% | 0.31x | PASS |
| Hillclimb | `st-knn (hash s=1)` | **4.458 ms** | 100.0% | 99.7% | 99.9% | 99.2% | 0.31x | PASS |
| Hillclimb | `bvh8 (amort, s=2)` | **4.652 ms** | 100.0% | 98.2% | 98.8% | 97.7% | 0.52x | PASS |
| Hillclimb | `bvh8 (exact, s=1)` | **5.716 ms** | 100.0% | 100.0% | 100.0% | 100.0% | 0.31x | PASS |
| Reference | `grid-hash (exact)` | **30.008 ms** | 99.7% | 99.2% | 99.8% | 99.3% | 0.31x | PASS |

*External Suite v2 (9-scene) Metal references on Apple M5: `Metal Hardware RT` (`baselines/metal_rt/`) **42.280 ms**, `BVTT Front Tracking` (`baselines/bvtt_front/`, Tang et al. style) **64.675 ms**, vs. `st-knn (hash s=2)` **2.465 ms** on the same 9 scenes.*

---

## 2. NVIDIA CUDA (`Tesla T4`, `bash scripts/score_cuda.sh --device-only` — Suite v3, 12 scenes)

| Category | Backend | Sum GPU ms (12 scenes) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Challenger | `meshlet-knn (s=6)` (Metal + CUDA) | **2.112 ms** | 99.9% | 99.0% | 99.4% | 97.4% | 0.31x | PASS |
| Hillclimb | `st-knn (hash s=2)` | **4.234 ms** | 99.9% | 99.6% | 99.7% | 98.5% | 0.31x | PASS |
| Hillclimb | `bvh8 (amort, s=2)` | **5.380 ms** | 100.0% | 98.2% | 98.8% | 97.7% | 0.52x | PASS |
| Hillclimb | `st-knn (hash s=1)` | **5.422 ms** | 100.0% | 99.6% | 99.9% | 98.6% | 0.31x | PASS |
| Hillclimb | `bvh8 (exact, s=1)` | **6.428 ms** | 100.0% | 100.0% | 100.0% | 100.0% | 0.31x | PASS |
| Reference | `grid-hash (exact)` | **25.337 ms** | 99.7% | 99.1% | 99.8% | 99.3% | 0.31x | PASS |
| Reference | `Newton / Warp` (default `16/32` slots, PR #68) | **33.781 ms*** | 68.8% | 87.9% | 72.0% | 90.5% | 3923x | FAIL |
| Reference | `Newton / Warp` (overflow-free `201/351` slots) | **34.832 ms*** | 100.0% | 100.0% | 100.0% | 99.8% | 3923x | REF |
| Reference | `GIPC Morton LBVH` (`baselines/gipc_lbvh/`, 9 scenes, T4) | **299.354 ms** | exhaustive | exhaustive | — | — | — | REF |

*\*`Newton / Warp` was scored on Suite v3 in PR #68 on a separate GPU (~18× slower than `st-knn s=2` on that same GPU); default `16/32` slots silently drop 95M VT / 435M EE entries (`12.4%` VT Crit on 32K Fold).*

---

## 3. Pure NVIDIA Warp (`NVIDIA L40`, `bash scripts/score_warp.sh` — Suite v3, 12 scenes, PR #56 Snapshot)

Measured on an **NVIDIA L40** (CUDA 13.4) in PR [#56](https://github.com/LuckyIYI/fast-collision-detection/pull/56) (see **[docs/warp.md](docs/warp.md)** for per-scene numbers and source hashes). Note that CUDA `st-knn` and `bvh8` have since landed additional speed & recall wins (`#20`, `#70`, `#74`, `#75`, `#76`) plus CUDA `meshlet-knn`:

| Backend | Sum GPU ms (12 scenes, L40) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `warp st-knn` (`python/fast_collision_warp.py`, 4 threads/query + CUDA Graph) | **0.651 ms** | 99.92% | 99.15% | 99.73% | 97.75% | 0.31x | PASS |
| `cuda st-knn (hash s=2)` *(PR #56 baseline)* | **0.979 ms** | 99.78% | 99.56% | 99.55% | 98.18% | 0.31x | PASS |
| `cuda bvh8 (exact, s=1)` *(PR #56 baseline)* | **1.631 ms** | 100.00% | 100.00% | 100.00% | 100.00% | 0.31x | PASS |

---

## Historical Progression (`st-knn s=2` & `bvh8 exact` on Apple M5)

| Milestone | Suite | `st-knn (s=2)` Recall (VT/EE Crit) | `st-knn (s=2)` GPU ms | `bvh8 (exact)` Recall (VT/EE Crit) | `bvh8 (exact)` GPU ms |
|---|---|---:|---:|---:|---:|
| Early Baseline (PR #14) | Suite v2 (9 scenes) | `91.6% / 91.2%` | `2.184 ms` | `98.4% / 91.7%` | `5.302 ms` |
| Post Reverse-Feedback & Crease Guard (#17–#54) | Suite v3 (12 scenes) | `99.9% / 99.5%` | `4.504 ms` | `100.0% / 100.0%` | `6.008 ms` |
| Current `main` (#20, #21, #58, #60, #67, #74, #76, #77) | Suite v3 (12 scenes) | **`99.9% / 99.7%`** (`99.7% / 99.1%` Top-4) | **`3.975 ms`** (`meshlet-knn`: **`2.496 ms`**) | **`100.0% / 100.0%`** | **`5.716 ms`** |
