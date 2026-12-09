# FastCollision Leaderboard — Suite v3 (12 Scenarios)

All official tables are **1 table per backend**, **maintainer-verified apples-to-apples on reference hardware** (**Apple M5** for Metal; the **exact same NVIDIA Tesla T4** for CUDA and Warp) against the frozen CPU spatial-hash oracle (`Sources/fcd-bench/Oracle.swift` / `cuda/bench/oracle.hpp`) across **12 dynamic temporal trajectories (Suite v3)** (`Invalid == 0` required on all 12 scenes).

---

## Recall-Target Tiers (Pareto Frontier)

Tiers are defined by **recall target, not by algorithm name**. Any method with tunable speed/recall configs (e.g., stride, probe budget, candidate cap) can be rated across **all 3 tiers** without slowing down its faster tier:

- **Tier 1 — Exact (`100.0%` VT & EE crit):** Zero misses.
- **Tier 2 — High-Recall (`≥ 99.5%` VT & EE crit):** Near-exact temporal collision detection.
- **Tier 3 — Fast (`≥ 95.0%` VT & EE crit):** Maximum GPU speed where ~1–5% lower recall is tolerable in closed-loop simulation.

> **Speed vs. Recall Policy:** Always-on recall improvements to an existing tier should stay within `≤ 1–5%` runtime cost. Larger speed sacrifices for marginal recall must preserve the faster config or expose a tunable budget so the method is rated in each tier independently.

---

## 1. Metal Backend (`Apple M5`, `bash scripts/score.sh` — Suite v3, 12 scenes)

| Tier | Method / Config | Sum GPU ms (12 scenes) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Tier 1 (Exact)** | `bvh8 (exact, s=1)` | **5.716 ms** | 100.0% | 100.0% | 100.0% | 100.0% | 0.31x | PASS |
| **Tier 2 (`≥99.5%`)** | `st-knn (hash s=2)` | **3.975 ms** | 99.9% | 99.7% | 99.7% | 99.1% | 0.31x | PASS |
| **Tier 2 (`≥99.5%`)** | `st-knn (hash s=1)` | **4.458 ms** | 100.0% | 99.7% | 99.9% | 99.2% | 0.31x | PASS |
| **Tier 3 (`≥95%`)** | `meshlet-knn (s=6)` | **2.496 ms** | 99.9% | 99.0% | 99.4% | 97.4% | 0.31x | PASS |
| **Tier 3 (`≥95%`)** | `bvh8 (amort, s=2)` | **4.652 ms** | 100.0% | 98.2% | 98.8% | 97.7% | 0.52x | PASS |
| Reference | `grid-hash (exact)` | **30.008 ms** | 99.7% | 99.2% | 99.8% | 99.3% | 0.31x | PASS |

*External Suite v2 (9-scene) Metal references on Apple M5: `Metal Hardware RT` (`baselines/metal_rt/`) **42.280 ms**, `BVTT Front Tracking` (`baselines/bvtt_front/`, Tang et al. style) **64.675 ms**, vs. `st-knn (hash s=2)` **2.465 ms** on the same 9 scenes.*

---

## 2. CUDA Backend (`NVIDIA Tesla T4`, `bash scripts/score_cuda.sh --device-only` — Suite v3, 12 scenes)

| Tier | Method / Config | Sum GPU ms (12 scenes) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Tier 1 (Exact)** | `bvh8 (exact, s=1)` | **6.228 ms** | 100.0% | 100.0% | 100.0% | 100.0% | 0.31x | PASS |
| **Tier 2 (`≥99.5%`)** | `st-knn (hash s=2)` | **4.339 ms** | 99.9% | 99.7% | 99.7% | 99.1% | 0.31x | PASS |
| **Tier 2 (`≥99.5%`)** | `st-knn (hash s=1)` | **5.455 ms** | 100.0% | 99.7% | 99.9% | 99.2% | 0.31x | PASS |
| **Tier 3 (`≥95%`)** | `meshlet-knn (s=6)` | **2.319 ms** | 99.9% | 99.0% | 99.4% | 97.5% | 0.31x | PASS |
| **Tier 3 (`≥95%`)** | `bvh8 (amort, s=2)` | **4.815 ms** | 100.0% | 98.2% | 98.8% | 97.7% | 0.52x | PASS |
| Reference | `grid-hash (exact)` | **25.874 ms** | 99.7% | 99.1% | 99.8% | 99.3% | 0.31x | PASS |
| Reference | `GIPC Morton LBVH` (`baselines/gipc_lbvh/`, 9 scenes) | **299.354 ms** | exhaustive | exhaustive | — | — | — | REF |

---

## 3. Warp Backend (`NVIDIA Tesla T4`, `bash scripts/score_warp.sh` — Suite v3, 12 scenes)

Measured on the **exact same NVIDIA Tesla T4** (`sm_75`, CUDA 13.4, Warp 1.20.0) as the CUDA table above (`a09ceb2`):

| Tier | Method / Config | Sum GPU ms (12 scenes) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Tier 1 (Exact)** | *(open)* | — | — | — | — | — | — | — |
| **Tier 2 (`≥99.5%`)** | *(open)* | — | — | — | — | — | — | — |
| **Tier 3 (`≥95%`)** | `warp st-knn` (`python/fast_collision_warp.py`) | **7.534 ms** | 99.9% | 99.3% | 99.7% | 98.4% | 0.31x | PASS |
| Reference | `Newton / Warp` (default `16/32` slots, PR #68*) | **33.781 ms*** | 68.8% | 87.9% | 72.0% | 90.5% | 3923x | FAIL |
| Reference | `Newton / Warp` (overflow-free `201/351` slots*) | **34.832 ms*** | 100.0% | 100.0% | 100.0% | 99.8% | 3923x | REF |

*\*`Newton / Warp` (PR [#68](https://github.com/LuckyIYI/fast-collision-detection/pull/68)) was scored on a separate GPU (~18× slower than `st-knn s=2` on that GPU; default `16/32` slots drop 95M VT / 435M EE entries). For contributor-reported NVIDIA L40 Warp numbers (`0.651 ms` at PR #56), see [docs/warp.md](docs/warp.md).*

---

## See Also
- **[README.md](README.md)** — quickstart, APIs, and open challenges
- **[AUTHORS.md](AUTHORS.md)** — all 23 paper co-authors & PR credits
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — 3-tier rules & submission checklist
