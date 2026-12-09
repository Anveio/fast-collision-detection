# Contributing & Crowdsourced Co-Authorship

We are crowdsourcing a paper & open benchmark on **GPU Self-Collision Detection for Deformable Meshes (`st-knn` vs. `bvh8`)**.

If you ship a PR that **measurably improves speed or quality of either method**, **adds a strong new baseline**, or **fixes a real bug**, you become a **co-author** on the paper. No need to DM — just open a PR with your score!

## 1-Command Scoreboard (Suite v3 — 12 Scenarios)

```bash
# Apple Silicon (Metal)
bash scripts/score.sh

# NVIDIA GPU (CUDA)
bash scripts/score_cuda.sh --device-only
```

This builds `fcd-bench` in release mode and grades both `st-knn` and `bvh8` against a **frozen, independent exact CPU spatial-hash oracle** (`Sources/fcd-bench/Oracle.swift` / `cuda/bench/oracle.hpp`) across **12 dynamic over-time trajectories** (9 regular-grid scenes — shear, cold-start folding impact, sharp creases, 32K single-layer fold, tight twist, fast flick, coarse X-crossing — plus **3 unstructured, irregular-valence, ID-shuffled scenes**: `10K Unstructured Fold`, `12K Irregular Sleeve` 3D shell, and `Coarse-on-Fine Contact`).

## What Makes a Winning PR

Paste the Markdown output of `bash scripts/score.sh` (before & after on your machine) in your PR description. Valid wins include:

- **Faster at equal or better quality:** Lower `Sum GPU ms` without regressing `Avg VT Crit` / `Avg EE Crit` or bloating emitted pairs.
- **Higher quality at equal or better speed:** Higher `VT Crit` / `EE Crit` / `Top-4` recall (especially on **Folding Impact** cold-start or **32K**!) without slowing down GPU time.
- **Bug fix or cleaner algorithm:** Fixing edge-case missed contacts, false positives, numerical issues, or adding a clean new GPU backend / CUDA / WebGPU port.

## Rules of the Road
- **Focus PRs on the two active hillclimb targets (`st-knn` and `bvh8`):** Reference baselines (`grid-hash`, `Newton/Warp`, and external academic runners in `baselines/` / `python/bench_*`) are kept as close to upstream "as-is" as possible for fair paper comparisons — please do not submit micro-optimization PRs for reference baselines.
- **Do not edit `Sources/fcd-bench/Oracle.swift` or `cuda/bench/oracle.hpp`** unless fixing a documented oracle bug (in a separate bugfix PR).
- **Keep Metal and CUDA in parity:** Algorithmic changes to `st-knn` or `bvh8` should update both backends (`Sources/FastCollision/Resources/*.metal` and `cuda/src/*.cu`) in the same PR so the two backends stay 1:1.
- **Keep algorithms general:** No scene-specific heuristics or hardcoded mesh dimensions.
- **Zero illegal pairs:** `Invalid` must be `0` on every scenario, and `Bloat` must stay bounded (`<= 2.5x`).
- **Status definitions:**
  - `PASS`: `Invalid == 0`, `Bloat <= 2.5x`, `Avg VT Crit >= 90%`, `Avg EE Crit >= 80%`.
  - `WARN`: Valid output (`Invalid == 0`, `Bloat <= 2.5x`), but below the `90% / 80%` recall target (open hillclimb target!).
  - `FAIL`: Illegal pairs (`Invalid > 0`), excessive bloat (`> 2.5x`), or collapsed recall (`VT Crit < 50%` or `EE Crit < 20%`).
- **Core files to hack on:**
  - `core/` — shared C++17 mesh topology, BVH8 ordering/layout, config & per-step scheduling (used by both Metal via SwiftPM and CUDA via CMake/`build_cuda.*`)
  - `Sources/FastCollision/Resources/fcd_gpu_common.h` — shared GPU constants, uniform structs, and distance/hash/top-K math (included by both Metal `.metal` and CUDA `.cu`)
  - `Sources/FastCollision/Resources/StKnn.metal` & `cuda/src/st_knn.cu` — Spatio-Temporal k-NN kernels
  - `Sources/FastCollision/Resources/Bvh8.metal` & `cuda/src/bvh8.cu` — 8-wide FP16 GPU BVH8 kernels
  - `Sources/FastCollision/FastCollisionEngine.swift` & `cuda/src/fast_collision_engine.cu` — dispatch & scheduling
  - `Sources/FastCollision/CollisionMesh.swift` & `core/src/collision_mesh.cpp` — topology tables & tree ordering
