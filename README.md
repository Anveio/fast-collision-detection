# FastCollision (`st-knn` vs. `bvh8` on Apple Metal)

A standalone, zero-dependency GPU self-collision detection module & **crowdsourced open benchmark** for deformable meshes and cloth on Apple Silicon (Metal 3/4):

- **`st-knn`** (*Spatio-Temporal k-NN*): Graph-JFA Top-K temporal propagation + alternating lossy rotating spatial hash sampler. Read the 1-page mini-paper: **[docs/st_knn_paper.html](docs/st_knn_paper.html)**.
- **`bvh8`** (*Newton-Style 8-Wide BVH8*): 96-byte conservative FP16 8-wide GPU BVH8 with component-aware spatial-median splits and 3-dispatch fused refit + query.

> **Crowdsourced Paper Experiment:** Want to become a co-author? Ship a PR that improves speed or quality of either `st-knn` or `bvh8`, adds a stronger baseline, or fixes a bug. See **[CONTRIBUTING.md](CONTRIBUTING.md)** for the rules — no need to DM, just paste your `bash scripts/score.sh` output in a PR!

---

## 1-Command Scoreboard (~8 seconds, Zero Dependencies)

```bash
git clone https://github.com/LuckyIYI/fast-collision-detection
cd fast-collision-detection
bash scripts/score.sh
```

Grades both `st-knn` and `bvh8` against a **frozen, independent exact CPU spatial-hash oracle** (`Sources/fcd-bench/Oracle.swift`) across **4 dynamic over-time trajectories** (`8K Two-Layer Shear`, `8K Folding Impact`, `8K Single-Layer Fold`, `32K Two-Layer Shear`), reporting hardware GPU `ms/step`, 3-substep temporal recall on critical near-penetration contacts (`d < 0.5r`) and Top-4 contacts (`VT` + `EE`), bloat ratio, and illegal-pair count.

### Current Baseline Scoreboard (`Apple M5`)

| Backend | Sum GPU ms (4 scenes) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `bvh8 (exact, s=1)` | **2.791 ms** | 95.6% | 90.1% | 95.8% | 85.3% | 0.31x | PASS |
| `bvh8 (amort, s=2)` | **1.572 ms** | 81.7% | 71.8% | 81.2% | 72.1% | 0.31x | WARN |
| `st-knn (hash s=2)` | **0.995 ms** | 95.5% | 46.0% | 94.0% | 43.9% | 0.27x | WARN |
| `st-knn (hash s=1)` | **1.486 ms** | 96.3% | 58.4% | 95.7% | 55.3% | 0.28x | WARN |

*Obvious open challenges right now:*
- **ST-kNN hackers:** `st-knn (s=2)` is already **2.8× faster** than exact `bvh8` with **95.5% VT critical recall**, but `EE Crit` drops on `32K` (`15.0%`) — lift `Avg EE Crit` past `90%` while staying near `~1.0 ms`!
- **BVH8 hackers:** Push `bvh8 (exact, s=1)` under `1.5 ms`, or make `bvh8 (amort, s=2)` hit `95%+` recall via velocity-expanded bounds!

---

## Zero-Overhead Metal Solver Integration (SwiftPM)

Add `FastCollision` to your `Package.swift` and encode directly into your solver's existing `MTLComputeCommandEncoder` (zero extra command buffers, zero copies):

```swift
import FastCollision

let mesh = CollisionMesh(restPositions: restPos, faces: faces)
let collision = try FastCollisionEngine(
    device: device,
    queue: queue,
    mesh: mesh,
    config: CollisionConfig(backend: .stKnn, queryRadius: 0.0075, hashStride: 2)
)

// Inside your substep MTLComputeCommandEncoder:
collision.encodeDetect(
    encoder: enc,
    positions: bufPos,
    queryRadius: queryRadius,
    vtPairV: bufVtPairV,
    vtPairF: bufVtPairF,
    eePair0: bufEePair0,
    eePair1: bufEePair1,
    counters: bufCounters // atomic_uint[0] = vtCount, atomic_uint[1] = eeCount
)
```

## C99 Interface (`include/fast_collision.h`)

Build `libFastCollisionC.dylib` via `bash scripts/build.sh`:

```c
#include "fast_collision.h"

FcdConfig cfg;
fcd_default_config(FCD_BACKEND_ST_KNN, 0.0075f, &cfg);
FcdDetector* det = fcd_create(rest_pos, vertex_count, faces, face_count, &cfg);
FcdDetectStats stats;
fcd_detect(det, cur_pos, 0.0075f, vt_v, vt_f, ee_0, ee_1, &stats);
fcd_destroy(det);
```

## Python Interface (`python/fast_collision.py`)

```bash
bash scripts/build.sh
python3 python/bench_temporal.py
```

```python
from fast_collision import CollisionDetector

det = CollisionDetector(rest_positions, faces, backend="st-knn", query_radius=0.0075)
vt_pairs, ee_pairs, gpu_ms = det.detect(positions)
```
