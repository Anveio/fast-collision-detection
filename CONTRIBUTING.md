# Contributing & Crowdsourced Co-Authorship

We are crowdsourcing a paper & open benchmark on **GPU Self-Collision Detection for Deformable Meshes (`st-knn` vs. `bvh8`)**.

If you ship a PR that **measurably improves speed or quality of either method**, **adds a strong new baseline**, or **fixes a real bug**, you become a **co-author** on the paper. No need to DM — just open a PR with your score!

## 1-Command Scoreboard (Takes ~6 Seconds)

```bash
bash scripts/score.sh
```

This builds `fcd-bench` in release mode and grades both `st-knn` and `bvh8` against a **frozen, independent exact CPU spatial-hash oracle** (`Sources/fcd-bench/Oracle.swift`) across **4 dynamic over-time trajectories**:
1. **8K Two-Layer Shear** — continuous sliding & rippling contact
2. **8K Folding Impact** — cold-start arrival from 1.6 cm separation
3. **8K Single-Layer Fold** — sharp 2.2 mm U-crease (tests 1-ring exclusion & crease guard)
4. **32K Two-Layer Shear** — large-mesh GPU scaling & memory bandwidth

## What Makes a Winning PR

Paste the Markdown output of `bash scripts/score.sh` (before & after on your machine) in your PR description. Valid wins include:

- **Faster at equal or better quality:** Lower `Sum GPU ms` without regressing `Avg VT Crit` / `Avg EE Crit` or bloating emitted pairs.
- **Higher quality at equal or better speed:** Higher `VT Crit` / `EE Crit` / `Top-4` recall (especially on **Folding Impact** cold-start or **32K**!) without slowing down GPU time.
- **Bug fix or cleaner algorithm:** Fixing edge-case missed contacts, false positives, numerical issues, or adding a clean new GPU backend / CUDA / WebGPU port.

## Rules of the Road
- **Do not edit `Sources/fcd-bench/Oracle.swift`** unless fixing a documented oracle bug (in a separate bugfix PR).
- **Keep algorithms general:** No scene-specific heuristics or hardcoded mesh dimensions.
- **Zero illegal pairs:** `Invalid` must be `0` on every scenario, and `Bloat` must stay bounded (`<= 2.5x`).
- **Status definitions:**
  - `PASS`: `Invalid == 0`, `Bloat <= 2.5x`, `Avg VT Crit >= 90%`, `Avg EE Crit >= 80%`.
  - `WARN`: Valid output (`Invalid == 0`, `Bloat <= 2.5x`), but below the `90% / 80%` recall target (open hillclimb target!).
  - `FAIL`: Illegal pairs (`Invalid > 0`), excessive bloat (`> 2.5x`), or collapsed recall (`VT Crit < 50%` or `EE Crit < 20%`).
- **Core files to hack on:**
  - `Sources/FastCollision/Resources/StKnn.metal` — Spatio-Temporal k-NN kernels
  - `Sources/FastCollision/Resources/Bvh8.metal` — 8-wide FP16 GPU BVH8 kernels
  - `Sources/FastCollision/FastCollisionEngine.swift` — dispatch & scheduling
  - `Sources/FastCollision/CollisionMesh.swift` — topology tables & tree ordering
