# Co-Authors & Contributors

Contributors who land a merged PR improving speed, quality, or fixing a bug on `st-knn` or `bvh8` are listed here as paper co-authors.

| Handle / Name | Contribution | PR |
|---|---|---|
| `@LuckyIYI` | Initial `st-knn` & `bvh8` Metal implementations, frozen CPU oracle, 5-scene temporal benchmark | — |
| Vai Viswanathan (`@vaibhavviswanathan`) | 40% faster CPU mesh setup (`CollisionMesh.init`) & removed 4 unused `st-knn` Metal buffers (`-2–8 MiB`) | [#1](https://github.com/LuckyIYI/fast-collision-detection/pull/1) |
| Matthew Hamilton (`@matthewhamilton3141`) | Fixed `bvh8` amortized skipped-step GPU timing bug; lifted `bvh8 (amort, s=2)` from `WARN` to `PASS` (`4×bvhStride` Top-K) | [#2](https://github.com/LuckyIYI/fast-collision-detection/pull/2), [#4](https://github.com/LuckyIYI/fast-collision-detection/pull/4) |
| Arnas (`@oshapio`) | Fixed `bvh8_refit_both_upper` for meshes with `> 131,072` faces/edges; fixed scale-dependent parallel cutoff in `st-knn` EE distance (`32K Shear EE Crit 94.0% → 97.5%`) | [#5](https://github.com/LuckyIYI/fast-collision-detection/pull/5), [#10](https://github.com/LuckyIYI/fast-collision-detection/pull/10) |
| Jared Mejia (`@jaredmejia`) | Added `2.4 mm` 1-ring crease guard to `bvh8` (`+0.9% VT / +1.1% EE`); canonical `oe <= e` EE Top-4 in `st-knn` (`EE Crit 90.0% → 92.6%`) | [#6](https://github.com/LuckyIYI/fast-collision-detection/pull/6), [#7](https://github.com/LuckyIYI/fast-collision-detection/pull/7) |
| Maciej Popławski (`@maciekpoplawski`) | Full 1:1 NVIDIA CUDA backend (`st-knn` & `bvh8`), zero-copy `cudaStream_t`/CUDA Graph API, Suite v2 CUDA benchmark, cross-platform Python bindings | [#9](https://github.com/LuckyIYI/fast-collision-detection/pull/9) |
