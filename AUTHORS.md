# Co-Authors & Contributors

Contributors who land a merged PR improving speed, quality, or fixing a bug on `st-knn` or `bvh8` are listed here as paper co-authors.

| Handle / Name | Contribution | PR |
|---|---|---|
| `@LuckyIYI` | Initial `st-knn` & `bvh8` Metal implementations, frozen CPU oracle, 5-scene temporal benchmark | — |
| Vai Viswanathan (`@vaibhavviswanathan`) | 40% faster CPU mesh setup (`CollisionMesh.init`) & removed 4 unused `st-knn` Metal buffers (`-2–8 MiB`) | [#1](https://github.com/LuckyIYI/fast-collision-detection/pull/1) |
| Matthew Hamilton (`@matthewhamilton3141`) | Fixed `bvh8` amortized skipped-step GPU timing bug; lifted `bvh8 (amort, s=2)` from `WARN` to `PASS` (`4×bvhStride` Top-K) | [#2](https://github.com/LuckyIYI/fast-collision-detection/pull/2), [#4](https://github.com/LuckyIYI/fast-collision-detection/pull/4) |
| Arnas (`@oshapio`) | Fixed `bvh8_refit_both_upper` for `> 131,072` primitives; fixed `st-knn` scale-dependent parallel EE cutoff; seeded open EE Top-4 slots from midpoint face bucket (`32K Shear EE Top-4 63.9% → 91.7%`) | [#5](https://github.com/LuckyIYI/fast-collision-detection/pull/5), [#10](https://github.com/LuckyIYI/fast-collision-detection/pull/10), [#13](https://github.com/LuckyIYI/fast-collision-detection/pull/13) |
| Jared Mejia (`@jaredmejia`) | Added `2.4 mm` 1-ring crease guard to `bvh8` (`+0.9% VT / +1.1% EE`); canonical `oe <= e` EE Top-4 in `st-knn` (`EE Crit 90.0% → 92.6%`) | [#6](https://github.com/LuckyIYI/fast-collision-detection/pull/6), [#7](https://github.com/LuckyIYI/fast-collision-detection/pull/7) |
| Maciej Popławski (`@maciekpoplawski`) | Full 1:1 NVIDIA CUDA backend (`st-knn` & `bvh8`), zero-copy `cudaStream_t`/CUDA Graph API, Suite v2 CUDA benchmark, cross-platform Python bindings | [#9](https://github.com/LuckyIYI/fast-collision-detection/pull/9) |
| Ruslan Rakhimov (`@rakhimovv`) | Fixed `build_cuda.sh` `SIGPIPE`/`pipefail` silent exit on multi-GPU hosts; sized `st-knn` face hash cell to `max(1.72r, avgEdgeLen)` across Metal & CUDA for coarse meshes | [#11](https://github.com/LuckyIYI/fast-collision-detection/pull/11), [#14](https://github.com/LuckyIYI/fast-collision-detection/pull/14) |
| Srinath Mahankali (`@srinathm1359`) | Ported `st-knn` cross-product EE distance fix from Metal (#10) to CUDA (`cuda/src/st_knn.cu`) | [#15](https://github.com/LuckyIYI/fast-collision-detection/pull/15) |
| 兰天游 (`@Lantianyou`) | Ported `st-knn` midpoint face-bucket EE seeding from Metal (#13) to CUDA (`cuda/src/st_knn.cu`) | [#16](https://github.com/LuckyIYI/fast-collision-detection/pull/16) |
