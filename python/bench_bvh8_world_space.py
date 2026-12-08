"""Compare GPU time and per-offset contact fingerprints before and after a BVH8 change.

Build the library with scripts/build.sh, then run python3 python/bench_bvh8_world_space.py.
Use the same inputs and compare fingerprints *at the same offset* across revisions.
"""

import argparse
import hashlib
import struct
from statistics import median

import numpy as np

from fast_collision import CollisionDetector


def make_layers(n):
    z, x = np.meshgrid(
        np.linspace(-0.3, 0.3, n, dtype=np.float32),
        np.linspace(-0.3, 0.3, n, dtype=np.float32),
        indexing="ij",
    )
    lower = np.column_stack((x.ravel(), np.zeros(n * n, np.float32), z.ravel()))
    upper = lower.copy()
    upper[:, 1] += 0.0045
    a = np.arange(n * n, dtype=np.uint32).reshape(n, n)[:-1, :-1].ravel()
    faces = np.stack((a, a + n, a + 1, a + 1, a + n, a + n + 1), axis=1).reshape(-1, 3)
    return np.vstack((lower, upper)), np.vstack((faces, faces + n * n))


def fingerprint(digest, pairs):
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    digest.update(struct.pack("<Q", len(pairs)))
    digest.update(pairs[order].astype("<u4", copy=False).tobytes())


def benchmark(rest, faces, offset, stride):
    frames = []
    for i in range(12):
        frame = rest.copy()
        frame[len(rest) // 2 :, 0] += np.float32(i * 0.0005)
        frames.append(frame + np.float32(offset))

    detector = CollisionDetector(rest, faces, backend="bvh8", query_radius=0.0075, bvh_stride=stride)
    try:
        means = []
        digest = hashlib.sha256()
        for replay in range(6):
            detector.reset()
            times = []
            for frame in frames:
                vt, ee, gpu_ms = detector.detect(frame)
                times.append(gpu_ms)
                if replay == 0:
                    fingerprint(digest, vt)
                    fingerprint(digest, ee)
            if replay:
                means.append(sum(times) / len(times))
        print(f"{offset:g}\t{stride}\t{median(means):.3f}\t{digest.hexdigest()}")
    finally:
        detector.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=128, help="vertices per side of each layer")
    parser.add_argument("--offsets", type=float, nargs="+", default=[0, 8, 32, 64])
    args = parser.parse_args()
    if args.grid < 2:
        parser.error("--grid must be at least 2")
    rest, faces = make_layers(args.grid)
    print("xyz_offset\tstride\tGPU_ms/frame\tcontact_SHA256")
    for offset in args.offsets:
        for stride in (1, 2):
            benchmark(rest, faces, offset, stride)
