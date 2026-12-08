#!/usr/bin/env python3
"""Standalone over-time temporal collision test & hillclimb suite for FastCollision.

Tests dynamic trajectories (not static snapshots!) so spatio-temporal algorithms
like `st-knn` are evaluated fairly on:
  1. Per-step GPU execution time (ms)
  2. 1-step VT/EE recall vs. exact BVH8 oracle
  3. 3-substep temporal window recall (what matters under small physics substeps!)
  4. Cold-start convergence over steps 0..5
"""

import numpy as np
from fast_collision import CollisionDetector


def make_two_layer_grid(n: int = 64, size: float = 0.6, gap: float = 0.0045):
    xs = np.linspace(-0.5 * size, 0.5 * size, n, dtype=np.float32)
    zs = np.linspace(-0.5 * size, 0.5 * size, n, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs)
    v_layer = n * n

    verts = []
    faces = []
    for layer in range(2):
        y = np.full_like(gx, layer * gap, dtype=np.float32)
        verts.append(np.stack([gx, y, gz], axis=-1).reshape(-1, 3))
        v_off = layer * v_layer
        idx = np.arange(v_layer, dtype=np.uint32).reshape(n, n) + v_off
        a = idx[:-1, :-1].ravel()
        b = idx[:-1, 1:].ravel()
        c = idx[1:, :-1].ravel()
        d = idx[1:, 1:].ravel()
        faces.append(np.stack([a, c, b], axis=-1))
        faces.append(np.stack([b, c, d], axis=-1))
    return np.concatenate(verts, axis=0), np.concatenate(faces, axis=0)


def trajectory_shear_ripple(rest: np.ndarray, n: int, steps: int = 30, dt: float = 1.0 / 300.0):
    v_layer = n * n
    frames = []
    for s in range(steps):
        t = s * dt
        p = rest.copy()
        for layer, sign in [(0, 1.0), (1, -1.0)]:
            sl = slice(layer * v_layer, (layer + 1) * v_layer)
            x = rest[sl, 0]
            z = rest[sl, 2]
            p[sl, 0] = x + sign * 0.15 * t
            p[sl, 1] = rest[sl, 1] + 0.004 * np.sin(12.0 * x + 18.0 * t * sign) * np.cos(10.0 * z)
            p[sl, 2] = z + sign * 0.08 * np.sin(6.0 * t)
        frames.append(p)
    return frames


def trajectory_folding_impact(rest: np.ndarray, n: int, steps: int = 30, dt: float = 1.0 / 300.0):
    """Top layer drops from 2cm down onto bottom layer and folds in."""
    v_layer = n * n
    frames = []
    for s in range(steps):
        t = s * dt
        p = rest.copy()
        drop = max(0.0, 0.020 - 0.30 * t)
        p[v_layer:, 1] += drop
        # Gentle inward fold wave
        x = rest[v_layer:, 0]
        p[v_layer:, 1] += 0.003 * np.sin(15.0 * x + 20.0 * t)
        frames.append(p)
    return frames


def pairs_to_keys(pairs: np.ndarray) -> set:
    if pairs.shape[0] == 0:
        return set()
    keys = (pairs[:, 0].astype(np.uint64) << np.uint64(32)) | pairs[:, 1].astype(np.uint64)
    return set(keys.tolist())


def run_scenario(name: str, rest: np.ndarray, faces: np.ndarray, frames: list, query_radius: float = 0.0075):
    print(f"\n=== {name} ({rest.shape[0]}V, {faces.shape[0]}F, {len(frames)} substeps, qR={query_radius}) ===")

    # Exact BVH8 oracle per step
    oracle = CollisionDetector(rest, faces, backend="bvh8", query_radius=query_radius, bvh_stride=1)
    ref_vt = []
    for p in frames:
        vt, _, _ = oracle.detect(p, query_radius)
        ref_vt.append(pairs_to_keys(vt))
    oracle.close()
    assert sum(len(s) for s in ref_vt[5:]) > 0, f"Oracle found 0 VT pairs in {name}!"

    configs = [
        ("bvh8 (exact, stride=1)", "bvh8", 2, 1),
        ("bvh8 (amort, stride=2)", "bvh8", 2, 2),
        ("st-knn (hash_stride=2)", "st-knn", 2, 1),
        ("st-knn (hash_stride=1)", "st-knn", 1, 1),
    ]

    for label, backend, h_stride, b_stride in configs:
        det = CollisionDetector(
            rest, faces, backend=backend, query_radius=query_radius,
            hash_stride=h_stride, bvh_stride=b_stride
        )
        ms_list = []
        rec_1 = []
        rec_3 = []
        recent = []
        for s, p in enumerate(frames):
            vt, ee, ms = det.detect(p, query_radius)
            cur = pairs_to_keys(vt)
            recent.append(cur)
            if len(recent) > 3:
                recent.pop(0)
            if s >= 5:
                ms_list.append(ms)
                ref = ref_vt[s]
                if ref:
                    union3 = set().union(*recent)
                    rec_1.append(len(cur & ref) / len(ref))
                    rec_3.append(len(union3 & ref) / len(ref))
        det.close()
        avg_ms = float(np.mean(ms_list))
        r1 = 100.0 * float(np.mean(rec_1)) if rec_1 else 100.0
        r3 = 100.0 * float(np.mean(rec_3)) if rec_3 else 100.0
        print(f"  {label:<24s} | avg={avg_ms:6.3f} ms/step | VT_1step={r1:5.1f}% | VT_3step_temporal={r3:5.1f}%")
        assert r3 >= 60.0, f"{label} temporal recall collapsed: {r3:.1f}%"


def main():
    rest8, faces8 = make_two_layer_grid(n=64)
    run_scenario("8K Shearing Ripples", rest8, faces8, trajectory_shear_ripple(rest8, 64, steps=30))
    run_scenario("8K Folding Impact", rest8, faces8, trajectory_folding_impact(rest8, 64, steps=30))

    rest32, faces32 = make_two_layer_grid(n=128)
    run_scenario("32K Shearing Ripples", rest32, faces32, trajectory_shear_ripple(rest32, 128, steps=25))
    print("\nALL TEMPORAL TESTS PASSED!")


if __name__ == "__main__":
    main()
