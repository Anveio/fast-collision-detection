#!/usr/bin/env python3
"""
Benchmark NVIDIA Newton's Warp GPU TriMeshCollisionDetector (BVH refit & rebuild)
on the exact 9-scene Suite v2 trajectories from fast-collision-detection.

Usage (on a CUDA machine / Google Colab):
    pip install warp-lang git+https://github.com/newton-physics/newton.git
    python3 python/bench_newton_cuda.py
"""

import math
import time
import numpy as np
import warp as wp
import newton
from newton._src.geometry.tri_mesh_collision import TriMeshCollisionDetector


# =========================================================================
# Exact 9 Suite v2 Procedural Trajectories (matching Sources/fcd-bench/main.swift)
# =========================================================================

def make_two_layer_cloth(grid_n: int, size: float = 0.6, gap: float = 0.0045):
    u = np.linspace(-0.5, 0.5, grid_n, dtype=np.float32) * size
    uu, vv = np.meshgrid(u, u, indexing="xy")
    layer0 = np.stack([uu.ravel(), np.zeros(grid_n * grid_n, dtype=np.float32), vv.ravel()], axis=1)
    layer1 = np.stack([uu.ravel(), np.full(grid_n * grid_n, gap, dtype=np.float32), vv.ravel()], axis=1)
    pos = np.concatenate([layer0, layer1], axis=0)

    faces = []
    vpl = grid_n * grid_n
    for layer in range(2):
        off = layer * vpl
        for j in range(grid_n - 1):
            for i in range(grid_n - 1):
                a = off + j * grid_n + i
                b = a + 1
                c = a + grid_n
                d = c + 1
                faces.extend([a, c, b, b, c, d])
    return pos, np.array(faces, dtype=np.int32).reshape(-1, 3)


def make_single_layer_cloth(grid_n: int, size: float = 0.6):
    u = np.linspace(-0.5, 0.5, grid_n, dtype=np.float32) * size
    uu, vv = np.meshgrid(u, u, indexing="xy")
    pos = np.stack([uu.ravel(), np.zeros(grid_n * grid_n, dtype=np.float32), vv.ravel()], axis=1)
    faces = []
    for j in range(grid_n - 1):
        for i in range(grid_n - 1):
            a = j * grid_n + i
            b = a + 1
            c = a + grid_n
            d = c + 1
            faces.extend([a, c, b, b, c, d])
    return pos, np.array(faces, dtype=np.int32).reshape(-1, 3)


def make_scenarios():
    dt = np.float32(1.0 / 300.0)
    r8, f8 = make_two_layer_cloth(64, 0.6, 0.0045)
    r_fold, f_fold = make_single_layer_cloth(90, 0.6)
    r32, f32 = make_two_layer_cloth(128, 0.6, 0.0045)
    r_fold32, f_fold32 = make_single_layer_cloth(180, 0.6)
    r_coarse, f_coarse = make_two_layer_cloth(24, 0.6, 0.0035)

    def make_shear(base, grid_n, speed_x=0.15, wave_a=0.0032, wx=12.0, wt=18.0, wz=10.0, az=0.08, fz=6.0):
        n = grid_n * grid_n
        def fn(step):
            t = np.float32(step) * dt
            out = base.copy()
            for layer, sign in ((0, 1.0), (1, -1.0)):
                sl = slice(layer * n, (layer + 1) * n)
                x, y, z = base[sl, 0], base[sl, 1], base[sl, 2]
                out[sl, 0] = x + sign * speed_x * t
                out[sl, 1] = y + wave_a * np.sin(wx * x + wt * t * sign) * np.cos(wz * z)
                out[sl, 2] = z + sign * az * np.sin(fz * t)
            return out
        return fn

    def make_impact(base, grid_n):
        n = grid_n * grid_n
        def fn(step):
            t = np.float32(step) * dt
            out = base.copy()
            drop = max(0.0, 0.016 - 0.35 * float(t))
            sl = slice(n, 2 * n)
            x, y, z = base[sl, 0], base[sl, 1], base[sl, 2]
            out[sl, 1] = y + drop + 0.0022 * np.sin(14.0 * x + 22.0 * t) * np.cos(10.0 * z)
            return out
        return fn

    def make_fold(base):
        def fn(step):
            t = np.float32(step) * dt
            out = base.copy()
            bend_r = np.float32(0.0022)
            slide = np.float32(0.06 * math.sin(10.0 * float(t)))
            x, z = base[:, 0], base[:, 2]
            m_left = x < -bend_r
            m_mid = (~m_left) & (x <= bend_r)
            m_right = x > bend_r
            out[m_left, 0] = -x[m_left] - bend_r
            out[m_left, 1] = 0.0
            ang = ((x[m_mid] + bend_r) / (2.0 * bend_r)) * np.pi
            out[m_mid, 0] = -np.sin(ang) * bend_r
            out[m_mid, 1] = (1.0 - np.cos(ang)) * bend_r
            out[m_right, 0] = (x[m_right] - bend_r) + slide
            out[m_right, 1] = 2.0 * bend_r + 0.0018 * np.sin(14.0 * x[m_right] + 16.0 * t) * np.cos(10.0 * z[m_right])
            out[:, 2] = z
            return out
        return fn

    r_rot_base, f_rot = make_two_layer_cloth(64, 0.42, 0.0032)
    cos_a, sin_a = np.float32(0.70710678), np.float32(0.70710678)
    cos_b, sin_b = np.float32(0.86602540), np.float32(0.5)
    def rot_pts(pts):
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        x1 = x * cos_a - y * sin_a
        y1 = x * sin_a + y * cos_a
        y2 = y1 * cos_b - z * sin_b
        z2 = y1 * sin_b + z * cos_b
        return np.stack([x1, y2, z2], axis=1)
    r_rot = rot_pts(r_rot_base)
    def make_rot(step):
        t = np.float32(step) * dt
        n = 64 * 64
        loc = r_rot_base.copy()
        for layer, sign in ((0, 1.0), (1, -1.0)):
            sl = slice(layer * n, (layer + 1) * n)
            bx, by, bz = r_rot_base[sl, 0], r_rot_base[sl, 1], r_rot_base[sl, 2]
            loc[sl, 0] = bx + sign * 0.24 * t
            loc[sl, 1] = by + 0.0022 * np.sin(18.0 * bx + 26.0 * t * sign) * np.cos(14.0 * bz)
            loc[sl, 2] = bz - sign * 0.16 * t
        return rot_pts(loc)

    def make_twist(step):
        t = np.float32(step) * dt
        x, z = r_fold[:, 0], r_fold[:, 2]
        twist_rate = np.float32(14.0 * float(t))
        u = (x + 0.3) / 0.15
        pleat = np.clip(np.floor(u).astype(np.int32), 0, 3)
        frac = u - pleat
        local_x = np.where((pleat & 1) == 0, frac - 0.5, 0.5 - frac) * 0.14
        local_y = (pleat.astype(np.float32) - 1.5) * 0.0038 + 0.0012 * np.sin(20.0 * z + 15.0 * t)
        ang = twist_rate * (z / 0.3)
        c, s = np.cos(ang), np.sin(ang)
        pinch = 1.0 - 0.18 * (1.0 - (z / 0.3) ** 2) * min(1.0, float(t) * 10.0)
        return np.stack([(c * local_x - s * local_y) * pinch, (s * local_x + c * local_y) * pinch, z], axis=1).astype(np.float32)

    def make_coarse(step):
        t = np.float32(step) * dt
        n = 24 * 24
        c45, s45 = np.float32(0.70710678), np.float32(0.70710678)
        out = r_coarse.copy()
        x0, y0, z0 = r_coarse[:n, 0], r_coarse[:n, 1], r_coarse[:n, 2]
        out[:n, 0] = x0 + 0.18 * t
        out[:n, 1] = y0 + 0.0016 * np.sin(10.0 * x0 + 16.0 * t)
        out[:n, 2] = z0
        x1, y1, z1 = r_coarse[n:, 0], r_coarse[n:, 1], r_coarse[n:, 2]
        rx = c45 * x1 - s45 * z1
        rz = s45 * x1 + c45 * z1
        out[n:, 0] = rx - 0.18 * t
        out[n:, 1] = y1 + 0.0016 * np.cos(10.0 * rz - 16.0 * t)
        out[n:, 2] = rz
        return out

    return [
        ("8K Two-Layer Shear",    r8,       f8,       0.0075, 30, make_shear(r8, 64)),
        ("8K Folding Impact",     r8,       f8,       0.0075, 30, make_impact(r8, 64)),
        ("8K Single-Layer Fold",  r_fold,   f_fold,   0.0075, 30, make_fold(r_fold)),
        ("8K Rotated Crossing",   r_rot,    f_rot,    0.0050, 30, make_rot),
        ("32K Two-Layer Shear",   r32,      f32,      0.0075, 25, make_shear(r32, 128)),
        ("32K Single-Layer Fold", r_fold32, f_fold32, 0.0075, 25, make_fold(r_fold32)),
        ("8K Tight Twist",        r_fold,   f_fold,   0.0075, 30, make_twist),
        ("8K Fast Flick",         r8,       f8,       0.0075, 30, make_shear(r8, 64, speed_x=1.2, wave_a=0.0030, wx=16.0, wt=65.0, wz=12.0, az=0.45, fz=28.0)),
        ("Coarse X-Crossing",     r_coarse, f_coarse, 0.0075, 30, make_coarse),
    ]


def build_newton_model(rest_pos: np.ndarray, faces: np.ndarray):
    builder = newton.ModelBuilder()
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0, 0.0, 0.0),
        vertices=[tuple(p) for p in rest_pos.tolist()],
        indices=faces.ravel().tolist(),
        density=0.2,
    )
    return builder.finalize(device="cuda")


def bench_newton_scene(name, rest_pos, faces, qr, steps, make_frame, mode="refit"):
    model = build_newton_model(rest_pos, faces)
    det = TriMeshCollisionDetector(
        model,
        record_triangle_contacting_vertices=False,
        vertex_collision_buffer_pre_alloc=16,
        edge_collision_buffer_pre_alloc=32,
        init_collision_info=True,
    )
    # Pre-upload all frames to GPU (mirrors --device-only zero-copy stream benchmark!)
    gpu_frames = [wp.array(make_frame(s), dtype=wp.vec3, device="cuda") for s in range(steps)]

    # Warmup compile + caches
    det.rebuild(gpu_frames[0])
    det.vertex_triangle_collision_detection(qr)
    det.edge_edge_collision_detection(qr)
    wp.synchronize()

    run_avgs = []
    last_vt = 0
    last_ee = 0
    for run_idx in range(3):
        det.rebuild(gpu_frames[0])
        wp.synchronize()
        ev_start = wp.Event(enable_timing=True)
        ev_end = wp.Event(enable_timing=True)
        # Measure steady-state steps [5..steps-1] back-to-back on GPU stream
        for s in range(5):
            if mode == "refit":
                det.refit(gpu_frames[s])
            else:
                det.rebuild(gpu_frames[s])
            det.vertex_triangle_collision_detection(qr)
            det.edge_edge_collision_detection(qr)

        wp.record_event(ev_start)
        for s in range(5, steps):
            if mode == "refit":
                det.refit(gpu_frames[s])
            else:
                det.rebuild(gpu_frames[s])
            det.vertex_triangle_collision_detection(qr)
            det.edge_edge_collision_detection(qr)
        wp.record_event(ev_end)
        wp.synchronize()

        total_ms = wp.get_event_elapsed_time(ev_start, ev_end)
        run_avgs.append(total_ms / float(steps - 5))
        if run_idx == 0:
            last_vt = int(det.vertex_colliding_triangles_count.numpy().sum())
            last_ee = int(det.edge_colliding_edges_count.numpy().sum())

    run_avgs.sort()
    return run_avgs[1], last_vt, last_ee


def main():
    wp.init()
    dev = wp.get_device("cuda")
    print(f"# NVIDIA Newton TriMeshCollisionDetector Benchmark (`{dev.name}`, Suite v2 — 9 scenes)")
    print("GPU-only stream timing (median of 3 runs, steps >= 5, VT + EE)\n")
    print("| Scene | Verts | Newton BVH (`refit`) | Newton BVH (`rebuild`) | VT hits | EE hits |")
    print("|---|---:|---:|---:|---:|---:|")

    sum_refit = 0.0
    sum_rebuild = 0.0
    for name, rest_pos, faces, qr, steps, make_frame in make_scenarios():
        ms_refit, vt_c, ee_c = bench_newton_scene(name, rest_pos, faces, qr, steps, make_frame, mode="refit")
        ms_rebuild, _, _ = bench_newton_scene(name, rest_pos, faces, qr, steps, make_frame, mode="rebuild")
        sum_refit += ms_refit
        sum_rebuild += ms_rebuild
        print(f"| {name:<22s} | {len(rest_pos):6d} | **{ms_refit:7.3f} ms** | **{ms_rebuild:7.3f} ms** | {vt_c:7d} | {ee_c:7d} |")

    print("|---|---:|---:|---:|---:|---:|")
    print(f"| **SUM (9 scenes)** | — | **{sum_refit:7.3f} ms** | **{sum_rebuild:7.3f} ms** | — | — |")


if __name__ == "__main__":
    main()
