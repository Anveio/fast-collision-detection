// Standalone Reference Baseline: Apple Silicon Hardware Ray-Tracing BVH (MTLAccelerationStructure)
// Uses native Metal 3 Hardware RT refit + bounding-box intersection_query (Wald / Sui et al. RTCD):
//   - VT: zero-length ray at vertex p against qR-inflated face AABBs
//   - EE: segment ray along p0->p1 against qR-inflated edge AABBs
// Zero modifications to FastCollision core; runs the exact 9 Suite v2 trajectories on Apple Metal.

import Foundation
import Metal
import simd

struct Scenario {
    let name: String
    let restPos: [Float]
    let faces: [UInt32]
    let queryRadius: Float
    let steps: Int
    let makeFrame: (Int) -> [Float]
}

func makeTwoLayerCloth(gridN: Int, size: Float = 0.6, gap: Float = 0.0045) -> ([Float], [UInt32]) {
    var pos = [Float](); var faces = [UInt32]()
    let vertsPerLayer = gridN * gridN
    pos.reserveCapacity(vertsPerLayer * 2 * 3)
    faces.reserveCapacity((gridN - 1) * (gridN - 1) * 4 * 3)
    for layer in 0..<2 {
        let yBase = Float(layer) * gap
        for j in 0..<gridN {
            for i in 0..<gridN {
                let u = Float(i) / Float(gridN - 1) - 0.5
                let v = Float(j) / Float(gridN - 1) - 0.5
                pos.append(u * size); pos.append(yBase); pos.append(v * size)
            }
        }
        let vOff = UInt32(layer * vertsPerLayer)
        for j in 0..<(gridN - 1) {
            for i in 0..<(gridN - 1) {
                let a = vOff + UInt32(j * gridN + i)
                let b = a + 1, c = a + UInt32(gridN), d = c + 1
                faces.append(contentsOf: [a, c, b, b, c, d])
            }
        }
    }
    return (pos, faces)
}

func makeSingleLayerCloth(gridN: Int, size: Float = 0.6) -> ([Float], [UInt32]) {
    var pos = [Float](); var faces = [UInt32]()
    pos.reserveCapacity(gridN * gridN * 3)
    faces.reserveCapacity((gridN - 1) * (gridN - 1) * 2 * 3)
    for j in 0..<gridN {
        for i in 0..<gridN {
            let u = Float(i) / Float(gridN - 1) - 0.5
            let v = Float(j) / Float(gridN - 1) - 0.5
            pos.append(u * size); pos.append(0); pos.append(v * size)
        }
    }
    for j in 0..<(gridN - 1) {
        for i in 0..<(gridN - 1) {
            let a = UInt32(j * gridN + i)
            let b = a + 1, c = a + UInt32(gridN), d = c + 1
            faces.append(contentsOf: [a, c, b, b, c, d])
        }
    }
    return (pos, faces)
}

func makeScenarios() -> [Scenario] {
    let dt: Float = 1.0 / 300.0
    var out = [Scenario]()

    let (r8, f8) = makeTwoLayerCloth(gridN: 64, size: 0.6, gap: 0.0045)
    out.append(Scenario(name: "8K Two-Layer Shear", restPos: r8, faces: f8, queryRadius: 0.0075, steps: 30) { step in
        var p = r8; let t = Float(step) * dt; let n = 64 * 64
        for layer in 0..<2 {
            let sign: Float = layer == 0 ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx; let x = r8[v*3], z = r8[v*3+2]
                p[v*3+0] = x + sign * 0.15 * t
                p[v*3+1] = r8[v*3+1] + 0.0032 * sin(12.0 * x + 18.0 * t * sign) * cos(10.0 * z)
                p[v*3+2] = z + sign * 0.08 * sin(6.0 * t)
            }
        }
        return p
    })

    out.append(Scenario(name: "8K Folding Impact", restPos: r8, faces: f8, queryRadius: 0.0075, steps: 30) { step in
        var p = r8; let t = Float(step) * dt; let n = 64 * 64
        let drop = max(0.0, 0.016 - 0.35 * t)
        for idx in 0..<n {
            let v = n + idx; let x = r8[v*3], z = r8[v*3+2]
            p[v*3+1] = r8[v*3+1] + drop + 0.0022 * sin(14.0 * x + 22.0 * t) * cos(10.0 * z)
        }
        return p
    })

    let (rFold, fFold) = makeSingleLayerCloth(gridN: 90, size: 0.6)
    out.append(Scenario(name: "8K Single-Layer Fold", restPos: rFold, faces: fFold, queryRadius: 0.0075, steps: 30) { step in
        var p = rFold; let t = Float(step) * dt; let vCnt = 90 * 90
        let bendR: Float = 0.0022; let slide: Float = 0.06 * sin(10.0 * t)
        for v in 0..<vCnt {
            let x = rFold[v*3], z = rFold[v*3+2]
            if x < -bendR { p[v*3+0] = -x - bendR; p[v*3+1] = 0.0 }
            else if x <= bendR {
                let ang = ((x + bendR) / (2.0 * bendR)) * Float.pi
                p[v*3+0] = -sin(ang) * bendR; p[v*3+1] = (1.0 - cos(ang)) * bendR
            } else {
                p[v*3+0] = (x - bendR) + slide
                p[v*3+1] = 2.0 * bendR + 0.0018 * sin(14.0 * x + 16.0 * t) * cos(10.0 * z)
            }
            p[v*3+2] = z
        }
        return p
    })

    let (rRotBase, fRot) = makeTwoLayerCloth(gridN: 64, size: 0.42, gap: 0.0032)
    let cosA: Float = 0.70710678, sinA: Float = 0.70710678
    let cosB: Float = 0.86602540, sinB: Float = 0.5
    func rotPoint(_ x: Float, _ y: Float, _ z: Float) -> (Float, Float, Float) {
        let x1 = x * cosA - y * sinA, y1 = x * sinA + y * cosA
        return (x1, y1 * cosB - z * sinB, y1 * sinB + z * cosB)
    }
    var rRot = rRotBase
    for v in 0..<(rRotBase.count / 3) {
        let (rx, ry, rz) = rotPoint(rRotBase[v*3], rRotBase[v*3+1], rRotBase[v*3+2])
        rRot[v*3] = rx; rRot[v*3+1] = ry; rRot[v*3+2] = rz
    }
    out.append(Scenario(name: "8K Rotated Crossing", restPos: rRot, faces: fRot, queryRadius: 0.0050, steps: 30) { step in
        var p = rRot; let t = Float(step) * dt; let n = 64 * 64
        for layer in 0..<2 {
            let sign: Float = layer == 0 ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx
                let bx = rRotBase[v*3], by = rRotBase[v*3+1], bz = rRotBase[v*3+2]
                let (rx, ry, rz) = rotPoint(bx + sign * 0.24 * t,
                                            by + 0.0022 * sin(18.0 * bx + 26.0 * t * sign) * cos(14.0 * bz),
                                            bz - sign * 0.16 * t)
                p[v*3] = rx; p[v*3+1] = ry; p[v*3+2] = rz
            }
        }
        return p
    })

    let (r32, f32) = makeTwoLayerCloth(gridN: 128, size: 0.6, gap: 0.0045)
    out.append(Scenario(name: "32K Two-Layer Shear", restPos: r32, faces: f32, queryRadius: 0.0075, steps: 25) { step in
        var p = r32; let t = Float(step) * dt; let n = 128 * 128
        for layer in 0..<2 {
            let sign: Float = layer == 0 ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx; let x = r32[v*3], z = r32[v*3+2]
                p[v*3+0] = x + sign * 0.15 * t
                p[v*3+1] = r32[v*3+1] + 0.0032 * sin(12.0 * x + 18.0 * t * sign) * cos(10.0 * z)
                p[v*3+2] = z + sign * 0.08 * sin(6.0 * t)
            }
        }
        return p
    })

    let (rFold32, fFold32) = makeSingleLayerCloth(gridN: 180, size: 0.6)
    out.append(Scenario(name: "32K Single-Layer Fold", restPos: rFold32, faces: fFold32, queryRadius: 0.0075, steps: 25) { step in
        var p = rFold32; let t = Float(step) * dt; let vCnt = 180 * 180
        let bendR: Float = 0.0022; let slide: Float = 0.06 * sin(10.0 * t)
        for v in 0..<vCnt {
            let x = rFold32[v*3], z = rFold32[v*3+2]
            if x < -bendR { p[v*3+0] = -x - bendR; p[v*3+1] = 0.0 }
            else if x <= bendR {
                let ang = ((x + bendR) / (2.0 * bendR)) * Float.pi
                p[v*3+0] = -sin(ang) * bendR; p[v*3+1] = (1.0 - cos(ang)) * bendR
            } else {
                p[v*3+0] = (x - bendR) + slide
                p[v*3+1] = 2.0 * bendR + 0.0018 * sin(14.0 * x + 16.0 * t) * cos(10.0 * z)
            }
            p[v*3+2] = z
        }
        return p
    })

    out.append(Scenario(name: "8K Tight Twist", restPos: rFold, faces: fFold, queryRadius: 0.0075, steps: 30) { step in
        var p = rFold; let t = Float(step) * dt; let vCnt = 90 * 90
        let twistRate: Float = 14.0 * t
        for v in 0..<vCnt {
            let x = rFold[v*3], z = rFold[v*3+2]
            let u = (x + 0.3) / 0.15
            let pleat = min(3, max(0, Int(floor(u))))
            let frac = u - Float(pleat)
            let localX = ((pleat & 1) == 0 ? (frac - 0.5) : (0.5 - frac)) * 0.14
            let localY = (Float(pleat) - 1.5) * 0.0038 + 0.0012 * sin(20.0 * z + 15.0 * t)
            let ang = twistRate * (z / 0.3)
            let c = cos(ang), s = sin(ang)
            let pinch: Float = 1.0 - 0.18 * (1.0 - (z / 0.3) * (z / 0.3)) * min(1.0, t * 10.0)
            p[v*3+0] = (c * localX - s * localY) * pinch
            p[v*3+1] = (s * localX + c * localY) * pinch
            p[v*3+2] = z
        }
        return p
    })

    out.append(Scenario(name: "8K Fast Flick", restPos: r8, faces: f8, queryRadius: 0.0075, steps: 30) { step in
        var p = r8; let t = Float(step) * dt; let n = 64 * 64
        for layer in 0..<2 {
            let sign: Float = layer == 0 ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx; let x = r8[v*3], z = r8[v*3+2]
                p[v*3+0] = x + sign * 1.2 * t
                p[v*3+1] = r8[v*3+1] + 0.0030 * sin(16.0 * x + 65.0 * t * sign) * cos(12.0 * z)
                p[v*3+2] = z + sign * 0.45 * sin(28.0 * t)
            }
        }
        return p
    })

    let (rCoarse, fCoarse) = makeTwoLayerCloth(gridN: 24, size: 0.6, gap: 0.0035)
    out.append(Scenario(name: "Coarse X-Crossing", restPos: rCoarse, faces: fCoarse, queryRadius: 0.0075, steps: 30) { step in
        var p = rCoarse; let t = Float(step) * dt; let n = 24 * 24
        let c45: Float = 0.70710678, s45: Float = 0.70710678
        for layer in 0..<2 {
            for idx in 0..<n {
                let v = layer * n + idx; let x = rCoarse[v*3], z = rCoarse[v*3+2]
                if layer == 0 {
                    p[v*3+0] = x + 0.18 * t
                    p[v*3+1] = rCoarse[v*3+1] + 0.0016 * sin(10.0 * x + 16.0 * t)
                    p[v*3+2] = z
                } else {
                    let rx = c45 * x - s45 * z, rz = s45 * x + c45 * z
                    p[v*3+0] = rx - 0.18 * t
                    p[v*3+1] = rCoarse[v*3+1] + 0.0016 * cos(10.0 * rz - 16.0 * t)
                    p[v*3+2] = rz
                }
            }
        }
        return p
    })
    return out
}

func extractEdges(_ faces: [UInt32]) -> [UInt32] {
    var seen = Set<UInt64>()
    var edges = [UInt32]()
    let fCount = faces.count / 3
    edges.reserveCapacity(fCount * 3)
    for f in 0..<fCount {
        let tri = [faces[f*3], faces[f*3+1], faces[f*3+2]]
        for k in 0..<3 {
            let a = min(tri[k], tri[(k+1)%3]), b = max(tri[k], tri[(k+1)%3])
            let key = (UInt64(a) << 32) | UInt64(b)
            if seen.insert(key).inserted {
                edges.append(a); edges.append(b)
            }
        }
    }
    return edges
}

let metalSource = """
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct RtParams {
    uint vertexCount;
    uint faceCount;
    uint edgeCount;
    uint maxVtPairs;
    uint maxEePairs;
    float queryRadius;
    float queryRadiusSq;
    uint _pad;
};

struct PackedAABB {
    packed_float3 lo;
    packed_float3 hi;
};

inline float3 readV3(device const float* arr, uint i) {
    uint o = i * 3u;
    return float3(arr[o], arr[o + 1u], arr[o + 2u]);
}

inline float triDistSq(float3 a, float3 b, float3 c, float3 p) {
    float3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dot(ap, ap);
    float3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dot(bp, bp);
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float3 diff = ap - (d1 / (d1 - d3)) * ab;
        return dot(diff, diff);
    }
    float3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dot(cp, cp);
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float3 diff = ap - (d2 / (d2 - d6)) * ac;
        return dot(diff, diff);
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        float3 diff = bp - w * (c - b);
        return dot(diff, diff);
    }
    float denom = 1.0f / (va + vb + vc);
    float3 diff = ap - ab * (vb * denom) - ac * (vc * denom);
    return dot(diff, diff);
}

inline float edgeDistSq(float3 p1, float3 d1, float a, float invA, float3 p2, float3 q2) {
    float3 r = p1 - p2;
    float3 d2 = q2 - p2;
    float e = dot(d2, d2);
    float b = dot(d1, d2);
    float c = dot(d1, r);
    float f = dot(d2, r);
    float3 n = cross(d1, d2);
    float denom = dot(n, n);
    float s = (denom > 1.0e-12f * a * e) ? saturate(dot(cross(d2, r), n) / denom) : 0.0f;
    float tNum = fma(b, s, f);
    float t;
    if (tNum <= 0.0f) { t = 0.0f; s = saturate(-c * invA); }
    else if (tNum >= e) { t = 1.0f; s = saturate((b - c) * invA); }
    else { t = tNum / e; }
    float3 diff = fma(d1, s, r) - d2 * t;
    return dot(diff, diff);
}

kernel void rt_build_aabbs(
    constant RtParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    device const uint* edges [[buffer(3)]],
    device PackedAABB* faceAABBs [[buffer(4)]],
    device PackedAABB* edgeAABBs [[buffer(5)]],
    device atomic_uint* counters [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid == 0u) {
        atomic_store_explicit(&counters[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&counters[1], 0u, memory_order_relaxed);
    }
    float3 pad = float3(u.queryRadius);
    if (gid < u.faceCount) {
        uint fo = gid * 3u;
        float3 a = readV3(pos, faces[fo]);
        float3 b = readV3(pos, faces[fo + 1u]);
        float3 c = readV3(pos, faces[fo + 2u]);
        faceAABBs[gid].lo = min(a, min(b, c)) - pad;
        faceAABBs[gid].hi = max(a, max(b, c)) + pad;
    }
    if (gid < u.edgeCount) {
        uint eo = gid * 2u;
        float3 a = readV3(pos, edges[eo]);
        float3 b = readV3(pos, edges[eo + 1u]);
        edgeAABBs[gid].lo = min(a, b) - pad;
        edgeAABBs[gid].hi = max(a, b) + pad;
    }
}

kernel void rt_query_vt(
    constant RtParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    primitive_acceleration_structure faceAccel [[buffer(3)]],
    device atomic_uint* counters [[buffer(4)]],
    device uint* vtPairV [[buffer(5)]],
    device uint* vtPairF [[buffer(6)]],
    uint v [[thread_position_in_grid]]
) {
    if (v >= u.vertexCount) return;
    float3 p = readV3(pos, v);
    ray r;
    r.origin = p;
    r.direction = float3(1.0f, 0.0f, 0.0f);
    r.min_distance = 0.0f;
    r.max_distance = 1.0e-6f;

    intersection_params ip;
    ip.assume_geometry_type(geometry_type::bounding_box);
    ip.accept_any_intersection(false);

    intersection_query<> q;
    q.reset(r, faceAccel, ip);

    uint topId[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    float topD2[4] = {u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq};
    uint topCnt = 0u;
    float worstD2 = u.queryRadiusSq;
    uint worstIdx = 0u;

    while (q.next()) {
        uint f = q.get_candidate_primitive_id();
        uint fo = f * 3u;
        uint a = faces[fo], b = faces[fo + 1u], c = faces[fo + 2u];
        if (v == a || v == b || v == c) continue;
        float d2 = triDistSq(readV3(pos, a), readV3(pos, b), readV3(pos, c), p);
        if (d2 < worstD2) {
            if (topCnt < 4u) {
                topId[topCnt] = f; topD2[topCnt] = d2; topCnt++;
                if (topCnt == 4u) {
                    worstIdx = 0u;
                    for (uint k = 1u; k < 4u; k++) if (topD2[k] > topD2[worstIdx]) worstIdx = k;
                    worstD2 = topD2[worstIdx];
                }
            } else {
                topId[worstIdx] = f; topD2[worstIdx] = d2;
                worstIdx = 0u;
                for (uint k = 1u; k < 4u; k++) if (topD2[k] > topD2[worstIdx]) worstIdx = k;
                worstD2 = topD2[worstIdx];
            }
        }
    }

    if (topCnt > 0u) {
        uint base = atomic_fetch_add_explicit(&counters[0], topCnt, memory_order_relaxed);
        for (uint k = 0u; k < topCnt; k++) {
            if (base + k < u.maxVtPairs) { vtPairV[base + k] = v; vtPairF[base + k] = topId[k]; }
        }
    }
}

kernel void rt_query_ee(
    constant RtParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* edges [[buffer(2)]],
    primitive_acceleration_structure edgeAccel [[buffer(3)]],
    device atomic_uint* counters [[buffer(4)]],
    device uint* eePair0 [[buffer(5)]],
    device uint* eePair1 [[buffer(6)]],
    uint e [[thread_position_in_grid]]
) {
    if (e >= u.edgeCount) return;
    uint eo = e * 2u;
    uint u0 = edges[eo], u1 = edges[eo + 1u];
    float3 p0 = readV3(pos, u0), p1 = readV3(pos, u1);
    float3 d1 = p1 - p0;
    float aLen2 = dot(d1, d1);
    float len = sqrt(max(aLen2, 1.0e-12f));
    float invA = 1.0f / max(aLen2, 1.0e-12f);

    ray r;
    r.origin = p0;
    r.direction = (aLen2 > 1.0e-12f) ? (d1 / len) : float3(1.0f, 0.0f, 0.0f);
    r.min_distance = 0.0f;
    r.max_distance = max(len, 1.0e-6f);

    intersection_params ip;
    ip.assume_geometry_type(geometry_type::bounding_box);
    ip.accept_any_intersection(false);

    intersection_query<> q;
    q.reset(r, edgeAccel, ip);

    uint topId[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    float topD2[4] = {u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq};
    uint topCnt = 0u;
    float worstD2 = u.queryRadiusSq;
    uint worstIdx = 0u;

    while (q.next()) {
        uint oe = q.get_candidate_primitive_id();
        if (oe <= e) continue;
        uint oeo = oe * 2u;
        uint v0 = edges[oeo], v1 = edges[oeo + 1u];
        if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) continue;
        float d2 = edgeDistSq(p0, d1, aLen2, invA, readV3(pos, v0), readV3(pos, v1));
        if (d2 < worstD2) {
            if (topCnt < 4u) {
                topId[topCnt] = oe; topD2[topCnt] = d2; topCnt++;
                if (topCnt == 4u) {
                    worstIdx = 0u;
                    for (uint k = 1u; k < 4u; k++) if (topD2[k] > topD2[worstIdx]) worstIdx = k;
                    worstD2 = topD2[worstIdx];
                }
            } else {
                topId[worstIdx] = oe; topD2[worstIdx] = d2;
                worstIdx = 0u;
                for (uint k = 1u; k < 4u; k++) if (topD2[k] > topD2[worstIdx]) worstIdx = k;
                worstD2 = topD2[worstIdx];
            }
        }
    }

    if (topCnt > 0u) {
        uint base = atomic_fetch_add_explicit(&counters[1], topCnt, memory_order_relaxed);
        for (uint k = 0u; k < topCnt; k++) {
            if (base + k < u.maxEePairs) { eePair0[base + k] = e; eePair1[base + k] = topId[k]; }
        }
    }
}
"""

struct RtParamsHost {
    var vertexCount: UInt32
    var faceCount: UInt32
    var edgeCount: UInt32
    var maxVtPairs: UInt32
    var maxEePairs: UInt32
    var queryRadius: Float
    var queryRadiusSq: Float
    var pad: UInt32 = 0
}

@main
struct MetalRtBaseline {
    static func main() throws {
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsRaytracing else {
            fputs("Error: Metal raytracing not supported on this device.\n", stderr)
            exit(1)
        }
        let queue = device.makeCommandQueue()!
        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_1
        let lib = try device.makeLibrary(source: metalSource, options: opts)
        let psoAabb = try device.makeComputePipelineState(function: lib.makeFunction(name: "rt_build_aabbs")!)
        let psoVt = try device.makeComputePipelineState(function: lib.makeFunction(name: "rt_query_vt")!)
        let psoEe = try device.makeComputePipelineState(function: lib.makeFunction(name: "rt_query_ee")!)

        print("# Apple Metal Hardware RT BVH Reference Baseline (`\(device.name)`)")
        print("Method: Native `MTLAccelerationStructure` refit + `intersection_query<>` | Suite v2 (9 scenes)\n")
        print("| Scene | V / F / E | Refit ms | Query ms | Total ms/step | Emitted VT / EE |")
        print("|---|---:|---:|---:|---:|---:|")

        var sumRefit = 0.0, sumQuery = 0.0, sumTotal = 0.0

        for sc in makeScenarios() {
            let vCount = sc.restPos.count / 3
            let fCount = sc.faces.count / 3
            let edges = extractEdges(sc.faces)
            let eCount = edges.count / 2
            let maxVt = vCount * 4
            let maxEe = eCount * 4

            let bufPos = device.makeBuffer(length: vCount * 12, options: .storageModeShared)!
            let bufFaces = device.makeBuffer(bytes: sc.faces, length: sc.faces.count * 4, options: .storageModeShared)!
            let bufEdges = device.makeBuffer(bytes: edges, length: edges.count * 4, options: .storageModeShared)!
            let bufFaceAABBs = device.makeBuffer(length: fCount * 24, options: .storageModePrivate)!
            let bufEdgeAABBs = device.makeBuffer(length: eCount * 24, options: .storageModePrivate)!
            let bufCounters = device.makeBuffer(length: 16, options: .storageModeShared)!
            let bufVtV = device.makeBuffer(length: maxVt * 4, options: .storageModePrivate)!
            let bufVtF = device.makeBuffer(length: maxVt * 4, options: .storageModePrivate)!
            let bufEe0 = device.makeBuffer(length: maxEe * 4, options: .storageModePrivate)!
            let bufEe1 = device.makeBuffer(length: maxEe * 4, options: .storageModePrivate)!

            let fGeom = MTLAccelerationStructureBoundingBoxGeometryDescriptor()
            fGeom.boundingBoxBuffer = bufFaceAABBs
            fGeom.boundingBoxCount = fCount
            fGeom.boundingBoxStride = 24
            let fDesc = MTLPrimitiveAccelerationStructureDescriptor()
            fDesc.geometryDescriptors = [fGeom]
            fDesc.usage = [.refit, .preferFastBuild]

            let eGeom = MTLAccelerationStructureBoundingBoxGeometryDescriptor()
            eGeom.boundingBoxBuffer = bufEdgeAABBs
            eGeom.boundingBoxCount = eCount
            eGeom.boundingBoxStride = 24
            let eDesc = MTLPrimitiveAccelerationStructureDescriptor()
            eDesc.geometryDescriptors = [eGeom]
            eDesc.usage = [.refit, .preferFastBuild]

            let fSizes = device.accelerationStructureSizes(descriptor: fDesc)
            let eSizes = device.accelerationStructureSizes(descriptor: eDesc)
            let fAccel = device.makeAccelerationStructure(size: fSizes.accelerationStructureSize)!
            let eAccel = device.makeAccelerationStructure(size: eSizes.accelerationStructureSize)!
            let buildScratch = device.makeBuffer(length: max(fSizes.buildScratchBufferSize, eSizes.buildScratchBufferSize), options: .storageModePrivate)!
            let refitScratch = device.makeBuffer(length: max(16, max(fSizes.refitScratchBufferSize, eSizes.refitScratchBufferSize)), options: .storageModePrivate)!

            var params = RtParamsHost(
                vertexCount: UInt32(vCount), faceCount: UInt32(fCount), edgeCount: UInt32(eCount),
                maxVtPairs: UInt32(maxVt), maxEePairs: UInt32(maxEe),
                queryRadius: sc.queryRadius, queryRadiusSq: sc.queryRadius * sc.queryRadius
            )

            // Precompute frames
            let frames = (0..<sc.steps).map { sc.makeFrame($0) }

            // Initial build on frame 0
            frames[0].withUnsafeBytes { bufPos.contents().copyMemory(from: $0.baseAddress!, byteCount: vCount * 12) }
            do {
                let cmd = queue.makeCommandBuffer()!
                let enc = cmd.makeComputeCommandEncoder()!
                enc.setComputePipelineState(psoAabb)
                enc.setBytes(&params, length: MemoryLayout<RtParamsHost>.stride, index: 0)
                enc.setBuffer(bufPos, offset: 0, index: 1)
                enc.setBuffer(bufFaces, offset: 0, index: 2)
                enc.setBuffer(bufEdges, offset: 0, index: 3)
                enc.setBuffer(bufFaceAABBs, offset: 0, index: 4)
                enc.setBuffer(bufEdgeAABBs, offset: 0, index: 5)
                enc.setBuffer(bufCounters, offset: 0, index: 6)
                let maxN = max(fCount, eCount)
                enc.dispatchThreadgroups(MTLSize(width: (maxN + 255) / 256, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.endEncoding()
                let aEnc = cmd.makeAccelerationStructureCommandEncoder()!
                aEnc.build(accelerationStructure: fAccel, descriptor: fDesc, scratchBuffer: buildScratch, scratchBufferOffset: 0)
                aEnc.build(accelerationStructure: eAccel, descriptor: eDesc, scratchBuffer: buildScratch, scratchBufferOffset: 0)
                aEnc.endEncoding()
                cmd.commit(); cmd.waitUntilCompleted()
            }

            // Median of 3 runs
            var medR = [Double](), medQ = [Double](), medT = [Double]()
            var lastVt: UInt32 = 0, lastEe: UInt32 = 0
            for run in 0..<3 {
                var rSum = 0.0, qSum = 0.0
                for s in 0..<sc.steps {
                    frames[s].withUnsafeBytes { bufPos.contents().copyMemory(from: $0.baseAddress!, byteCount: vCount * 12) }

                    let cmdR = queue.makeCommandBuffer()!
                    let encA = cmdR.makeComputeCommandEncoder()!
                    encA.setComputePipelineState(psoAabb)
                    encA.setBytes(&params, length: MemoryLayout<RtParamsHost>.stride, index: 0)
                    encA.setBuffer(bufPos, offset: 0, index: 1)
                    encA.setBuffer(bufFaces, offset: 0, index: 2)
                    encA.setBuffer(bufEdges, offset: 0, index: 3)
                    encA.setBuffer(bufFaceAABBs, offset: 0, index: 4)
                    encA.setBuffer(bufEdgeAABBs, offset: 0, index: 5)
                    encA.setBuffer(bufCounters, offset: 0, index: 6)
                    let maxN = max(fCount, eCount)
                    encA.dispatchThreadgroups(MTLSize(width: (maxN + 255) / 256, height: 1, depth: 1),
                                              threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    encA.endEncoding()
                    let aEnc = cmdR.makeAccelerationStructureCommandEncoder()!
                    aEnc.refit(sourceAccelerationStructure: fAccel, descriptor: fDesc, destinationAccelerationStructure: fAccel, scratchBuffer: refitScratch, scratchBufferOffset: 0)
                    aEnc.refit(sourceAccelerationStructure: eAccel, descriptor: eDesc, destinationAccelerationStructure: eAccel, scratchBuffer: refitScratch, scratchBufferOffset: 0)
                    aEnc.endEncoding()
                    cmdR.commit(); cmdR.waitUntilCompleted()
                    rSum += (cmdR.gpuEndTime - cmdR.gpuStartTime) * 1000.0

                    let cmdQ = queue.makeCommandBuffer()!
                    let encQ = cmdQ.makeComputeCommandEncoder(dispatchType: .concurrent)!
                    encQ.setComputePipelineState(psoVt)
                    encQ.setBytes(&params, length: MemoryLayout<RtParamsHost>.stride, index: 0)
                    encQ.setBuffer(bufPos, offset: 0, index: 1)
                    encQ.setBuffer(bufFaces, offset: 0, index: 2)
                    encQ.setAccelerationStructure(fAccel, bufferIndex: 3)
                    encQ.setBuffer(bufCounters, offset: 0, index: 4)
                    encQ.setBuffer(bufVtV, offset: 0, index: 5)
                    encQ.setBuffer(bufVtF, offset: 0, index: 6)
                    encQ.dispatchThreadgroups(MTLSize(width: (vCount + 127) / 128, height: 1, depth: 1),
                                              threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                    encQ.setComputePipelineState(psoEe)
                    encQ.setBytes(&params, length: MemoryLayout<RtParamsHost>.stride, index: 0)
                    encQ.setBuffer(bufPos, offset: 0, index: 1)
                    encQ.setBuffer(bufEdges, offset: 0, index: 2)
                    encQ.setAccelerationStructure(eAccel, bufferIndex: 3)
                    encQ.setBuffer(bufCounters, offset: 0, index: 4)
                    encQ.setBuffer(bufEe0, offset: 0, index: 5)
                    encQ.setBuffer(bufEe1, offset: 0, index: 6)
                    encQ.dispatchThreadgroups(MTLSize(width: (eCount + 127) / 128, height: 1, depth: 1),
                                              threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    encQ.endEncoding()
                    cmdQ.commit(); cmdQ.waitUntilCompleted()
                    qSum += (cmdQ.gpuEndTime - cmdQ.gpuStartTime) * 1000.0

                    if run == 2 && s == sc.steps - 1 {
                        let ptr = bufCounters.contents().bindMemory(to: UInt32.self, capacity: 2)
                        lastVt = ptr[0]; lastEe = ptr[1]
                    }
                }
                medR.append(rSum / Double(sc.steps))
                medQ.append(qSum / Double(sc.steps))
                medT.append((rSum + qSum) / Double(sc.steps))
            }
            medR.sort(); medQ.sort(); medT.sort()
            sumRefit += medR[1]; sumQuery += medQ[1]; sumTotal += medT[1]
            print(String(format: "| %-21s | %dV / %dF / %dE | %8.3f | %8.3f | **%8.3f** | %u / %u |",
                         (sc.name as NSString).utf8String!, vCount, fCount, eCount,
                         medR[1], medQ[1], medT[1], lastVt, lastEe))
        }
        print(String(format: "\n**Sum GPU ms (9 scenes):** Refit = `%.3f ms`, Query = `%.3f ms`, **Total = `%.3f ms`**",
                     sumRefit, sumQuery, sumTotal))
    }
}
