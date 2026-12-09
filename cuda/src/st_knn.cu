#include "fcd_internal.cuh"

namespace fcd {

__device__ __forceinline__ uint32_t hashCell3(int32_t cx, int32_t cy, int32_t cz, uint32_t mask) {
    const uint32_t h = (static_cast<uint32_t>(cx) * 73856093u)
                     + (static_cast<uint32_t>(cy) * 19349663u)
                     + (static_cast<uint32_t>(cz) * 83492791u);
    return h & mask;
}

// Closest point on a triangle by Voronoi region (Ericson), written without data-dependent control
// flow. Each region's squared distance is formed by the same expression its early return would
// use, and the first matching region is selected, so the result is the one the early-return
// chain gives. Threads of one warp land in different regions, which makes the warp run every
// arm of a branchy version anyway.
__device__ __forceinline__ float triangleDistSq(float3 a, float3 b, float3 c, float3 p) {
    const float3 ab = f3_sub(b, a);
    const float3 ac = f3_sub(c, a);
    const float3 ap = f3_sub(p, a);
    const float3 bp = f3_sub(p, b);
    const float3 cp = f3_sub(p, c);
    const float d1 = f3_dot(ab, ap), d2 = f3_dot(ac, ap);
    const float d3 = f3_dot(ab, bp), d4 = f3_dot(ac, bp);
    const float d5 = f3_dot(ab, cp), d6 = f3_dot(ac, cp);
    const float vc = d1 * d4 - d3 * d2;
    const float vb = d5 * d2 - d1 * d6;
    const float va = d3 * d6 - d5 * d4;
    const float e43 = d4 - d3, e56 = d5 - d6;

    const bool rA  = (d1 <= 0.0f) & (d2 <= 0.0f);
    const bool rB  = (d3 >= 0.0f) & (d4 <= d3);
    const bool rAB = (vc <= 0.0f) & (d1 >= 0.0f) & (d3 <= 0.0f);
    const bool rC  = (d6 >= 0.0f) & (d5 <= d6);
    const bool rAC = (vb <= 0.0f) & (d2 >= 0.0f) & (d6 <= 0.0f);
    const bool rBC = (va <= 0.0f) & (e43 >= 0.0f) & (e56 >= 0.0f);

    // A region's quotient is only used when that region is selected; guard the others' divisors.
    const float dAB = d1 - d3, dAC = d2 - d6, dBC = e43 + e56, dIn = va + vb + vc;
    const float tAB = d1 / (dAB != 0.0f ? dAB : 1.0f);
    const float tAC = d2 / (dAC != 0.0f ? dAC : 1.0f);
    const float tBC = e43 / (dBC != 0.0f ? dBC : 1.0f);
    const float inv = 1.0f / (dIn != 0.0f ? dIn : 1.0f);

    const float3 toFace = f3_fma(ac, -(vc * inv), f3_fma(ab, -(vb * inv), ap));
    const float3 toBC = f3_fma(f3_sub(c, b), -tBC, bp);
    const float3 toAC = f3_fma(ac, -tAC, ap);
    const float3 toAB = f3_fma(ab, -tAB, ap);
    // Later selects take priority, matching the order of the early returns.
    float distSq = f3_dot(toFace, toFace);
    distSq = rBC ? f3_dot(toBC, toBC) : distSq;
    distSq = rAC ? f3_dot(toAC, toAC) : distSq;
    distSq = rC  ? f3_dot(cp, cp) : distSq;
    distSq = rAB ? f3_dot(toAB, toAB) : distSq;
    distSq = rB  ? f3_dot(bp, bp) : distSq;
    distSq = rA  ? f3_dot(ap, ap) : distSq;

    // Coincident corners (a face collapsed to a segment or a point) are rare: keep their exact path.
    float collapsedD2;
    if (collapsedTriDistSq(a, b, c, p, collapsedD2)) distSq = collapsedD2;
    return distSq;
}

__device__ __forceinline__ float closestEdgeEdgeDistSqFast(
    float3 p1, float3 d1, float a, float invA,
    float3 p2, float3 d2, float e, float invE
) {
    const float3 r = f3_sub(p1, p2);
    const float f = f3_dot(d2, r);
    const float c = f3_dot(d1, r);
    const float b = f3_dot(d1, d2);
    const float3 n = f3_cross(d1, d2);
    const float denom = f3_dot(n, n);
    float s = (denom > 1.0e-12f * a * e)
            ? clamp01(f3_dot(f3_cross(d2, r), n) / denom)
            : 0.0f;
    float t = fmaf(b, s, f) * invE;
    if (t <= 0.0f) {
        t = 0.0f;
        s = clamp01(-c * invA);
    } else if (t >= 1.0f) {
        t = 1.0f;
        s = clamp01((b - c) * invA);
    }
    const float3 diff = f3_sub(f3_fma(d1, s, r), f3_mul(d2, t));
    return f3_dot(diff, diff);
}

// ---------- Kernel 0a/0b: CFL Motion Check + Hash Trigger (when hashStride > 1 & off-hash) ----------
__global__ void st_cfl_check_kernel(
    StCudaParams u,
    const float* __restrict__ pos,
    const float4* __restrict__ prevPos4,
    uint32_t* __restrict__ cflFlag,
    uint32_t* __restrict__ pairCounts
) {
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v == 0u) {
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
    }
    if (v >= u.vertexCount) return;
    const float3 p = readV3(pos, v);
    const float4 prev4 = __ldg(prevPos4 + v);
    const float3 dp = f3_sub(p, make_float3(prev4.x, prev4.y, prev4.z));
    if (f3_dot(dp, dp) > 0.25f * u.queryRadius * u.queryRadius) {
        atomicExch(cflFlag, 1u);
    }
}

__global__ void st_cfl_prepare_kernel(
    uint32_t* __restrict__ cflFlag,
    uint32_t* __restrict__ doHashFlag
) {
    const uint32_t fast = *cflFlag;
    *cflFlag = 0u;
    *doHashFlag = fast;
}

// ---------- Kernel 1: Clear pair counters + direct-slot hash counts ----------
__global__ void st_clear_hash_kernel(
    StCudaParams u,
    uint32_t* __restrict__ faceHashCount,
    uint32_t* __restrict__ pairCounts,
    const uint32_t* __restrict__ doHashFlag
) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid == 0u) {
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
    }
    if (u.doHash == 0u && (!doHashFlag || *doHashFlag == 0u)) return;
    const uint32_t idx = gid * 4u;
    if (idx + 3u < u.hashBuckets) {
        reinterpret_cast<uint4*>(faceHashCount)[gid] = make_uint4(0u, 0u, 0u, 0u);
    } else {
        for (uint32_t k = 0u; k < 4u; ++k) {
            if (idx + k < u.hashBuckets) {
                faceHashCount[idx + k] = 0u;
            }
        }
    }
}

// Faces spanning more cells than this on one axis are filed in every cell their bounds touch,
// up to WIDE_FACE_MAX_CELLS cells (beyond that, centroid only). Those extra entries only take
// free slots (extra = true): they never displace a face filed under its own centroid.
constexpr int32_t WIDE_FACE_SPAN = 2;
constexpr uint32_t WIDE_FACE_MAX_CELLS = 4096u;

__device__ __forceinline__ void fileFaceInBucket(
    uint32_t f, uint32_t h, uint32_t detectCount,
    uint32_t* __restrict__ faceHashCount, uint32_t* __restrict__ faceHashSlots, bool extra
) {
    const uint32_t slot = atomicAdd(faceHashCount + h, 1u);
    if (slot < HASH_SLOTS_VT) {
        faceHashSlots[h * 8u + slot] = f;
    } else if (!extra) {
        uint32_t x = f ^ (detectCount * 2654435761u);
        x ^= x >> 16u;
        x *= 2246822519u;
        x ^= x >> 13u;
        const uint32_t r = x % (slot + 1u);
        if (r < HASH_SLOTS_VT) {
            faceHashSlots[h * 8u + r] = f;
        }
    }
}

// ---------- Kernel 2: Per-Step Geometry Records + Lossy Rotating Direct-Slot Face Sampler ----------
// Launched on every step over max(faceCount, edgeCount) threads. The records are always
// rewritten; a face is filed in the hash only when this step refreshes it (u.doHash, or the
// CFL trigger in doHashFlag).
__global__ void st_pack_insert_hash_kernel(
    StCudaParams u,
    const float* __restrict__ pos,
    const uint32_t* __restrict__ faces,
    uint32_t* __restrict__ faceHashCount,
    uint32_t* __restrict__ faceHashSlots,
    const uint32_t* __restrict__ edges,
    StFaceGeo* __restrict__ faceGeo,
    StEdgeGeo* __restrict__ edgeGeo,
    uint32_t* __restrict__ hashState   // [0] CFL refresh flag, [1] step of the last build, [2] its 1/cell (bits)
) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const bool refresh = (u.doHash != 0u) || (hashState && hashState[0] != 0u);
    if (gid == 0u && refresh && hashState) {
        hashState[1] = u.detectCount;
        hashState[2] = __float_as_uint(u.invHashCell);
    }
    if (gid < u.edgeCount) {
        const uint32_t eo = gid * 2u;
        const uint32_t v0 = __ldg(edges + eo);
        const uint32_t v1 = __ldg(edges + eo + 1u);
        const float3 q0 = readV3(pos, v0);
        const float3 q1 = readV3(pos, v1);
        edgeGeo[gid].p0 = make_float4(q0.x, q0.y, q0.z, __uint_as_float(v0));
        edgeGeo[gid].p1 = make_float4(q1.x, q1.y, q1.z, __uint_as_float(v1));
    }
    if (gid >= u.faceCount) return;

    const uint32_t f = gid;
    const uint32_t fo = f * 3u;
    const uint32_t la = __ldg(faces + fo);
    const uint32_t lb = __ldg(faces + fo + 1u);
    const uint32_t lc = __ldg(faces + fo + 2u);
    const float3 a = readV3(pos, la);
    const float3 b = readV3(pos, lb);
    const float3 c = readV3(pos, lc);
    faceGeo[f].a = make_float4(a.x, a.y, a.z, __uint_as_float(la));
    faceGeo[f].b = make_float4(b.x, b.y, b.z, __uint_as_float(lb));
    faceGeo[f].c = make_float4(c.x, c.y, c.z, __uint_as_float(lc));

    if (!refresh) return;
    const float inv3 = 1.0f / 3.0f;
    const float cx = (a.x + b.x + c.x) * inv3;
    const float cy = (a.y + b.y + c.y) * inv3;
    const float cz = (a.z + b.z + c.z) * inv3;
    const int32_t ix = static_cast<int32_t>(floorf(cx * u.invHashCell));
    const int32_t iy = static_cast<int32_t>(floorf(cy * u.invHashCell));
    const int32_t iz = static_cast<int32_t>(floorf(cz * u.invHashCell));
    // A face is filed under its centroid's cell. A face wider than WIDE_FACE_SPAN cells on
    // some axis would then be invisible from most of its own area (a coarse mesh over a fine
    // one, where the cell follows the fine mesh), so file it in every cell its bounds touch.
    const int32_t lx = static_cast<int32_t>(floorf(fminf(a.x, fminf(b.x, c.x)) * u.invHashCell));
    const int32_t ly = static_cast<int32_t>(floorf(fminf(a.y, fminf(b.y, c.y)) * u.invHashCell));
    const int32_t lz = static_cast<int32_t>(floorf(fminf(a.z, fminf(b.z, c.z)) * u.invHashCell));
    const int32_t hx = static_cast<int32_t>(floorf(fmaxf(a.x, fmaxf(b.x, c.x)) * u.invHashCell));
    const int32_t hy = static_cast<int32_t>(floorf(fmaxf(a.y, fmaxf(b.y, c.y)) * u.invHashCell));
    const int32_t hz = static_cast<int32_t>(floorf(fmaxf(a.z, fmaxf(b.z, c.z)) * u.invHashCell));
    const int32_t sx = hx - lx + 1, sy = hy - ly + 1, sz = hz - lz + 1;
    const bool wide = max(sx, max(sy, sz)) > WIDE_FACE_SPAN
                   && static_cast<uint32_t>(sx) * static_cast<uint32_t>(sy) * static_cast<uint32_t>(sz) <= WIDE_FACE_MAX_CELLS;
    const int32_t x0 = wide ? lx : ix, x1 = wide ? hx : ix;
    const int32_t y0 = wide ? ly : iy, y1 = wide ? hy : iy;
    const int32_t z0 = wide ? lz : iz, z1 = wide ? hz : iz;
    for (int32_t z = z0; z <= z1; ++z)
        for (int32_t y = y0; y <= y1; ++y)
            for (int32_t x = x0; x <= x1; ++x)
                fileFaceInBucket(f, hashCell3(x, y, z, u.hashMask), u.detectCount, faceHashCount, faceHashSlots,
                                 x != ix || y != iy || z != iz);
}

// ---------- Scalar-Register Sorted Top-4 Caches (PR #20 parity with Metal) ----------
struct StTop4 {
    uint32_t id0, id1, id2, id3;
    float d0, d1, d2, d3;

    __device__ __forceinline__ void init(float r2) {
        id0 = INVALID_ID; id1 = INVALID_ID; id2 = INVALID_ID; id3 = INVALID_ID;
        d0 = r2; d1 = r2; d2 = r2; d3 = r2;
    }

    __device__ __forceinline__ bool contains(uint32_t id) const {
        return (id == id0) || (id == id1) || (id == id2) || (id == id3);
    }

    __device__ __forceinline__ void insert(uint32_t id, float dist2) {
        if (dist2 >= d3) return;
        if (dist2 < d2) {
            d3 = d2; id3 = id2;
            if (dist2 < d1) {
                d2 = d1; id2 = id1;
                if (dist2 < d0) {
                    d1 = d0; id1 = id0;
                    d0 = dist2; id0 = id;
                } else {
                    d1 = dist2; id1 = id;
                }
            } else {
                d2 = dist2; id2 = id;
            }
        } else {
            d3 = dist2; id3 = id;
        }
    }
};

struct StVtTop4 {
    uint32_t id0, id1, id2, id3;
    float d0, d1, d2, d3;
    bool l0, l1, l2, l3;

    __device__ __forceinline__ void init(float r2) {
        id0 = INVALID_ID; id1 = INVALID_ID; id2 = INVALID_ID; id3 = INVALID_ID;
        d0 = r2; d1 = r2; d2 = r2; d3 = r2;
        l0 = false; l1 = false; l2 = false; l3 = false;
    }

    __device__ __forceinline__ bool contains(uint32_t id) const {
        return (id == id0) || (id == id1) || (id == id2) || (id == id3);
    }

    __device__ __forceinline__ void insert(uint32_t id, float dist2, bool isLocal) {
        if (dist2 >= d3) return;
        if (dist2 < d2) {
            d3 = d2; id3 = id2; l3 = l2;
            if (dist2 < d1) {
                d2 = d1; id2 = id1; l2 = l1;
                if (dist2 < d0) {
                    d1 = d0; id1 = id0; l1 = l0;
                    d0 = dist2; id0 = id; l0 = isLocal;
                } else {
                    d1 = dist2; id1 = id; l1 = isLocal;
                }
            } else {
                d2 = dist2; id2 = id; l2 = isLocal;
            }
        } else {
            d3 = dist2; id3 = id; l3 = isLocal;
        }
    }

    // CAGRA diversity-preserving slot 0: prioritize the closest non-local opposing-surface hit
    // in slot 0 so 1-seed Graph-JFA propagates opposing-sheet contacts across tight creases,
    // while keeping the closest remaining candidate (e.g. a 1-ring crease) in slot 1 for EE scatter.
    __device__ __forceinline__ void promoteNonLocal() {
        if (id0 == INVALID_ID || !l0) return;
        if (id1 != INVALID_ID && !l1) {
            uint32_t ti = id1; float td = d1; bool tl = l1;
            id1 = id0; d1 = d0; l1 = l0;
            id0 = ti;  d0 = td; l0 = tl;
        } else if (id2 != INVALID_ID && !l2) {
            uint32_t ti = id2; float td = d2; bool tl = l2;
            id2 = id1; d2 = d1; l2 = l1;
            id1 = id0; d1 = d0; l1 = l0;
            id0 = ti;  d0 = td; l0 = tl;
        } else if (id3 != INVALID_ID && !l3) {
            uint32_t ti = id3; float td = d3; bool tl = l3;
            id3 = id2; d3 = d2; l3 = l2;
            id2 = id1; d2 = d1; l2 = l1;
            id1 = id0; d1 = d0; l1 = l0;
            id0 = ti;  d0 = td; l0 = tl;
        }
    }
};

__device__ __forceinline__ bool isDirectNeighbor(uint32_t vertex, const uint4* ring) {
    return vertex == ring[0].x || vertex == ring[0].y || vertex == ring[0].z || vertex == ring[0].w
        || vertex == ring[1].x || vertex == ring[1].y || vertex == ring[1].z || vertex == ring[1].w;
}

__device__ __forceinline__ void evalFaceCand(
    uint32_t v, float3 p, const uint4* directNeighbors, uint32_t f,
    const StFaceGeo* __restrict__ faceGeo,
    StVtTop4& top
) {
    if (top.d3 == 0.0f || f == INVALID_ID || top.contains(f)) return;
    const float4 ga = __ldg(&faceGeo[f].a);
    const float4 gb = __ldg(&faceGeo[f].b);
    const float4 gc = __ldg(&faceGeo[f].c);
    const uint32_t la = __float_as_uint(ga.w);
    const uint32_t lb = __float_as_uint(gb.w);
    const uint32_t lc = __float_as_uint(gc.w);
    if (v == la || v == lb || v == lc) return;
    const float3 a = make_float3(ga.x, ga.y, ga.z);
    const float3 b = make_float3(gb.x, gb.y, gb.z);
    const float3 c = make_float3(gc.x, gc.y, gc.z);
    const float3 triLo = f3_min(a, f3_min(b, c));
    const float3 triHi = f3_max(a, f3_max(b, c));
    const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
    const float3 gap = f3_max(f3_max(f3_sub(p, triHi), f3_sub(triLo, p)), zero);
    const float gap2 = f3_dot(gap, gap);
    if (gap2 >= top.d3) return;
    const float d2 = triangleDistSq(a, b, c, p);
    if (d2 < top.d3) {
        // Only a candidate entering Top-4 can be rejected by the crease guard.
        const bool isLocal = isDirectNeighbor(la, directNeighbors) || isDirectNeighbor(lb, directNeighbors) || isDirectNeighbor(lc, directNeighbors);
        if (isLocal && d2 >= LOCAL_CREASE_R2) return;
        top.insert(f, d2, isLocal);
    }
}

// ---------- Kernel 3: Spatio-Temporal Graph-JFA + Lossy Rotating Sampler VT Propagation ----------
__global__ void st_prop_vt_kernel(
    StCudaParams u,
    const float* __restrict__ pos,
    const StFaceGeo* __restrict__ faceGeo,
    const uint32_t* __restrict__ vertGraph8,
    const uint4* __restrict__ vertAdj8,
    const uint32_t* __restrict__ faceAdj4,
    const uint32_t* __restrict__ faceHashCount,
    const uint32_t* __restrict__ faceHashSlots,
    const uint32_t* __restrict__ vtCandIn,
    uint32_t* __restrict__ vtCandOut,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF,
    float4* __restrict__ prevPos4,
    const uint32_t* __restrict__ doHashFlag,
    const uint32_t* __restrict__ vertFace2,
    uint32_t* __restrict__ vtRevIn,
    uint32_t* __restrict__ vtRevOut
) {
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t emitF[CAND_K];
    uint32_t emitCnt = 0u;

    if (v < u.vertexCount) {
        const uint32_t effDoHash = (u.doHash != 0u) ? 1u : (doHashFlag ? *doHashFlag : 0u);
        const uint4 own = reinterpret_cast<const uint4*>(vtCandIn)[v];
        const uint4 rev = reinterpret_cast<uint4*>(vtRevIn)[v];
        const bool hasRev = (rev.x != INVALID_ID) || (rev.y != INVALID_ID) || (rev.z != INVALID_ID) || (rev.w != INVALID_ID);
        if (hasRev) {
            reinterpret_cast<uint4*>(vtRevIn)[v] = make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
        }
        const uint4* vg4 = reinterpret_cast<const uint4*>(vertGraph8);
        const uint4 g0 = __ldg(vg4 + v * 2u);
        const uint4 g1 = __ldg(vg4 + v * 2u + 1u);
        const uint32_t graphNeighbors[6] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y };
        bool hasSeed = (own.x != INVALID_ID) || hasRev;
        if (effDoHash == 0u && !hasSeed) {
            #pragma unroll
            for (uint32_t k = 0u; k < 6u; ++k) {
                const uint32_t nv = graphNeighbors[k];
                if (nv != INVALID_ID && __ldg(vtCandIn + nv * CAND_STRIDE) != INVALID_ID) {
                    hasSeed = true;
                    break;
                }
            }
        }
        if (effDoHash == 0u && !hasSeed) {
            reinterpret_cast<uint4*>(vtCandOut)[v] = make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
        } else {
            const uint4 directNeighbors[2] = {
                __ldg(vertAdj8 + v * 2u), __ldg(vertAdj8 + v * 2u + 1u)
            };
            const float3 p = readV3(pos, v);
            if (u.doHash == 2u || (u.doHash == 0u && effDoHash != 0u)) {
                prevPos4[v] = make_float4(p.x, p.y, p.z, 0.0f);
            }
            const float trackR2 = u.queryRadius * u.queryRadius;

            StVtTop4 top;
            top.init(trackR2);

            // 1) Own temporal candidates
            evalFaceCand(v, p, directNeighbors, own.x, faceGeo, top);
            evalFaceCand(v, p, directNeighbors, own.y, faceGeo, top);
            evalFaceCand(v, p, directNeighbors, own.z, faceGeo, top);
            evalFaceCand(v, p, directNeighbors, own.w, faceGeo, top);

            // 1b) NN-Descent / CAGRA reverse-neighbor feedback (slots 0..2 non-local, slot 3 local crease)
            if (hasRev) {
                evalFaceCand(v, p, directNeighbors, rev.x, faceGeo, top);
                evalFaceCand(v, p, directNeighbors, rev.y, faceGeo, top);
                evalFaceCand(v, p, directNeighbors, rev.z, faceGeo, top);
                evalFaceCand(v, p, directNeighbors, rev.w, faceGeo, top);
            }

            // Supplement temporal propagation when no spatial hash is queried.
            #pragma unroll
            for (uint32_t k = 0u; k < 6u; ++k) {
                const uint32_t nv = graphNeighbors[k];
                if (nv == INVALID_ID) continue;
                const uint4 seeds = __ldg(reinterpret_cast<const uint4*>(vtCandIn) + nv);
                if (seeds.x != INVALID_ID) {
                    evalFaceCand(v, p, directNeighbors, seeds.x, faceGeo, top);
                    if (effDoHash == 0u && seeds.y != INVALID_ID) {
                        evalFaceCand(v, p, directNeighbors, seeds.y, faceGeo, top);
                    }
                }
            }

            // 3) Lossy 8-slot rotating unrolled 2x2x2 spatial sampler
            if (effDoHash != 0u && top.d3 > 0.0f) {
                const int32_t c0x = static_cast<int32_t>(floorf(p.x * u.invHashCell - 0.5f));
                const int32_t c0y = static_cast<int32_t>(floorf(p.y * u.invHashCell - 0.5f));
                const int32_t c0z = static_cast<int32_t>(floorf(p.z * u.invHashCell - 0.5f));
                #pragma unroll
                for (int32_t dz = 0; dz <= 1; ++dz) {
                    #pragma unroll
                    for (int32_t dy = 0; dy <= 1; ++dy) {
                        #pragma unroll
                        for (int32_t dx = 0; dx <= 1; ++dx) {
                            if (top.d3 == 0.0f) break;
                            const uint32_t h = hashCell3(c0x + dx, c0y + dy, c0z + dz, u.hashMask);
                            uint32_t cnt = __ldg(faceHashCount + h);
                            if (cnt == 0u) continue;
                            // Fetch low 4 slots first; only fetch high 4 slots when cnt > 4.
                            cnt = cnt < HASH_SLOTS_VT ? cnt : HASH_SLOTS_VT;
                            const uint4* bucket = reinterpret_cast<const uint4*>(faceHashSlots) + h * 2u;
                            const uint4 lo = __ldg(bucket);
                            const uint4 hi = (cnt > 4u) ? __ldg(bucket + 1) : make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
                            const uint32_t slots[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
                            for (uint32_t s = 0u; s < cnt; ++s) {
                                evalFaceCand(v, p, directNeighbors, slots[s], faceGeo, top);
                            }
                        }
                    }
                }
            }

            // Best-first frontier: expand the closest Top-4 face not expanded yet.
            const uint32_t expansions =
                (top.id0 != INVALID_ID ? 1u : 0u) + (top.id1 != INVALID_ID ? 1u : 0u) +
                (top.id2 != INVALID_ID ? 1u : 0u) + (top.id3 != INVALID_ID ? 1u : 0u);
            uint32_t exp0 = INVALID_ID, exp1 = INVALID_ID, exp2 = INVALID_ID;
            for (uint32_t j = 0u; j < expansions; ++j) {
                uint32_t seed = INVALID_ID;
                if (top.id0 != INVALID_ID && top.id0 != exp0 && top.id0 != exp1 && top.id0 != exp2) {
                    seed = top.id0;
                } else if (top.id1 != INVALID_ID && top.id1 != exp0 && top.id1 != exp1 && top.id1 != exp2) {
                    seed = top.id1;
                } else if (top.id2 != INVALID_ID && top.id2 != exp0 && top.id2 != exp1 && top.id2 != exp2) {
                    seed = top.id2;
                } else if (top.id3 != INVALID_ID && top.id3 != exp0 && top.id3 != exp1 && top.id3 != exp2) {
                    seed = top.id3;
                }
                if (seed == INVALID_ID) break;
                if (j == 0u) exp0 = seed;
                else if (j == 1u) exp1 = seed;
                else if (j == 2u) exp2 = seed;
                const uint4 adjacent = __ldg(reinterpret_cast<const uint4*>(faceAdj4) + seed);
                evalFaceCand(v, p, directNeighbors, adjacent.x, faceGeo, top);
                evalFaceCand(v, p, directNeighbors, adjacent.y, faceGeo, top);
                evalFaceCand(v, p, directNeighbors, adjacent.z, faceGeo, top);
                evalFaceCand(v, p, directNeighbors, adjacent.w, faceGeo, top);
            }

            top.promoteNonLocal();
            reinterpret_cast<uint4*>(vtCandOut)[v] = make_uint4(top.id0, top.id1, top.id2, top.id3);

            // 5) Diversity-preserving NN-Descent / CAGRA reverse-neighbor scatter:
            if (top.id0 != INVALID_ID) {
                const uint2 vf = __ldg(reinterpret_cast<const uint2*>(vertFace2) + v);
                const uint32_t myF0 = vf.x;
                if (myF0 != INVALID_ID) {
                    const uint32_t myF1 = (vf.y != INVALID_ID) ? vf.y : myF0;
                    const uint32_t baseSlot = ((v * 2654435761u) + u.detectCount) % 3u;
                    uint32_t nlDone = 0u;
                    uint32_t nlSlot = baseSlot;
                    uint32_t corner = (v + u.detectCount) % 3u;
                    const uint32_t ids[4] = { top.id0, top.id1, top.id2, top.id3 };
                    const bool locs[4] = { top.l0, top.l1, top.l2, top.l3 };
                    #pragma unroll
                    for (uint32_t k = 0u; k < CAND_K; ++k) {
                        const uint32_t fk = ids[k];
                        if (fk == INVALID_ID) continue;
                        const uint32_t fv[3] = {
                            __float_as_uint(__ldg(&faceGeo[fk].a.w)),
                            __float_as_uint(__ldg(&faceGeo[fk].b.w)),
                            __float_as_uint(__ldg(&faceGeo[fk].c.w))
                        };
                        if (!locs[k]) {
                            if (nlDone == 0u) {
                                const uint32_t s0 = baseSlot;
                                const uint32_t s1 = (s0 == 2u) ? 0u : (s0 + 1u);
                                const uint32_t s2 = (s1 == 2u) ? 0u : (s1 + 1u);
                                atomicExch(&vtRevOut[fv[0] * 4u + s0], myF0);
                                atomicExch(&vtRevOut[fv[1] * 4u + s1], myF1);
                                atomicExch(&vtRevOut[fv[2] * 4u + s2], myF0);
                                nlSlot = s1;
                            } else {
                                const uint32_t tv = fv[corner];
                                atomicExch(&vtRevOut[tv * 4u + nlSlot], ((nlDone & 1u) != 0u) ? myF1 : myF0);
                                nlSlot = (nlSlot == 2u) ? 0u : (nlSlot + 1u);
                                corner = (corner == 2u) ? 0u : (corner + 1u);
                            }
                            ++nlDone;
                        } else {
                            // Local crease triangle: only scatter to a corner outside v's 1-ring (dedicated slot 3)
                            const uint32_t fa = fv[0], fb = fv[1], fc = fv[2];
                            const uint32_t oppV = !isDirectNeighbor(fa, directNeighbors) ? fa : (!isDirectNeighbor(fb, directNeighbors) ? fb : (!isDirectNeighbor(fc, directNeighbors) ? fc : INVALID_ID));
                            if (oppV != INVALID_ID) {
                                atomicExch(&vtRevOut[oppV * 4u + 3u], (((k + u.detectCount) & 1u) != 0u) ? myF1 : myF0);
                            }
                        }
                    }
                }
            }
            if (top.id0 != INVALID_ID) emitF[emitCnt++] = top.id0;
            if (top.id1 != INVALID_ID) emitF[emitCnt++] = top.id1;
            if (top.id2 != INVALID_ID) emitF[emitCnt++] = top.id2;
            if (top.id3 != INVALID_ID) emitF[emitCnt++] = top.id3;
        }
    }

    uint32_t dst = 0u;
    warpReserveSlots(emitCnt, pairCounts + 0, dst);
    const uint32_t maxW = (dst < u.maxVtPairs) ? min(emitCnt, u.maxVtPairs - dst) : 0u;
    for (uint32_t k = 0u; k < maxW; ++k) {
        vtPairV[dst + k] = v;
        vtPairF[dst + k] = emitF[k];
    }
}

__device__ __forceinline__ void evalEdgeCand(
    uint32_t e, uint32_t u0, uint32_t u1,
    float3 p0, float3 d1, float aLenSq, float invA, float3 loP, float3 hiP,
    const uint4* adjU0, const uint4* adjU1, uint32_t oe,
    const StEdgeGeo* __restrict__ edgeGeo,
    StTop4& top
) {
    if (top.d3 == 0.0f || oe == INVALID_ID || oe <= e || top.contains(oe)) return;
    const float4 g0 = __ldg(&edgeGeo[oe].p0);
    const float4 g1 = __ldg(&edgeGeo[oe].p1);
    const uint32_t v0 = __float_as_uint(g0.w);
    const uint32_t v1 = __float_as_uint(g1.w);
    if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) return;
    const float3 q0 = make_float3(g0.x, g0.y, g0.z);
    const float3 q1 = make_float3(g1.x, g1.y, g1.z);
    const float3 d2 = f3_sub(q1, q0);
    const float3 loQ = f3_min(q0, q1);
    const float3 hiQ = f3_max(q0, q1);
    const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
    const float3 gap = f3_max(f3_max(f3_sub(loP, hiQ), f3_sub(loQ, hiP)), zero);
    const float gap2 = f3_dot(gap, gap);
    if (gap2 >= top.d3) return;
    const float eLenSq = f3_dot(d2, d2);
    const float invE = (eLenSq > 1.0e-12f) ? (1.0f / eLenSq) : 0.0f;
    const float dist2 = closestEdgeEdgeDistSqFast(p0, d1, aLenSq, invA, q0, d2, eLenSq, invE);
    if (dist2 < top.d3) {
        // Only a candidate entering Top-4 can be rejected by the crease guard.
        if (dist2 >= LOCAL_CREASE_R2 &&
            (isDirectNeighbor(v0, adjU0) || isDirectNeighbor(v1, adjU0) ||
             isDirectNeighbor(v0, adjU1) || isDirectNeighbor(v1, adjU1))) return;
        top.insert(oe, dist2);
    }
}

// ---------- Kernel 4: VT-Face-Derived + Spatio-Temporal Graph-JFA EE Propagation (Zero Edge Hash!) ----------
__global__ void st_prop_ee_kernel(
    StCudaParams u,
    const StEdgeGeo* __restrict__ edgeGeo,
    const uint32_t* __restrict__ edgeAdj8,
    const uint32_t* __restrict__ vtCandOut,
    const uint32_t* __restrict__ faceEdges,
    const uint32_t* __restrict__ eeCandIn,
    uint32_t* __restrict__ eeCandOut,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1,
    const uint4* __restrict__ vertAdj8,
    const uint32_t* __restrict__ faceHashCount,
    const uint32_t* __restrict__ faceHashSlots,
    const uint32_t* __restrict__ doHashFlag,
    uint32_t* __restrict__ eeRevIn,
    uint32_t* __restrict__ eeRevOut
) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t emitE[CAND_K];
    uint32_t emitCnt = 0u;

    if (e < u.edgeCount) {
        const uint32_t effDoHash = (u.doHash != 0u) ? 1u : (doHashFlag ? *doHashFlag : 0u);
        const float4 selfP0 = __ldg(&edgeGeo[e].p0);
        const float4 selfP1 = __ldg(&edgeGeo[e].p1);
        const uint32_t u0 = __float_as_uint(selfP0.w);
        const uint32_t u1 = __float_as_uint(selfP1.w);
        const uint4 vt0 = reinterpret_cast<const uint4*>(vtCandOut)[u0];
        const uint4 vt1 = reinterpret_cast<const uint4*>(vtCandOut)[u1];
        const uint4 own = reinterpret_cast<const uint4*>(eeCandIn)[e];
        const uint4 revE = reinterpret_cast<uint4*>(eeRevIn)[e];
        const bool hasRevE = (revE.x != INVALID_ID) || (revE.y != INVALID_ID) || (revE.z != INVALID_ID) || (revE.w != INVALID_ID);
        if (hasRevE) {
            reinterpret_cast<uint4*>(eeRevIn)[e] = make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
        }
        const uint32_t gBase = e * 8u;
        bool hasSeed = (own.x != INVALID_ID) || (vt0.x != INVALID_ID) || (vt1.x != INVALID_ID) || hasRevE;
        if (!hasSeed && effDoHash == 0u) {
            for (uint32_t k = 0u; k < 6u; ++k) {
                const uint32_t ne = __ldg(edgeAdj8 + gBase + k);
                if (ne == INVALID_ID) break;
                if (__ldg(eeCandIn + ne * CAND_STRIDE) != INVALID_ID) {
                    hasSeed = true;
                    break;
                }
            }
        }

        // On hash steps an edge with no seeds still runs: step 3b below can find it a first candidate.
        if (!hasSeed && effDoHash == 0u) {
            reinterpret_cast<uint4*>(eeCandOut)[e] = make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
        } else {
            const float3 p0 = make_float3(selfP0.x, selfP0.y, selfP0.z);
            const float3 p1 = make_float3(selfP1.x, selfP1.y, selfP1.z);
            const float3 d1 = f3_sub(p1, p0);
            const float aLenSq = f3_dot(d1, d1);
            const float invA = (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f;
            const float3 loP = f3_min(p0, p1);
            const float3 hiP = f3_max(p0, p1);
            const float trackR2 = u.queryRadius * u.queryRadius;

            const uint4 adjU0[2] = { __ldg(vertAdj8 + u0 * 2u), __ldg(vertAdj8 + u0 * 2u + 1u) };
            const uint4 adjU1[2] = { __ldg(vertAdj8 + u1 * 2u), __ldg(vertAdj8 + u1 * 2u + 1u) };

            StTop4 top;
            top.init(trackR2);

            // 1) Own temporal candidates
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.x, edgeGeo, top);
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.y, edgeGeo, top);
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.z, edgeGeo, top);
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.w, edgeGeo, top);

            // 2) Graph-JFA: keep closest seed, rotate secondary probe through retained slots.
            const uint32_t secondarySlot = 1u + u.edgeProbePhase % 3u;
            for (uint32_t k = 0u; k < 6u; ++k) {
                const uint32_t ne = __ldg(edgeAdj8 + gBase + k);
                if (ne == INVALID_ID) break;
                const uint4 seeds = __ldg(reinterpret_cast<const uint4*>(eeCandIn) + ne);
                if (seeds.x == INVALID_ID) continue;
                uint32_t secondary = (secondarySlot == 1u) ? seeds.y : ((secondarySlot == 2u) ? seeds.z : seeds.w);
                if (secondary == INVALID_ID) secondary = seeds.y;
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, seeds.x, edgeGeo, top);
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, secondary, edgeGeo, top);
            }

            // 3) VT-Face-Derived EE: test the 3 edges of each unique face in vtCandOut[u0] U vtCandOut[u1].
            const uint32_t candFaces[8] = { vt0.x, vt0.y, vt0.z, vt0.w, vt1.x, vt1.y, vt1.z, vt1.w };
            const uint32_t eeRevSlot = ((e * 2654435761u) + u.detectCount) & 3u;
            bool sentReverse = false;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t f = candFaces[i];
                if (f == INVALID_ID) continue;
                bool dup = false;
                #pragma unroll
                for (uint32_t j = 0u; j < i; ++j) {
                    if (candFaces[j] == f) { dup = true; break; }
                }
                if (dup) continue;
                const uint32_t feBase = f * 3u;
                #pragma unroll
                for (uint32_t k = 0u; k < 3u; ++k) {
                    const uint32_t fe = __ldg(faceEdges + feBase + k);
                    if (fe < e) {
                        sentReverse = true;
                        atomicExch(&eeRevOut[fe * 4u + ((eeRevSlot + k) & 3u)], e);
                    } else {
                        evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, edgeGeo, top);
                    }
                }
            }

            // 3b) Spatial probe at the owner.
            const bool openSlot = top.d3 == trackR2;
            const bool longEdge = aLenSq > 4.0f * trackR2;
            const bool freshProbe = effDoHash != 0u && (openSlot || sentReverse || longEdge);
            const bool reuseProbe = effDoHash == 0u && longEdge && doHashFlag &&
                                    u.detectCount - doHashFlag[1] == 1u && doHashFlag[2] != 0u;
            if (freshProbe || reuseProbe) {
                const float invC = reuseProbe ? __uint_as_float(doHashFlag[2]) : u.invHashCell;
                const uint32_t probes = reuseProbe ? 2u : 1u;
                // An edge with a free Top-4 slot rotates through the 2x2x2 cells nearest its midpoint,
                // one per hash step: a partner filed in a neighbouring cell is never in the midpoint cell.
                const bool rotProbe = freshProbe && openSlot;
                const uint32_t rot = ((u.detectCount * 2654435761u) >> 29) ^ (e & 7u);
                const float3 rotOff = make_float3(static_cast<float>(rot & 1u) - 0.5f,
                                                  static_cast<float>((rot >> 1) & 1u) - 0.5f,
                                                  static_cast<float>(rot >> 2) - 0.5f);
                uint32_t lastBucket = INVALID_ID;
                for (uint32_t j = 0u; j < probes; ++j) {
                    float3 cellPos = reuseProbe
                        ? f3_mul(f3_fma(d1, 0.25f + 0.5f * static_cast<float>(j), p0), invC)
                        : f3_mul(f3_add(p0, p1), 0.5f * invC);
                    if (rotProbe) cellPos = f3_add(cellPos, rotOff);
                    const uint32_t h = hashCell3(
                        static_cast<int32_t>(floorf(cellPos.x)),
                        static_cast<int32_t>(floorf(cellPos.y)),
                        static_cast<int32_t>(floorf(cellPos.z)), u.hashMask);
                    if (h == lastBucket) continue;
                    lastBucket = h;
                    uint32_t cnt = __ldg(faceHashCount + h);
                    if (cnt > HASH_SLOTS_VT) cnt = HASH_SLOTS_VT;
                    const uint32_t hBase = h * 8u;
                    for (uint32_t s = 0u; s < cnt; ++s) {
                        const uint32_t feBase = __ldg(faceHashSlots + hBase + s) * 3u;
                        #pragma unroll
                        for (uint32_t k = 0u; k < 3u; ++k) {
                            const uint32_t fe = __ldg(faceEdges + feBase + k);
                            if (fe < e) {
                                if (freshProbe && openSlot) {
                                    atomicExch(&eeRevOut[fe * 4u + ((eeRevSlot + s + k) & 3u)], e);
                                }
                            } else {
                                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, edgeGeo, top);
                            }
                        }
                    }
                }
            }

            if (freshProbe && longEdge && top.id0 == INVALID_ID) {
                const float3 midpoint = f3_mul(f3_add(p0, p1), 0.5f * u.invHashCell);
                const int mx = static_cast<int>(floorf(midpoint.x));
                const int my = static_cast<int>(floorf(midpoint.y));
                const int mz = static_cast<int>(floorf(midpoint.z));
                for (uint32_t j = 1u; j < 27u && top.id0 == INVALID_ID; ++j) {
                    const int dx = static_cast<int>(j % 3u);
                    const int dy = static_cast<int>((j / 3u) % 3u);
                    const int dz = static_cast<int>(j / 9u);
                    const uint32_t h = hashCell3(mx + (dx == 2 ? -1 : dx), my + (dy == 2 ? -1 : dy),
                                                 mz + (dz == 2 ? -1 : dz), u.hashMask);
                    uint32_t count = __ldg(faceHashCount + h);
                    if (count > HASH_SLOTS_VT) count = HASH_SLOTS_VT;
                    for (uint32_t s = 0u; s < count; ++s) {
                        const uint32_t base = __ldg(faceHashSlots + h * 8u + s) * 3u;
                        #pragma unroll
                        for (uint32_t k = 0u; k < 3u; ++k) {
                            const uint32_t fe = __ldg(faceEdges + base + k);
                            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, edgeGeo, top);
                        }
                    }
                }
            }

            // 3c) NN-Descent / CAGRA reverse-neighbor feedback
            if (hasRevE) {
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.x, edgeGeo, top);
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.y, edgeGeo, top);
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.z, edgeGeo, top);
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.w, edgeGeo, top);
            }

            // 4) Post-JFA 1-ring edge expansion around closest edge and one rotating other Top-4 entry
            const uint32_t seedA = top.id0;
            const uint32_t rotB = u.edgeProbePhase % 3u;
            uint32_t seedB = (rotB == 0u) ? top.id1 : ((rotB == 1u) ? top.id2 : top.id3);
            if (seedB == INVALID_ID) seedB = seedA;
            const uint32_t slotBase = 2u * u.edgeProbePhase;
            if (seedA != INVALID_ID) {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t seed = (k < 2u) ? seedA : seedB;
                    const uint32_t slot = (k + slotBase) & 7u;
                    const uint32_t ne = __ldg(edgeAdj8 + seed * 8u + slot);
                    if (ne == INVALID_ID) continue;
                    if (ne < e) {
                        atomicExch(&eeRevOut[ne * 4u + ((eeRevSlot + k) & 3u)], e);
                    } else {
                        evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, edgeGeo, top);
                    }
                }
            }

            reinterpret_cast<uint4*>(eeCandOut)[e] = make_uint4(top.id0, top.id1, top.id2, top.id3);
            if (top.id0 != INVALID_ID && top.id0 > e) emitE[emitCnt++] = top.id0;
            if (top.id1 != INVALID_ID && top.id1 > e) emitE[emitCnt++] = top.id1;
            if (top.id2 != INVALID_ID && top.id2 > e) emitE[emitCnt++] = top.id2;
            if (top.id3 != INVALID_ID && top.id3 > e) emitE[emitCnt++] = top.id3;
        }
    }

    uint32_t dst = 0u;
    warpReserveSlots(emitCnt, pairCounts + 1, dst);
    const uint32_t maxW = (dst < u.maxEePairs) ? min(emitCnt, u.maxEePairs - dst) : 0u;
    for (uint32_t k = 0u; k < maxW; ++k) {
        eePair0[dst + k] = e;
        eePair1[dst + k] = emitE[k];
    }
}

cudaError_t launchStKnn(
    const StCudaParams& params,
    bool cflCheck,
    const float* d_pos,
    float4* d_stPrevPos4,
    uint32_t* d_stCflFlag,
    uint32_t* d_stDoHashFlag,
    const uint32_t* d_faces,
    const uint32_t* d_edges,
    const uint32_t* d_vertGraph8,
    const uint4* d_vertAdj8,
    const uint32_t* d_faceAdj4,
    const uint32_t* d_faceEdges,
    const uint32_t* d_edgeAdj8,
    const uint32_t* d_vertFace2,
    uint32_t* d_faceHashCount,
    uint32_t* d_faceHashSlots,
    StFaceGeo* d_stFaceGeo,
    StEdgeGeo* d_stEdgeGeo,
    const uint32_t* d_vtCandIn,
    uint32_t* d_vtCandOut,
    const uint32_t* d_eeCandIn,
    uint32_t* d_eeCandOut,
    uint32_t* d_vtRevIn,
    uint32_t* d_vtRevOut,
    uint32_t* d_eeRevIn,
    uint32_t* d_eeRevOut,
    uint32_t* d_pairCounts,
    uint32_t* d_vtPairV,
    uint32_t* d_vtPairF,
    uint32_t* d_eePair0,
    uint32_t* d_eePair1,
    cudaStream_t stream
) {
    const uint32_t clearThreads = (params.hashBuckets + 3u) / 4u;
    const uint32_t clearBlocks = (clearThreads + 255u) / 256u;
    const uint32_t packBlocks = (max(params.faceCount, params.edgeCount) + 255u) / 256u;

    if (params.doHash != 0u) {
        st_clear_hash_kernel<<<clearBlocks, 256, 0, stream>>>(params, d_faceHashCount, d_pairCounts, d_stDoHashFlag);
    } else if (cflCheck) {
        const uint32_t cflBlocks = (params.vertexCount + 255u) / 256u;
        if (cflBlocks > 0u) {
            st_cfl_check_kernel<<<cflBlocks, 256, 0, stream>>>(params, d_pos, d_stPrevPos4, d_stCflFlag, d_pairCounts);
        }
        st_cfl_prepare_kernel<<<1, 1, 0, stream>>>(d_stCflFlag, d_stDoHashFlag);
        st_clear_hash_kernel<<<clearBlocks, 256, 0, stream>>>(params, d_faceHashCount, d_pairCounts, d_stDoHashFlag);
    } else {
        st_clear_hash_kernel<<<1, 32, 0, stream>>>(params, d_faceHashCount, d_pairCounts, d_stDoHashFlag);
    }

    // Rewrite the per-step geometry records on every step. The same pass files the faces in the
    // hash when this step refreshes it (doHash, or the CFL trigger in d_stDoHashFlag).
    if (packBlocks > 0u) {
        st_pack_insert_hash_kernel<<<packBlocks, 256, 0, stream>>>(
            params, d_pos, d_faces, d_faceHashCount, d_faceHashSlots,
            d_edges, d_stFaceGeo, d_stEdgeGeo, d_stDoHashFlag);
    }

    const uint32_t vtBlocks = (params.vertexCount + 127u) / 128u;
    if (vtBlocks > 0u) {
        st_prop_vt_kernel<<<vtBlocks, 128, 0, stream>>>(
            params, d_pos, d_stFaceGeo, d_vertGraph8, d_vertAdj8, d_faceAdj4,
            d_faceHashCount, d_faceHashSlots,
            d_vtCandIn, d_vtCandOut,
            d_pairCounts, d_vtPairV, d_vtPairF,
            d_stPrevPos4, d_stDoHashFlag,
            d_vertFace2, d_vtRevIn, d_vtRevOut
        );
    }

    const uint32_t eeBlocks = (params.edgeCount + 127u) / 128u;
    if (eeBlocks > 0u) {
        st_prop_ee_kernel<<<eeBlocks, 128, 0, stream>>>(
            params, d_stEdgeGeo, d_edgeAdj8,
            d_vtCandOut, d_faceEdges,
            d_eeCandIn, d_eeCandOut,
            d_pairCounts, d_eePair0, d_eePair1,
            d_vertAdj8, d_faceHashCount, d_faceHashSlots,
            d_stDoHashFlag,
            d_eeRevIn, d_eeRevOut
        );
    }
    return cudaGetLastError();
}

} // namespace fcd
